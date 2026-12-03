"""Offline CLI for PIT snapshot creation/ingestion, custom factor auditing, and batch scoreboards."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from null_alpha.batch import run_batch_audit
from null_alpha.pipeline import PipelineConfig, run_falsification_pipeline
from null_alpha.pit.adapters.cn_ashare import CNAshareParquetAdapter
from null_alpha.pit.adapters.qlib_cn import QlibIngestConfig, ingest_qlib_cn_snapshot
from null_alpha.pit.snapshot import build_snapshot, load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.profiles import MARKET_PROFILES
from null_alpha.report.html_renderer import write_audit_html
from null_alpha.report.scoreboard_renderer import write_scoreboard_html
from null_alpha.zoo.loader import (
    ALL_BUILTIN_ZOO,
    FACTOR_GROUPS,
    resolve_factor_list,
    resolve_factor_spec,
)


def _parse_date(raw: str | None) -> dt.date | None:
    if not raw:
        return None
    return dt.date.fromisoformat(raw.strip()[:10])


def _parse_params_json(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError("--params must be a JSON object, e.g. '{\"window\": 20}'")
    return parsed


def _guard_output_paths(
    outputs: list[Path | None],
    *,
    snapshot_dir: Path,
    ledger_path: Path | None,
) -> None:
    snap_resolved = snapshot_dir.expanduser().resolve()
    ledger_resolved = ledger_path.expanduser().resolve() if ledger_path is not None else None
    if ledger_resolved is not None and (
        ledger_resolved == snap_resolved or snap_resolved in ledger_resolved.parents
    ):
        raise ValueError(
            f"Trial ledger path {ledger_path} must not reside inside verified snapshot directory {snapshot_dir}"
        )
    for out in outputs:
        if out is None:
            continue
        out_res = out.expanduser().resolve()
        if out_res == snap_resolved or snap_resolved in out_res.parents:
            raise ValueError(f"Output path {out} must not reside inside verified snapshot directory {snapshot_dir}")
        if ledger_resolved is not None and out_res == ledger_resolved:
            raise ValueError(f"Output path {out} must not overwrite TrialLedger {ledger_path}")


def _add_qlib_ingest_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="Output immutable PIT snapshot directory.")
    parser.add_argument("--universe", default="all.txt", help="Qlib instruments file (e.g., all.txt, csi800.txt, csi300.txt).")
    parser.add_argument("--start", default=None, help="Inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="Inclusive end date YYYY-MM-DD.")
    parser.add_argument("--oos-start", default=None, help="OOS Lockbox start date YYYY-MM-DD (default: 75% split).")
    parser.add_argument(
        "--include-all-boards",
        action="store_true",
        help="Keep ChiNext/STAR/BSE rows in snapshot (default keeps Shanghai/Shenzhen Mainboard only).",
    )
    parser.add_argument("--max-assets", type=int, default=None, help="Optional deterministic cap on number of assets.")
    parser.add_argument("--stock-list", type=Path, default=None, help="Optional Parquet/CSV stock list metadata (list_date, delist_date).")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing snapshot.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="null-alpha",
        description="Cross-sectional multi-factor falsification & backtesting laboratory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_syn = sub.add_parser("build-synthetic", help="Generate an immutable synthetic PIT Parquet snapshot.")
    p_syn.add_argument("--out", type=Path, required=True)
    p_syn.add_argument("--assets", type=int, default=120)
    p_syn.add_argument("--days", type=int, default=320)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing snapshot.")

    p_qlib = sub.add_parser("ingest-qlib-cn", help="Offline ingest of local Qlib CN archive/dir to sealed PIT snapshot.")
    p_qlib.add_argument("--source", type=Path, required=True, help="Local Qlib directory or qlib_bin.tar.gz archive.")
    p_qlib.add_argument("--manifest", type=Path, default=None, help="Optional qlib_bin.manifest.json for SHA-256 verification.")
    p_qlib.add_argument("--extract-dir", type=Path, default=None, help="Optional directory to extract .tar.gz archive.")
    _add_qlib_ingest_args(p_qlib)

    p_fetch = sub.add_parser(
        "fetch-qlib-cn",
        help="Download verified open-source chenditc/investment_data Qlib CN release and ingest to PIT snapshot.",
    )
    p_fetch.add_argument("--cache-dir", type=Path, required=True, help="Cache directory for downloaded archive and manifest.")
    p_fetch.add_argument("--repo", default="chenditc/investment_data", help="GitHub repository hosting qlib_bin releases.")
    p_fetch.add_argument("--tag", default="latest", help="Release tag (e.g. 'latest' or '2026-12-02').")
    p_fetch.add_argument(
        "--with-dolthub-list",
        action="store_true",
        help="Also fetch historical ts_a_stock_list (list_date/delist_date) from DoltHub public SQL API.",
    )
    _add_qlib_ingest_args(p_fetch)

    p_pq = sub.add_parser("ingest-parquet", help="Seal local A-share PIT Parquet tables into an immutable snapshot.")
    p_pq.add_argument("--source-dir", type=Path, required=True, help="Directory with bars_daily/adj_factors/security_master_pit Parquet files.")
    p_pq.add_argument("--out", type=Path, required=True)
    p_pq.add_argument("--oos-start", default=None, help="OOS Lockbox start date YYYY-MM-DD (default: 75% split).")
    p_pq.add_argument("--bars-5m", default=None, help="Optional 5m bars Parquet filename inside --source-dir.")
    p_pq.add_argument("--overwrite", action="store_true")

    builtin_hint = ", ".join(sorted(ALL_BUILTIN_ZOO))
    group_hint = ", ".join(sorted(FACTOR_GROUPS))

    p_aud = sub.add_parser("audit", help="Run 4-gate falsification audit on a built-in or custom factor plugin.")
    p_aud.add_argument("--snapshot", type=Path, required=True)
    p_aud.add_argument(
        "--factor",
        required=True,
        help=f"Built-in factor ({builtin_hint}) or custom plugin ('path/to/file.py:fn' or 'module:SPEC').",
    )
    p_aud.add_argument("--params", default=None, help="Optional JSON object overriding default factor parameters.")
    p_aud.add_argument("--market", choices=sorted(MARKET_PROFILES), default="cn_a_mainboard")
    p_aud.add_argument("--profile", choices=("screening", "strict"), default="screening")
    p_aud.add_argument("--horizon", type=int, default=1, help="Primary forward-return horizon in trading days (e.g. 1, 5, 10, 21).")
    p_aud.add_argument("--rebalance-freq", type=int, default=1, help="Portfolio rebalance period in trading days (e.g. 1=daily, 5=weekly).")
    p_aud.add_argument("--no-fail-fast", action="store_true", help="Run all 4 gates even after REJECT.")
    p_aud.add_argument("--skip-gate3", action="store_true", help="Fast screening: skip high-compute Gate 3.")
    p_aud.add_argument("--ledger", type=Path, default=None)
    p_aud.add_argument("--out-json", type=Path, required=True)
    p_aud.add_argument("--out-html", type=Path, default=None)

    p_batch = sub.add_parser(
        "batch-audit",
        help="Audit multiple built-in and/or custom factor plugins against one snapshot and render a comparison scoreboard.",
    )
    p_batch.add_argument("--snapshot", type=Path, required=True)
    p_batch.add_argument(
        "--factors",
        nargs="+",
        required=True,
        help=f"Factor names, groups ({group_hint}), or custom plugins ('file.py:fn' or 'file.py' with FACTORS).",
    )
    p_batch.add_argument("--params", default=None, help="Optional JSON object overriding factor parameters.")
    p_batch.add_argument("--market", choices=sorted(MARKET_PROFILES), default="cn_a_mainboard")
    p_batch.add_argument("--profile", choices=("screening", "strict"), default="screening")
    p_batch.add_argument("--horizon", type=int, default=1, help="Primary forward-return horizon in trading days (e.g. 1, 5, 10, 21).")
    p_batch.add_argument("--rebalance-freq", type=int, default=1, help="Portfolio rebalance period in trading days (e.g. 1=daily, 5=weekly).")
    p_batch.add_argument("--no-fail-fast", action="store_true", help="Run all 4 gates even after REJECT.")
    p_batch.add_argument("--skip-gate3", action="store_true", help="Fast screening: skip high-compute Gate 3.")
    p_batch.add_argument("--ledger", type=Path, default=None, help="Shared TrialLedger path (default: <out-dir>/trials.jsonl).")
    p_batch.add_argument("--out-dir", type=Path, required=True, help="Output directory for per-factor audits and batch scoreboard.")
    p_batch.add_argument("--no-factor-html", action="store_true", help="Skip individual factor HTML reports; render scoreboard only.")

    p_ren = sub.add_parser("render", help="Deterministically render offline HTML report from audit.json or batch_summary.json.")
    p_ren.add_argument("--audit-json", type=Path, required=True)
    p_ren.add_argument("--out-html", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "build-synthetic":
        snap, _ = generate_synthetic_snapshot(
            args.out,
            SyntheticConfig(n_assets=args.assets, n_days=args.days, seed=args.seed),
            overwrite=bool(args.overwrite),
        )
        print(f"Built snapshot {snap.snapshot_id} (manifest_sha256={snap.manifest_sha256[:16]}) at {args.out}")
        return 0

    if args.command == "ingest-qlib-cn":
        cfg = QlibIngestConfig(
            start_date=_parse_date(args.start),
            end_date=_parse_date(args.end),
            oos_lockbox_start=_parse_date(args.oos_start),
            universe_file=args.universe,
            mainboard_only=not args.include_all_boards,
            max_assets=args.max_assets,
            stock_list_metadata=args.stock_list,
        )
        snap = ingest_qlib_cn_snapshot(
            args.source,
            args.out,
            config=cfg,
            manifest_path=args.manifest,
            extract_dir=args.extract_dir,
            overwrite=bool(args.overwrite),
        )
        print(
            f"Ingested Qlib CN snapshot {snap.snapshot_id} "
            f"(assets={snap.bars_daily['asset_id'].n_unique()}, days={len(snap.trade_dates)}, "
            f"manifest_sha256={snap.manifest_sha256[:16]}) at {args.out}"
        )
        return 0

    if args.command == "fetch-qlib-cn":
        from null_alpha.data_fetch import fetch_dolthub_stock_list, fetch_qlib_cn_release

        archive_path, manifest_path, info = fetch_qlib_cn_release(
            args.cache_dir,
            repo=args.repo,
            tag=args.tag,
        )
        stock_list_path = args.stock_list
        if args.with_dolthub_list and stock_list_path is None:
            stock_list_path = fetch_dolthub_stock_list(args.cache_dir / "ts_a_stock_list.parquet")
        cfg = QlibIngestConfig(
            start_date=_parse_date(args.start),
            end_date=_parse_date(args.end),
            oos_lockbox_start=_parse_date(args.oos_start),
            universe_file=args.universe,
            mainboard_only=not args.include_all_boards,
            max_assets=args.max_assets,
            stock_list_metadata=stock_list_path,
        )
        snap = ingest_qlib_cn_snapshot(
            archive_path,
            args.out,
            config=cfg,
            manifest_path=manifest_path,
            extract_dir=None,
            overwrite=bool(args.overwrite),
        )
        print(
            f"Fetched release={info.get('release_tag')} -> snapshot {snap.snapshot_id} "
            f"(assets={snap.bars_daily['asset_id'].n_unique()}, days={len(snap.trade_dates)}, "
            f"manifest_sha256={snap.manifest_sha256[:16]}) at {args.out}"
        )
        return 0

    if args.command == "ingest-parquet":
        adapter = CNAshareParquetAdapter(bars_5m_file=args.bars_5m)
        tables = adapter.load_tables(args.source_dir)
        dates = sorted(tables.bars_daily["trade_date"].unique().to_list())
        oos_start = _parse_date(args.oos_start)
        if oos_start is None and len(dates) >= 20:
            oos_start = dates[int(len(dates) * 0.75)]
        snap = build_snapshot(
            args.out,
            bars_daily=tables.bars_daily,
            adj_factors=tables.adj_factors,
            security_master_pit=tables.security_master_pit,
            source_kind="cn_ashare_parquet",
            oos_lockbox_start=oos_start,
            metadata={"adapter": "CNAshareParquetAdapter", "source_dir": str(args.source_dir)},
            overwrite=bool(args.overwrite),
        )
        print(f"Sealed snapshot {snap.snapshot_id} (manifest_sha256={snap.manifest_sha256[:16]}) at {args.out}")
        return 0

    if args.command == "audit":
        from null_alpha.gates.gate2_execution import ExecutionConfig
        from null_alpha.profiles import get_market_profile

        if args.horizon < 1 or args.rebalance_freq < 1:
            raise ValueError("--horizon and --rebalance-freq must be >= 1")
        _guard_output_paths([args.out_json, args.out_html], snapshot_dir=args.snapshot, ledger_path=args.ledger)
        snap = load_snapshot(args.snapshot, verify_hashes=True)
        factor = resolve_factor_spec(args.factor, params_override=_parse_params_json(args.params))
        m_prof = get_market_profile(args.market)
        horizons = tuple(sorted({1, 5, 10, 21, 63, int(args.horizon)}))
        cfg = PipelineConfig(
            market_profile_id=args.market,
            profile=args.profile,
            horizons=horizons,
            primary_horizon=int(args.horizon),
            exec_config=ExecutionConfig.from_profile(m_prof, rebalance_freq=int(args.rebalance_freq)),
            fail_fast=not args.no_fail_fast,
            run_gate3=not args.skip_gate3,
        )
        report = run_falsification_pipeline(snap, factor, config=cfg, trial_ledger_path=args.ledger)
        report.write_json(args.out_json)
        if args.out_html is not None:
            write_audit_html(report, args.out_html)
        print(
            f"[{report.overall_status}] market={report.market_profile_id} factor={report.factor_name} "
            f"profile={args.profile} digest={report.digest_sha256()[:16]} json={args.out_json}"
        )
        return 0

    if args.command == "batch-audit":
        from null_alpha.gates.gate2_execution import ExecutionConfig
        from null_alpha.profiles import get_market_profile

        if args.horizon < 1 or args.rebalance_freq < 1:
            raise ValueError("--horizon and --rebalance-freq must be >= 1")
        _guard_output_paths(
            [args.out_dir / "batch_summary.json", args.out_dir / "batch_scoreboard.html"],
            snapshot_dir=args.snapshot,
            ledger_path=args.ledger,
        )
        snap = load_snapshot(args.snapshot, verify_hashes=True)
        factors = resolve_factor_list(args.factors, params_override=_parse_params_json(args.params))
        m_prof = get_market_profile(args.market)
        horizons = tuple(sorted({1, 5, 10, 21, 63, int(args.horizon)}))
        cfg = PipelineConfig(
            market_profile_id=args.market,
            profile=args.profile,
            horizons=horizons,
            primary_horizon=int(args.horizon),
            exec_config=ExecutionConfig.from_profile(m_prof, rebalance_freq=int(args.rebalance_freq)),
            fail_fast=not args.no_fail_fast,
            run_gate3=not args.skip_gate3,
        )
        summary, _ = run_batch_audit(
            snap,
            factors,
            args.out_dir,
            config=cfg,
            trial_ledger_path=args.ledger,
            render_factor_html=not args.no_factor_html,
            verbose=True,
        )
        scoreboard_path = write_scoreboard_html(summary, args.out_dir / "batch_scoreboard.html")
        print(
            f"[BATCH] market={summary.market_profile_id} n={summary.n_factors} "
            f"PASS={summary.counts['PASS']} WARN={summary.counts['WARN']} REJECT={summary.counts['REJECT']} "
            f"scoreboard={scoreboard_path}"
        )
        return 0

    if args.command == "render":
        payload = json.loads(args.audit_json.read_text(encoding="utf-8"))
        if payload.get("schema_version") == "null_alpha.batch_summary.v1":
            write_scoreboard_html(payload, args.out_html)
        else:
            write_audit_html(payload, args.out_html)
        print(f"Rendered offline HTML report to {args.out_html}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
