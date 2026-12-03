"""Minimal offline CLI for snapshot creation, factor auditing, and HTML report rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from null_alpha.pipeline import PipelineConfig, run_falsification_pipeline
from null_alpha.pit.snapshot import load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.profiles import MARKET_PROFILES
from null_alpha.report.html_renderer import write_audit_html
from null_alpha.zoo.classic import GOLDEN_ZOO, get_golden_factor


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

    p_aud = sub.add_parser("audit", help="Run 4-gate falsification audit on a Golden Zoo factor.")
    p_aud.add_argument("--snapshot", type=Path, required=True)
    p_aud.add_argument("--factor", choices=sorted(GOLDEN_ZOO), required=True)
    p_aud.add_argument("--market", choices=sorted(MARKET_PROFILES), default="cn_a_mainboard")
    p_aud.add_argument("--profile", choices=("screening", "strict"), default="screening")
    p_aud.add_argument("--no-fail-fast", action="store_true", help="Run all 4 gates even after REJECT.")
    p_aud.add_argument("--skip-gate3", action="store_true", help="Fast screening: skip high-compute Gate 3.")
    p_aud.add_argument("--ledger", type=Path, default=None)
    p_aud.add_argument("--out-json", type=Path, required=True)
    p_aud.add_argument("--out-html", type=Path, default=None)

    p_ren = sub.add_parser("render", help="Deterministically render offline HTML report from audit.json.")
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

    if args.command == "audit":
        snap = load_snapshot(args.snapshot, verify_hashes=True)
        factor = get_golden_factor(args.factor)
        cfg = PipelineConfig(
            market_profile_id=args.market,
            profile=args.profile,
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

    if args.command == "render":
        payload = json.loads(args.audit_json.read_text(encoding="utf-8"))
        write_audit_html(payload, args.out_html)
        print(f"Rendered offline HTML report to {args.out_html}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
