"""Tests for offline Qlib CN ingestion, custom factor plugin loader, price-volume zoo, and batch scoreboard."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from null_alpha.batch import run_batch_audit
from null_alpha.cli import main as cli_main
from null_alpha.gates.gate1_hygiene import check_causal_invariance
from null_alpha.pipeline import PipelineConfig
from null_alpha.pit.adapters.qlib_cn import (
    QlibIngestConfig,
    canonical_cn_asset_id,
    classify_cn_board,
    ingest_qlib_cn_snapshot,
    verify_qlib_archive,
)
from null_alpha.pit.snapshot import load_snapshot
from null_alpha.pit.synthetic import SyntheticConfig, generate_synthetic_snapshot
from null_alpha.report.scoreboard_renderer import render_scoreboard_html
from null_alpha.zoo.loader import ALL_BUILTIN_ZOO, resolve_factor_list, resolve_factor_spec
from null_alpha.zoo.price_volume import PRICE_VOLUME_ZOO


def _write_qlib_bin(path: Path, start_idx: int, values: np.ndarray) -> None:
    arr = np.concatenate(([float(start_idx)], values.astype(np.float32))).astype("<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)


def _make_mini_qlib_dir(root: Path) -> Path:
    """Create a minimal synthetic Qlib CN binary directory covering SH_MAIN, SZ_MAIN, CHINEXT, STAR, and delisted."""
    qdir = root / "qlib_bin"
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "instruments").mkdir(parents=True)
    (qdir / "features").mkdir(parents=True)

    start = dt.date(2023, 1, 3)
    cal = [start + dt.timedelta(days=i) for i in range(180) if (start + dt.timedelta(days=i)).weekday() < 5][:100]
    (qdir / "calendars" / "day.txt").write_text("\n".join(d.isoformat() for d in cal) + "\n", encoding="utf-8")

    # (qlib_symbol, start_idx, n_bars, base_price, factor_val)
    specs = [
        ("SH600519", 0, 100, 1500.0, 0.25),  # SH_MAIN active
        ("SZ000001", 0, 100, 12.0, 0.50),    # SZ_MAIN active
        ("SH600099", 0, 60, 10.0, 1.00),     # SH_MAIN delisted (>20 days before end)
        ("SZ300750", 0, 100, 200.0, 0.80),   # CHINEXT (excluded by mainboard_only)
        ("SH688981", 0, 100, 50.0, 1.00),    # STAR (excluded by mainboard_only)
    ]

    inst_lines = []
    rng = np.random.default_rng(7)
    for sym, s_idx, n_bars, base_px, fac in specs:
        inst_lines.append(f"{sym}\t{cal[s_idx].isoformat()}\t{cal[s_idx + n_bars - 1].isoformat()}")
        rets = rng.normal(0.0005, 0.015, size=n_bars)
        raw_close = base_px * np.cumprod(1.0 + rets)
        raw_open = raw_close * (1.0 + rng.normal(0.0, 0.004, size=n_bars))
        raw_high = np.maximum(raw_open, raw_close) * 1.01
        raw_low = np.minimum(raw_open, raw_close) * 0.99
        raw_vwap = 0.5 * (raw_open + raw_close)
        raw_vol_lots = rng.uniform(1000.0, 5000.0, size=n_bars)  # 100-share lots
        raw_amt_krmb = (raw_vol_lots * 100.0 * raw_vwap) / 1000.0  # 1,000 RMB units
        factor_arr = np.full(n_bars, fac, dtype=np.float64)
        # Introduce one ex-div factor jump at bar 30
        if n_bars > 35:
            factor_arr[30:] *= 1.02

        sdir = qdir / "features" / sym.lower()
        _write_qlib_bin(sdir / "open.day.bin", s_idx, raw_open * factor_arr)
        _write_qlib_bin(sdir / "high.day.bin", s_idx, raw_high * factor_arr)
        _write_qlib_bin(sdir / "low.day.bin", s_idx, raw_low * factor_arr)
        _write_qlib_bin(sdir / "close.day.bin", s_idx, raw_close * factor_arr)
        _write_qlib_bin(sdir / "vwap.day.bin", s_idx, raw_vwap * factor_arr)
        _write_qlib_bin(sdir / "volume.day.bin", s_idx, raw_vol_lots / factor_arr)
        _write_qlib_bin(sdir / "amount.day.bin", s_idx, raw_amt_krmb)
        _write_qlib_bin(sdir / "factor.day.bin", s_idx, factor_arr)

    (qdir / "instruments" / "all.txt").write_text("\n".join(inst_lines) + "\n", encoding="utf-8")
    return qdir


def test_canonical_ticker_and_board_classification() -> None:
    assert canonical_cn_asset_id("SH600519") == "600519.SH"
    assert canonical_cn_asset_id("sz.000001") == "000001.SZ"
    assert canonical_cn_asset_id("300750.SZ") == "300750.SZ"
    assert classify_cn_board("SH600519") == "MAIN_SH"
    assert classify_cn_board("SZ000001") == "MAIN_SZ"
    assert classify_cn_board("SZ300750") == "CHINEXT"
    assert classify_cn_board("SH688981") == "STAR"
    assert classify_cn_board("BJ430047") == "BSE"


def test_qlib_cn_archive_verification_and_snapshot_ingest(tmp_path: Path) -> None:
    from null_alpha.profiles import get_market_profile

    qdir = _make_mini_qlib_dir(tmp_path / "src")
    archive_path = tmp_path / "qlib_bin.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(qdir, arcname="qlib_bin")

    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "qlib_bin.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "release_tag": "2026-12-02",
                "target_trade_date": "2026-12-02",
                "archive_size_bytes": archive_path.stat().st_size,
                "archive_sha256": f"sha256:{sha}",
            }
        ),
        encoding="utf-8",
    )

    info = verify_qlib_archive(archive_path, manifest_path)
    assert info["release_tag"] == "2026-12-02"

    snap_dir = tmp_path / "snapshot"
    snap = ingest_qlib_cn_snapshot(
        archive_path,
        snap_dir,
        config=QlibIngestConfig(mainboard_only=True, min_valid_bars=20),
        manifest_path=manifest_path,
        extract_dir=tmp_path / "extracted",
    )
    reloaded = load_snapshot(snap_dir, verify_hashes=True)
    assets = sorted(reloaded.bars_daily["asset_id"].unique().to_list())
    assert assets == ["000001.SZ", "600099.SH", "600519.SH"]
    assert set(reloaded.security_master_pit["board"].unique().to_list()) == {"MAIN_SH", "MAIN_SZ"}

    # Verify CNAMainboardProfile filter_universe_expr matches all ingested mainboard rows
    mp = get_market_profile("cn_a_mainboard")
    matched = reloaded.security_master_pit.filter(mp.filter_universe_expr())
    assert matched.height == reloaded.security_master_pit.height

    # Verify delisted stock retained with non-null delist_date while active stocks have null delist_date
    delist_600099 = (
        reloaded.security_master_pit.filter(pl.col("asset_id") == "600099.SH")["delist_date"].drop_nulls()
    )
    assert delist_600099.len() > 0
    delist_600519 = (
        reloaded.security_master_pit.filter(pl.col("asset_id") == "600519.SH")["delist_date"].drop_nulls()
    )
    assert delist_600519.len() == 0

    # Verify exact amount == volume * vwap identity reconstructed from Qlib units
    sample = reloaded.bars_daily.filter((pl.col("asset_id") == "600519.SH") & (pl.col("volume") > 0))
    ratio = (sample["amount"] / (sample["volume"] * sample["vwap"])).to_numpy()
    assert np.allclose(ratio, 1.0, atol=1e-4)
    assert reloaded.manifest["metadata"]["archive_provenance"]["release_tag"] == "2026-12-02"
    assert snap.manifest_sha256 == reloaded.manifest_sha256


def test_price_volume_zoo_causal_invariance_and_plugin_loader(tmp_path: Path) -> None:
    snap, _ = generate_synthetic_snapshot(
        tmp_path / "snap",
        SyntheticConfig(n_assets=40, n_days=120, seed=11),
    )
    # Every new price-volume factor must pass truncated causal invariance
    assert len(PRICE_VOLUME_ZOO) == 6
    assert len(ALL_BUILTIN_ZOO) == 9
    for spec in PRICE_VOLUME_ZOO.values():
        res = check_causal_invariance(snap, spec, as_of_end=snap.is_end_date, n_probes=3)
        assert res.passed is True, f"{spec.name} failed causal check: {res}"

    # Custom Python plugin file exporting callable, FactorSpec, and FACTORS dict
    plugin_file = tmp_path / "my_custom_factors.py"
    plugin_file.write_text(
        """
import polars as pl
from null_alpha.pit.view import FactorSpec, PITPanelView

def custom_ret5_fn(view: PITPanelView, params):
    lb = int(params.get("lookback", 5))
    panel = view.panel(with_adjusted_prices=True).sort(["asset_id", "trade_date"])
    return panel.with_columns(
        (-(pl.col("adj_close") / pl.col("adj_close").shift(lb).over("asset_id") - 1.0)).alias("factor_value")
    ).select(["trade_date", "asset_id", "factor_value"])

CUSTOM_SPEC = FactorSpec(
    name="custom_ret5_spec",
    fn=custom_ret5_fn,
    params={"lookback": 5},
    param_grid={"lookback": [3, 5, 10]},
    description="Custom 5d reversal spec",
)

FACTORS = {"custom_ret5_spec": CUSTOM_SPEC}
""",
        encoding="utf-8",
    )

    f_callable = resolve_factor_spec(f"{plugin_file}:custom_ret5_fn", params_override={"lookback": 7})
    assert f_callable.name == "custom_ret5_fn"
    assert f_callable.params["lookback"] == 7

    f_spec = resolve_factor_spec(f"{plugin_file}:CUSTOM_SPEC")
    assert f_spec.name == "custom_ret5_spec"

    batch_specs = resolve_factor_list(["classic", str(plugin_file)])
    assert [s.name for s in batch_specs] == ["rev21", "ivol", "amihud", "custom_ret5_spec"]


def test_batch_audit_scoreboard_determinism_and_cli_path_guard(tmp_path: Path) -> None:
    snap_dir = tmp_path / "snap"
    snap, _ = generate_synthetic_snapshot(
        snap_dir,
        SyntheticConfig(n_assets=45, n_days=140, seed=19),
    )
    out_dir = tmp_path / "batch_out"
    factors = resolve_factor_list(["rev21", "pv_corr20"])
    cfg = PipelineConfig(
        market_profile_id="cn_a_mainboard",
        profile="screening",
        fail_fast=False,
        run_gate3=False,
    )
    summary, reports = run_batch_audit(snap, factors, out_dir, config=cfg)
    assert len(reports) == 2
    assert summary.n_factors == 2
    assert (out_dir / "batch_summary.json").is_file()
    assert (out_dir / "rev21_report.html").is_file()
    assert (out_dir / "pv_corr20_report.html").is_file()

    # Deterministic scoreboard HTML parity: object vs JSON round-trip, zero external CDN
    html_from_obj = render_scoreboard_html(summary)
    html_from_json = render_scoreboard_html(json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8")))
    assert html_from_obj == html_from_json
    assert "http://" not in html_from_obj and "https://" not in html_from_obj

    # CLI batch-audit end-to-end + snapshot overwrite protection guard
    cli_out = tmp_path / "cli_batch"
    rc = cli_main(
        [
            "batch-audit",
            "--snapshot",
            str(snap_dir),
            "--factors",
            "rev21,amp20",
            "--skip-gate3",
            "--out-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert (cli_out / "batch_scoreboard.html").is_file()

    with pytest.raises(ValueError, match="verified snapshot directory"):
        cli_main(
            [
                "audit",
                "--snapshot",
                str(snap_dir),
                "--factor",
                "rev21",
                "--out-json",
                str(snap_dir / "manifest.json"),
            ]
        )

    # Batch ledger collision guard: per-factor audit path must not overwrite shared TrialLedger
    conflict_dir = tmp_path / "conflict_batch"
    with pytest.raises(ValueError, match="TrialLedger"):
        cli_main(
            [
                "batch-audit",
                "--snapshot",
                str(snap_dir),
                "--factors",
                "rev21",
                "--skip-gate3",
                "--ledger",
                str(conflict_dir / "rev21_audit.json"),
                "--out-dir",
                str(conflict_dir),
            ]
        )


def test_round1_review_regressions(tmp_path: Path) -> None:
    from null_alpha.batch import _allocate_unique_stems
    from null_alpha.pit.adapters.qlib_cn import extract_qlib_archive
    from null_alpha.pit.view import FactorSpec
    from null_alpha.zoo.loader import _apply_params_override, _split_plugin_spec

    # 1. verify_qlib_archive rejects empty/missing archive_sha256
    qdir = _make_mini_qlib_dir(tmp_path / "src")
    archive_path = tmp_path / "qlib_bin.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(qdir, arcname="qlib_bin")
    bad_manifest = tmp_path / "empty_manifest.json"
    bad_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="archive_sha256"):
        verify_qlib_archive(archive_path, bad_manifest)

    # 2. extract_qlib_archive isolates extraction in a fresh staging subdir without deleting user files
    ext_dir = tmp_path / "clean_ext"
    user_file = ext_dir / "keep_me.txt"
    ext_dir.mkdir(parents=True, exist_ok=True)
    user_file.write_text("user-owned", encoding="utf-8")
    extracted_root = extract_qlib_archive(archive_path, ext_dir)
    assert user_file.exists()
    assert not (extracted_root / "keep_me.txt").exists()

    # 3. ingest_qlib_cn_snapshot persists non-synthetic source_kind and rejects extract_dir overlap
    snap_out = tmp_path / "real_snap"
    snap = ingest_qlib_cn_snapshot(
        archive_path,
        snap_out,
        config=QlibIngestConfig(mainboard_only=True, min_valid_bars=20),
    )
    assert snap.manifest["source_kind"] == "qlib_cn"
    with pytest.raises(FileExistsError):
        ingest_qlib_cn_snapshot(archive_path, snap_out, extract_dir=snap_out, overwrite=False)
    with pytest.raises(ValueError, match="overlap"):
        ingest_qlib_cn_snapshot(archive_path, tmp_path / "snap_overlap", extract_dir=tmp_path / "snap_overlap")

    # 4. _apply_params_override preserves direction=-1 and param_grid=None
    dummy_fn = ALL_BUILTIN_ZOO["rev21"].fn
    spec = FactorSpec(name="neg_spec", fn=dummy_fn, params={"a": 1}, param_grid=None, direction=-1)
    updated = _apply_params_override(spec, {"a": 2})
    assert updated.direction == -1
    assert updated.param_grid is None
    assert updated.params["a"] == 2

    # 5. _split_plugin_spec preserves Windows drive paths AND single-char module specs
    assert _split_plugin_spec(r"C:\factors.py") == (r"C:\factors.py", None)
    assert _split_plugin_spec(r"C:\factors.py:MY_SPEC") == (r"C:\factors.py", "MY_SPEC")
    assert _split_plugin_spec("x:FACTOR") == ("x", "FACTOR")

    # 6. _allocate_unique_stems prevents collisions for 'a', 'a_2', 'a!'
    stems = _allocate_unique_stems(
        [
            FactorSpec(name="a", fn=dummy_fn),
            FactorSpec(name="a_2", fn=dummy_fn),
            FactorSpec(name="a!", fn=dummy_fn),
        ]
    )
    assert len(set(stems)) == 3
    assert stems == ["a", "a_2", "a_3"]

    # 7. TrialLedger inside snapshot directory is rejected before writing
    with pytest.raises(ValueError, match="verified snapshot directory"):
        run_batch_audit(
            snap,
            [ALL_BUILTIN_ZOO["rev21"]],
            tmp_path / "safe_out",
            trial_ledger_path=snap_out / "trials.jsonl",
        )

