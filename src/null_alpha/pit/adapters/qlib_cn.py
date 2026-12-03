"""Offline Qlib CN binary dataset adapter (e.g., chenditc/investment_data) to PIT Parquet snapshots.

Pure NumPy + Polars implementation with zero dependency on the ``qlib`` package and zero network I/O.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from null_alpha.pit.adapters.base import RawPITTables
from null_alpha.pit.schema import (
    ADJ_FACTORS_SCHEMA,
    BARS_DAILY_REQUIRED_SCHEMA,
    SECURITY_MASTER_PIT_SCHEMA,
    validate_table_schema,
)
from null_alpha.pit.snapshot import PITSnapshot, build_snapshot

__all__ = [
    "QlibBinCNAdapter",
    "QlibIngestConfig",
    "canonical_cn_asset_id",
    "classify_cn_board",
    "extract_qlib_archive",
    "ingest_qlib_cn_snapshot",
    "verify_qlib_archive",
]

_MAINBOARD_BOARDS = frozenset({"MAIN_SH", "MAIN_SZ"})


def canonical_cn_asset_id(raw_symbol: str) -> str:
    """Convert Qlib/Tushare/Baostock CN ticker ('SH600519', 'sh.600519', '600519.SH') to '600519.SH'."""
    sym = raw_symbol.strip().upper()
    if "." in sym:
        left, right = sym.split(".", 1)
        if left in {"SH", "SZ", "BJ"} and right.isdigit():
            return f"{right}.{left}"
        if right in {"SH", "SZ", "BJ"} and left.isdigit():
            return f"{left}.{right}"
    if len(sym) >= 8 and sym[:2] in {"SH", "SZ", "BJ"} and sym[2:].isdigit():
        return f"{sym[2:]}.{sym[:2]}"
    return sym


def classify_cn_board(asset_id: str) -> str:
    """Classify canonical China A-share ticker ('600519.SH') into exchange board bucket."""
    cid = canonical_cn_asset_id(asset_id)
    if "." not in cid:
        return "OTHER"
    code, exch = cid.split(".", 1)
    if exch == "SH":
        if code.startswith(("600", "601", "603", "605")):
            return "MAIN_SH"
        if code.startswith(("688", "689")):
            return "STAR"
    elif exch == "SZ":
        if code.startswith(("000", "001", "002", "003")):
            return "MAIN_SZ"
        if code.startswith(("300", "301")):
            return "CHINEXT"
    elif exch == "BJ" or code.startswith(("43", "83", "87", "92")):
        return "BSE"
    return "OTHER"


def _board_limit_pct(board: str) -> float:
    if board in _MAINBOARD_BOARDS:
        return 0.10
    if board in {"CHINEXT", "STAR"}:
        return 0.20
    if board == "BSE":
        return 0.30
    return 0.10


_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def verify_qlib_archive(archive_path: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify a local Qlib archive's byte size and SHA-256 against its release manifest."""
    archive_path = Path(archive_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_sha = str(manifest.get("archive_sha256") or "").strip().lower()
    if not _SHA256_RE.match(expected_sha):
        raise ValueError(
            f"Manifest {manifest_path} missing valid 'archive_sha256' (expected 'sha256:<64-hex>')"
        )

    actual_size = archive_path.stat().st_size
    expected_size = manifest.get("archive_size_bytes")
    if expected_size is not None and int(expected_size) != actual_size:
        raise ValueError(
            f"Archive size mismatch for {archive_path.name}: expected {expected_size}, got {actual_size}"
        )

    hasher = hashlib.sha256()
    with archive_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    actual_sha = f"sha256:{hasher.hexdigest()}"
    if actual_sha != expected_sha:
        raise ValueError(
            f"Archive SHA-256 mismatch for {archive_path.name}: expected {expected_sha}, got {actual_sha}"
        )
    return {
        "release_tag": manifest.get("release_tag"),
        "target_trade_date": manifest.get("target_trade_date"),
        "dolt_commit": manifest.get("dolt_commit"),
        "archive_sha256": actual_sha,
        "archive_size_bytes": actual_size,
    }


def extract_qlib_archive(archive_path: Path, dest_dir: Path) -> Path:
    """Safely extract a Qlib .tar.gz archive into a fresh adapter-owned staging subdirectory."""
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="null_alpha_qlib_", dir=dest_dir))
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(staging, filter="data")
    if (staging / "calendars").is_dir() and (staging / "features").is_dir():
        return staging
    nested = staging / "qlib_bin"
    if (nested / "calendars").is_dir() and (nested / "features").is_dir():
        return nested
    raise FileNotFoundError(
        f"Extracted archive at {staging} does not contain expected 'calendars/' and 'features/' directories"
    )


@dataclass(frozen=True)
class QlibIngestConfig:
    """Configuration for converting a Qlib CN binary directory into a sealed PIT snapshot."""

    start_date: dt.date | None = None
    end_date: dt.date | None = None
    oos_lockbox_start: dt.date | None = None
    universe_file: str = "all.txt"
    mainboard_only: bool = True
    max_assets: int | None = None
    volume_lot_size: float = 100.0
    amount_unit_scale: float = 1000.0
    stock_list_metadata: Path | None = None
    min_valid_bars: int = 20


def _read_qlib_bin(path: Path) -> tuple[int, np.ndarray]:
    arr = np.fromfile(path, dtype="<f4")
    if arr.size < 2:
        return 0, np.empty(0, dtype=np.float64)
    start_idx = int(arr[0])
    return start_idx, arr[1:].astype(np.float64)


def _parse_instruments_file(path: Path) -> dict[str, tuple[dt.date, dt.date]]:
    """Aggregate (min_start_date, max_end_date) across intervals for each symbol in a Qlib instruments file."""
    bounds: dict[str, tuple[dt.date, dt.date]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            parts = line.split()
        if len(parts) < 3:
            continue
        raw_sym = parts[0].strip().upper()
        s_dt = dt.date.fromisoformat(parts[1].strip()[:10])
        e_dt = dt.date.fromisoformat(parts[2].strip()[:10])
        if raw_sym in bounds:
            prev_s, prev_e = bounds[raw_sym]
            bounds[raw_sym] = (min(prev_s, s_dt), max(prev_e, e_dt))
        else:
            bounds[raw_sym] = (s_dt, e_dt)
    return bounds


def _load_stock_list_metadata(path: Path) -> dict[str, dict[str, Any]]:
    """Load optional security list metadata (CSV or Parquet) keyed by canonical asset_id."""
    path = Path(path)
    df = pl.read_parquet(path) if path.suffix.lower() == ".parquet" else pl.read_csv(path)
    id_col = None
    for candidate in ("asset_id", "ts_code", "symbol"):
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        raise ValueError(f"Stock list metadata {path} must contain 'asset_id', 'ts_code', or 'symbol'")

    out: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        raw_id = row.get(id_col)
        if not raw_id:
            continue
        cid = canonical_cn_asset_id(str(raw_id))
        list_raw = row.get("list_date")
        delist_raw = row.get("delist_date")
        list_d = (
            list_raw
            if isinstance(list_raw, dt.date)
            else (dt.date.fromisoformat(str(list_raw)[:10]) if list_raw else None)
        )
        delist_d = (
            delist_raw
            if isinstance(delist_raw, dt.date)
            else (dt.date.fromisoformat(str(delist_raw)[:10]) if delist_raw else None)
        )
        out[cid] = {
            "list_date": list_d,
            "delist_date": delist_d,
            "industry_l1": str(row["industry_l1"]) if row.get("industry_l1") else None,
        }
    return out


class QlibBinCNAdapter:
    """Converts a local Qlib CN binary directory into validated RawPITTables."""

    def __init__(self, config: QlibIngestConfig | None = None) -> None:
        self.config = config or QlibIngestConfig()
        self.last_provenance: dict[str, Any] = {}

    def load_tables(self, source_dir: Path) -> RawPITTables:
        root = Path(source_dir)
        if (root / "qlib_bin" / "calendars").is_dir():
            root = root / "qlib_bin"
        cal_path = root / "calendars" / "day.txt"
        inst_path = root / "instruments" / self.config.universe_file
        all_inst_path = root / "instruments" / "all.txt"
        feat_root = root / "features"

        if not cal_path.is_file():
            raise FileNotFoundError(f"Missing Qlib calendar file: {cal_path}")
        if not inst_path.is_file():
            raise FileNotFoundError(f"Missing Qlib instruments file: {inst_path}")
        if not feat_root.is_dir():
            raise FileNotFoundError(f"Missing Qlib features directory: {feat_root}")

        cal_dates = [
            dt.date.fromisoformat(line.strip()[:10])
            for line in cal_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not cal_dates:
            raise ValueError(f"Empty Qlib calendar: {cal_path}")
        cal_last_date = cal_dates[-1]
        date_to_cal_idx = {d: i for i, d in enumerate(cal_dates)}

        win_start = self.config.start_date or cal_dates[0]
        win_end = self.config.end_date or cal_last_date
        if win_start > win_end:
            raise ValueError(f"start_date ({win_start}) must be <= end_date ({win_end})")

        universe_bounds = _parse_instruments_file(inst_path)
        all_bounds = _parse_instruments_file(all_inst_path) if all_inst_path.is_file() else universe_bounds
        meta_map = (
            _load_stock_list_metadata(self.config.stock_list_metadata)
            if self.config.stock_list_metadata is not None
            else {}
        )

        # Select candidate symbols active at any point overlapping [win_start, win_end]
        candidates: list[tuple[str, str, str]] = []
        for raw_sym, (u_start, u_end) in sorted(universe_bounds.items()):
            if u_end < win_start or u_start > win_end:
                continue
            cid = canonical_cn_asset_id(raw_sym)
            board = classify_cn_board(cid)
            if self.config.mainboard_only and board not in _MAINBOARD_BOARDS:
                continue
            sym_dir = feat_root / raw_sym.lower()
            if not sym_dir.is_dir():
                sym_dir = feat_root / raw_sym
            if not sym_dir.is_dir():
                continue
            candidates.append((raw_sym, cid, board))

        if self.config.max_assets is not None:
            candidates = candidates[: int(self.config.max_assets)]

        if not candidates:
            raise ValueError(
                f"No symbols matched Qlib ingest filters (universe={self.config.universe_file}, "
                f"mainboard_only={self.config.mainboard_only}, range={win_start}..{win_end})"
            )

        bars_frames: list[pl.DataFrame] = []
        adj_frames: list[pl.DataFrame] = []
        master_frames: list[pl.DataFrame] = []
        delisted_count = 0

        for raw_sym, cid, board in candidates:
            sym_dir = feat_root / raw_sym.lower()
            if not sym_dir.is_dir():
                sym_dir = feat_root / raw_sym

            required_files = ("open.day.bin", "high.day.bin", "low.day.bin", "close.day.bin", "volume.day.bin", "factor.day.bin")
            if not all((sym_dir / fn).is_file() for fn in required_files):
                continue

            s_c, q_close = _read_qlib_bin(sym_dir / "close.day.bin")
            s_o, q_open = _read_qlib_bin(sym_dir / "open.day.bin")
            s_h, q_high = _read_qlib_bin(sym_dir / "high.day.bin")
            s_l, q_low = _read_qlib_bin(sym_dir / "low.day.bin")
            s_v, q_vol = _read_qlib_bin(sym_dir / "volume.day.bin")
            s_f, q_fac = _read_qlib_bin(sym_dir / "factor.day.bin")

            has_vwap = (sym_dir / "vwap.day.bin").is_file()
            has_amt = (sym_dir / "amount.day.bin").is_file()
            s_vw, q_vwap = _read_qlib_bin(sym_dir / "vwap.day.bin") if has_vwap else (s_c, q_close.copy())
            s_a, q_amt = _read_qlib_bin(sym_dir / "amount.day.bin") if has_amt else (s_c, np.full_like(q_close, np.nan))

            # Align all feature vectors on common calendar slice [start_i, end_i)
            start_i = max(s_c, s_o, s_h, s_l, s_v, s_f, s_vw, s_a)
            end_i = min(
                s_c + len(q_close),
                s_o + len(q_open),
                s_h + len(q_high),
                s_l + len(q_low),
                s_v + len(q_vol),
                s_f + len(q_fac),
                s_vw + len(q_vwap),
                s_a + len(q_amt),
                len(cal_dates),
            )
            if end_i <= start_i:
                continue

            def _sl(arr: np.ndarray, s0: int, si: int = start_i, ei: int = end_i) -> np.ndarray:
                return arr[si - s0 : ei - s0]

            c_arr = _sl(q_close, s_c)
            o_arr = _sl(q_open, s_o)
            h_arr = _sl(q_high, s_h)
            l_arr = _sl(q_low, s_l)
            v_arr = _sl(q_vol, s_v)
            f_arr = _sl(q_fac, s_f)
            vw_arr = _sl(q_vwap, s_vw)
            a_arr = _sl(q_amt, s_a)

            n = end_i - start_i
            sym_dates = cal_dates[start_i:end_i]

            # Valid factor & close mask
            valid_fac = np.isfinite(f_arr) & (f_arr > 0.0)
            valid_bar = valid_fac & np.isfinite(c_arr) & (c_arr > 0.0)
            if int(valid_bar.sum()) < self.config.min_valid_bars:
                continue

            # Reconstruct unadjusted prices and share/RMB volumes
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_c = np.where(valid_bar, c_arr / f_arr, np.nan)
                raw_o = np.where(valid_bar & np.isfinite(o_arr) & (o_arr > 0.0), o_arr / f_arr, raw_c)
                raw_h = np.where(valid_bar & np.isfinite(h_arr) & (h_arr > 0.0), h_arr / f_arr, raw_c)
                raw_l = np.where(valid_bar & np.isfinite(l_arr) & (l_arr > 0.0), l_arr / f_arr, raw_c)
                raw_vw = np.where(valid_bar & np.isfinite(vw_arr) & (vw_arr > 0.0), vw_arr / f_arr, raw_c)
                raw_v = np.where(
                    valid_bar & np.isfinite(v_arr) & (v_arr > 0.0),
                    v_arr * f_arr * self.config.volume_lot_size,
                    0.0,
                )
                if has_amt:
                    raw_a = np.where(
                        valid_bar & np.isfinite(a_arr) & (a_arr > 0.0),
                        a_arr * self.config.amount_unit_scale,
                        raw_v * raw_vw,
                    )
                else:
                    raw_a = raw_v * raw_vw

            # Forward-fill prices & adj_factor across suspended bars so schema has clean finite floats
            first_valid = int(np.argmax(valid_bar))
            last_valid = n - 1 - int(np.argmax(valid_bar[::-1]))

            # Trim leading/trailing empty padding outside the stock's actual life
            sym_dates = sym_dates[first_valid : last_valid + 1]
            raw_c = raw_c[first_valid : last_valid + 1]
            raw_o = raw_o[first_valid : last_valid + 1]
            raw_h = raw_h[first_valid : last_valid + 1]
            raw_l = raw_l[first_valid : last_valid + 1]
            raw_vw = raw_vw[first_valid : last_valid + 1]
            raw_v = raw_v[first_valid : last_valid + 1]
            raw_a = raw_a[first_valid : last_valid + 1]
            f_arr = f_arr[first_valid : last_valid + 1]
            valid_bar = valid_bar[first_valid : last_valid + 1]

            m = len(sym_dates)
            is_suspended = (~valid_bar) | (raw_v <= 0.0) | (raw_a <= 0.0)

            # Forward-fill raw_c and adj_factor across interior suspensions
            for k in range(1, m):
                if not np.isfinite(raw_c[k]) or raw_c[k] <= 0.0:
                    raw_c[k] = raw_c[k - 1]
                if not np.isfinite(f_arr[k]) or f_arr[k] <= 0.0:
                    f_arr[k] = f_arr[k - 1]
                if not np.isfinite(raw_o[k]) or raw_o[k] <= 0.0:
                    raw_o[k] = raw_c[k]
                if not np.isfinite(raw_h[k]) or raw_h[k] <= 0.0:
                    raw_h[k] = raw_c[k]
                if not np.isfinite(raw_l[k]) or raw_l[k] <= 0.0:
                    raw_l[k] = raw_c[k]
                if not np.isfinite(raw_vw[k]) or raw_vw[k] <= 0.0:
                    raw_vw[k] = raw_c[k]

            # Guarantee OHLC consistency
            raw_h = np.maximum(raw_h, np.maximum(raw_o, raw_c))
            raw_l = np.minimum(raw_l, np.minimum(raw_o, raw_c))
            raw_vw = np.clip(raw_vw, raw_l, raw_h)
            raw_v = np.where(is_suspended, 0.0, raw_v)
            raw_a = np.where(is_suspended, 0.0, raw_a)

            # Previous raw close (strictly lagged, exact tick)
            prev_c = np.empty(m, dtype=np.float64)
            prev_c[0] = raw_o[0]
            prev_c[1:] = raw_c[:-1]

            # Ex-dividend / split detection from factor jumps
            ex_div = np.zeros(m, dtype=bool)
            if m > 1:
                ex_div[1:] = np.abs(f_arr[1:] / np.maximum(f_arr[:-1], 1e-12) - 1.0) > 1e-5

            # Exact rolling ADV 20d & slow ADV 60d (for size proxy when float_mkt_cap is unavailable)
            cs_a = np.cumsum(np.insert(raw_a, 0, 0.0))
            idx_arr = np.arange(1, m + 1)
            win20_start = np.maximum(0, idx_arr - 20)
            adv_20d = (cs_a[idx_arr] - cs_a[win20_start]) / np.maximum(idx_arr - win20_start, 1)
            win60_start = np.maximum(0, idx_arr - 60)
            adv_60d = (cs_a[idx_arr] - cs_a[win60_start]) / np.maximum(idx_arr - win60_start, 1)

            # Metadata enrichment (list_date, delist_date, industry_l1)
            in_meta = cid in meta_map
            meta_entry = meta_map.get(cid, {})
            all_s, all_e = all_bounds.get(raw_sym, (sym_dates[0], sym_dates[-1]))
            list_date = meta_entry.get("list_date") or min(all_s, sym_dates[0])
            delist_date = meta_entry.get("delist_date")
            if not in_meta and delist_date is None:
                last_seen_idx = date_to_cal_idx.get(max(all_e, sym_dates[-1]), len(cal_dates) - 1)
                if (len(cal_dates) - 1 - last_seen_idx) > 20:
                    delist_date = sym_dates[-1]
            if delist_date is not None:
                delisted_count += 1
            industry_l1 = meta_entry.get("industry_l1") or "UNKNOWN"

            # Exact listed_trading_days computed over the full exchange calendar
            list_cal_idx = date_to_cal_idx.get(list_date)
            if list_cal_idx is None:
                # Binary search first calendar date >= list_date
                list_cal_idx = int(np.searchsorted(cal_dates, list_date))
            sym_cal_indices = np.array([date_to_cal_idx[d] for d in sym_dates], dtype=np.int32)
            listed_days = np.maximum(0, sym_cal_indices - list_cal_idx).astype(np.int32)

            # Slice to requested [win_start, win_end] AFTER full-history adv/listed_days/prev_close!
            in_win = np.array([(d >= win_start) and (d <= win_end) for d in sym_dates], dtype=bool)
            if int(in_win.sum()) < self.config.min_valid_bars:
                continue

            w_dates = [d for d, keep in zip(sym_dates, in_win, strict=True) if keep]
            nw = len(w_dates)
            limit_pct = _board_limit_pct(board)
            w_prev_c = prev_c[in_win]
            w_adv20 = np.maximum(adv_20d[in_win], 1.0)
            w_adv60 = np.maximum(adv_60d[in_win], 1.0)
            # Slow liquidity-based size proxy (distinct from 20d ADV so liquidity style stays non-degenerate)
            w_float_cap = np.maximum(w_adv60 * 20.0, 1e8)
            w_total_cap = w_float_cap * 1.25

            bars_frames.append(
                pl.DataFrame(
                    {
                        "trade_date": w_dates,
                        "asset_id": [cid] * nw,
                        "open": raw_o[in_win],
                        "high": raw_h[in_win],
                        "low": raw_l[in_win],
                        "close": raw_c[in_win],
                        "vwap": raw_vw[in_win],
                        "volume": raw_v[in_win],
                        "amount": raw_a[in_win],
                    }
                )
            )
            adj_frames.append(
                pl.DataFrame(
                    {
                        "trade_date": w_dates,
                        "asset_id": [cid] * nw,
                        "adj_factor": f_arr[in_win],
                        "ex_div_flag": ex_div[in_win],
                    }
                )
            )
            master_frames.append(
                pl.DataFrame(
                    {
                        "trade_date": w_dates,
                        "asset_id": [cid] * nw,
                        "board": [board] * nw,
                        "list_date": [list_date] * nw,
                        "delist_date": [delist_date] * nw,
                        "listed_trading_days": listed_days[in_win],
                        "is_st": np.zeros(nw, dtype=bool),
                        "is_suspended": is_suspended[in_win],
                        "prev_close": w_prev_c,
                        "limit_pct": np.full(nw, limit_pct, dtype=np.float64),
                        "limit_up_price": np.round(w_prev_c * (1.0 + limit_pct), 2),
                        "limit_down_price": np.round(w_prev_c * (1.0 - limit_pct), 2),
                        "industry_l1": [industry_l1] * nw,
                        "float_mkt_cap": w_float_cap,
                        "total_mkt_cap": w_total_cap,
                        "adv_20d": w_adv20,
                    },
                    schema=SECURITY_MASTER_PIT_SCHEMA,
                )
            )

        if not bars_frames:
            raise ValueError(
                f"Qlib ingest produced 0 valid assets in {win_start}..{win_end} "
                f"(min_valid_bars={self.config.min_valid_bars})"
            )

        bars_df = validate_table_schema(pl.concat(bars_frames), BARS_DAILY_REQUIRED_SCHEMA, "bars_daily")
        adj_df = validate_table_schema(pl.concat(adj_frames), ADJ_FACTORS_SCHEMA, "adj_factors")
        master_df = validate_table_schema(
            pl.concat(master_frames), SECURITY_MASTER_PIT_SCHEMA, "security_master_pit"
        )

        self.last_provenance = {
            "adapter": "QlibBinCNAdapter",
            "universe_file": self.config.universe_file,
            "mainboard_only": self.config.mainboard_only,
            "n_assets": len(bars_frames),
            "n_delisted_or_ended": delisted_count,
            "window": [win_start.isoformat(), win_end.isoformat()],
            "field_provenance": {
                "ohlcv_vwap_amount_adj_factor": "exact_qlib_bin",
                "board_and_limit_prices": "exact_ticker_prefix_and_rmb_tick",
                "is_suspended": "exact_volume_and_bar_presence",
                "list_date_and_delist_date": (
                    "enriched_stock_list_metadata"
                    if self.config.stock_list_metadata is not None
                    else "inferred_from_qlib_full_history_and_all_txt"
                ),
                "is_st": "proxy_default_false_unavailable_in_qlib_bin",
                "industry_l1": (
                    "enriched_stock_list_metadata"
                    if any(v.get("industry_l1") for v in meta_map.values())
                    else "proxy_unknown_unavailable_in_qlib_bin"
                ),
                "float_mkt_cap": "proxy_20x_adv_60d_unavailable_in_qlib_bin",
            },
        }
        return RawPITTables(bars_daily=bars_df, adj_factors=adj_df, security_master_pit=master_df)


def ingest_qlib_cn_snapshot(
    qlib_source: Path,
    snapshot_out_dir: Path,
    *,
    config: QlibIngestConfig | None = None,
    manifest_path: Path | None = None,
    extract_dir: Path | None = None,
    overwrite: bool = False,
) -> PITSnapshot:
    """Convert a Qlib CN directory or .tar.gz archive into a sealed SHA-256 PITSnapshot."""
    cfg = config or QlibIngestConfig()
    src = Path(qlib_source)
    out_dir = Path(snapshot_out_dir)
    if (out_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"Snapshot manifest already exists at {out_dir / 'manifest.json'}")
    if extract_dir is not None:
        ext_res = Path(extract_dir).expanduser().resolve()
        out_res = out_dir.expanduser().resolve()
        if ext_res == out_res or out_res in ext_res.parents or ext_res in out_res.parents:
            raise ValueError(
                f"extract_dir ({extract_dir}) must not overlap with snapshot_out_dir ({snapshot_out_dir})"
            )

    archive_info: dict[str, Any] = {}
    adapter = QlibBinCNAdapter(cfg)

    if src.is_file() and src.name.endswith((".tar.gz", ".tgz")):
        if manifest_path is not None:
            archive_info = verify_qlib_archive(src, manifest_path)
        if extract_dir is not None:
            qlib_dir = extract_qlib_archive(src, extract_dir)
            tables = adapter.load_tables(qlib_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="null_alpha_qlib_") as tmp_dir:
                qlib_dir = extract_qlib_archive(src, Path(tmp_dir))
                tables = adapter.load_tables(qlib_dir)
    elif src.is_dir():
        tables = adapter.load_tables(src)
    else:
        raise FileNotFoundError(f"Qlib source must be a directory or .tar.gz archive: {src}")

    trade_dates = sorted(tables.bars_daily["trade_date"].unique().to_list())
    oos_start = cfg.oos_lockbox_start
    if oos_start is None and len(trade_dates) >= 20:
        oos_start = trade_dates[int(len(trade_dates) * 0.75)]

    metadata = dict(adapter.last_provenance)
    if archive_info:
        metadata["archive_provenance"] = archive_info

    return build_snapshot(
        snapshot_out_dir,
        bars_daily=tables.bars_daily,
        adj_factors=tables.adj_factors,
        security_master_pit=tables.security_master_pit,
        source_kind="qlib_cn",
        oos_lockbox_start=oos_start,
        metadata=metadata,
        overwrite=overwrite,
    )
