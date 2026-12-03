# null-alpha

Cross-sectional multi-factor falsification and backtesting laboratory (**做深，不做大**).

- **Architecture**: Market-agnostic **Kernel** decoupled from pluggable **`MarketProfile`** adapters.
- **Stage 1 Target Market**: China A-share Shanghai/Shenzhen Mainboard ordinary shares (`cn_a_mainboard`, retaining delisted mainboard stocks, strictly excluding ChiNext `300/301`, STAR `688/689`, and BSE `43/83/87/92`; daily PIT filtering excludes `ST/*ST`, suspended stocks, and IPOs with `< 60` listed trading days). Extension stubs reserved for `us_equity` and `crypto_perp`.
- **Primary Decision Perspective (`cn_a_mainboard`)**: **Long-Only Excess** relative to the tradable equal-weight mainboard benchmark (Long-Short reported as auxiliary diagnostic).

## Modules

- **Market Profiles (`null_alpha.profiles`)**: `MarketProfile` protocol ([base.py](src/null_alpha/profiles/base.py)), Stage 1 `cn_a_mainboard` ([cn_a_mainboard.py](src/null_alpha/profiles/cn_a_mainboard.py)), and `us_equity` / `crypto_perp` extension stubs ([stubs.py](src/null_alpha/profiles/stubs.py)).
- **PIT Raw Panel Layer (`null_alpha.pit`)**: Immutable Parquet snapshots (`bars_daily`, independent `adj_factors`, `security_master_pit` with `board` & `listed_trading_days`) sealed by SHA-256 `manifest.json`, plus truncated read-only `PITPanelView(as_of=t)` masking future rows and future `delist_date`.
- **Gate 1 · Causal Hygiene & Fast Screening (`null_alpha.gates.gate1_hygiene`)**: Truncated re-computation causal invariance probe (`factor(data[:t])[t] == factor(data[:T])[t]`), MAD winsorization, SW L1 industry + multi-style orthogonalization, Spearman IC decay spectrum ($h \in \{1,5,10,21,63\}$), overlapping-window Newey-West HAC, and 5-quantile monotonicity.
- **Gate 2 · Mainboard Execution & Cost Attribution (`null_alpha.gates.gate2_execution`)**: Strict $T+1$ Open/VWAP execution, unadjusted $\pm 10\%$ limit-up buy blocks (cash retained) & limit-down/suspension carryover, bilateral commission + `0.05%` sell stamp duty + $\sqrt{\text{ADV}}$ market impact, Long-Only Excess primary + Long-Short auxiliary, ExTopN (dates & assets), and `< 1e-9` accounting conservation.
- **Gate 3 · High-Compute Statistical Falsification (`null_alpha.gates.gate3_falsify`)**: Numba 1,000x cross-sectional & block-signflip permutation tests, 2D parameter plateau/cliff ablation, CSCV / PBO, hash-chained `TrialLedger` tracking total trials $M$, `arch` Hansen SPA / WRC & StationaryBootstrap, and Bailey–López de Prado DSR.
- **Gate 4 · OOS Lockbox Decay & Offline Report (`null_alpha.gates.gate4_oos`, `null_alpha.report`)**: Read-only OOS Lockbox split, IS vs OOS IC/Sharpe retention, temporal IC trend slope, canonical `audit.json`, and deterministic zero-CDN single-file offline HTML report.
- **Golden & Price-Volume Trial Zoo (`null_alpha.zoo`)**: 3 academic calibration benchmarks (`rev21`, `ivol`, `amihud`) + 6 causal China A-share price-volume factors (`pv_corr20`, `amp20`, `overnight_rev20`, `intraday_rev20`, `vol_shock20`, `skew20`), plus a dynamic custom factor plugin loader (`--factor path/to/my_factors.py:my_fn`).
- **Open-Source Real A-Share Ingestion & Batch Scoreboard (`null_alpha.pit.adapters.qlib_cn`, `null_alpha.batch`)**: Offline pure-NumPy/Polars converter for `chenditc/investment_data` Qlib CN releases (with SHA-256 verification and historical delisted stock retention), isolated CLI downloader (`fetch-qlib-cn`), and multi-factor `batch-audit` with zero-CDN offline HTML comparison scoreboard.

## Quick Start

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,reconcile]"

# Run all automated pytest Oracles + MarketProfile, Qlib ingest, batch runner & architecture contracts
.venv/bin/pytest -v

# 1) Build synthetic multi-board PIT snapshot and run a 9-factor batch trial
.venv/bin/null-alpha build-synthetic --out ./snapshots/demo --assets 120 --days 320
.venv/bin/null-alpha batch-audit \
  --snapshot ./snapshots/demo \
  --market cn_a_mainboard \
  --factors all \
  --profile screening \
  --out-dir ./artifacts/demo_batch

# 2) Download verified open-source real China A-share mainboard data (chenditc/investment_data) & trial run
.venv/bin/null-alpha fetch-qlib-cn \
  --cache-dir ./data_cache \
  --with-dolthub-list \
  --universe csi800.txt \
  --start 2021-01-01 \
  --end 2026-12-02 \
  --oos-start 2025-01-01 \
  --out ./snapshots/cn_mainboard_real

.venv/bin/null-alpha batch-audit \
  --snapshot ./snapshots/cn_mainboard_real \
  --market cn_a_mainboard \
  --factors all \
  --horizon 5 \
  --rebalance-freq 5 \
  --profile screening \
  --out-dir ./artifacts/real_mainboard_batch

# Or pass your own Python factor plugin (FactorSpec or callable(view, params) -> DataFrame):
# .venv/bin/null-alpha audit --snapshot ./snapshots/cn_mainboard_real \
#   --factor ./my_factors.py:my_alpha_fn --out-json ./artifacts/my_alpha.json --out-html ./artifacts/my_alpha.html
```

Pass `--skip-gate3` for fast daily screening, or `--profile strict` for publication-grade auditing.
