"""Deterministic zero-CDN single-file offline HTML renderer strictly driven by audit.json."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from null_alpha.contracts.audit import AuditReport
from null_alpha.contracts.canonical import canonical_json, canonical_sha256, sanitize_json

__all__ = ["render_audit_html", "write_audit_html"]


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline <script> embedding (prevents </script> breakout)."""
    raw = json.dumps(sanitize_json(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float) and math.isfinite(val):
        return f"{val:.{digits}f}"
    return "—"


def _badge(status: str) -> str:
    cls = {"PASS": "badge-pass", "WARN": "badge-warn", "REJECT": "badge-reject"}.get(status, "badge-warn")
    return f'<span class="badge {cls}">{html.escape(status)}</span>'


def _svg_ic_decay(ic_raw: Mapping[str, Any], ic_ortho: Mapping[str, Any]) -> str:
    horizons = sorted(ic_raw.keys(), key=lambda k: int(k))
    if not horizons:
        return "<p class='muted'>No IC decay data.</p>"
    vals = [abs(float(ic_raw[h].get("mean", 0.0))) for h in horizons] + [
        abs(float(ic_ortho.get(h, {}).get("mean", 0.0))) for h in horizons
    ]
    max_abs = max(max(vals, default=0.01), 0.01)
    w, h_svg = 520, 190
    pad_l, pad_r, pad_t, pad_b = 44, 16, 20, 32
    plot_w = w - pad_l - pad_r
    plot_h = h_svg - pad_t - pad_b
    zero_y = pad_t + plot_h / 2.0
    step = plot_w / max(len(horizons), 1)
    bar_w = min(22.0, step * 0.30)

    parts = [
        f'<svg viewBox="0 0 {w} {h_svg}" class="chart-svg" role="img" aria-label="IC Decay">',
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" stroke="#cbd5e1" stroke-width="1"/>',
        f'<text x="4" y="{pad_t + 8}" class="ax">+{max_abs:.3f}</text>',
        f'<text x="4" y="{zero_y + 4:.1f}" class="ax">0.000</text>',
        f'<text x="4" y="{h_svg - pad_b}" class="ax">-{max_abs:.3f}</text>',
    ]
    for idx, hz in enumerate(horizons):
        cx = pad_l + (idx + 0.5) * step
        for offset, data_map, color in ((-bar_w - 2, ic_raw, "#64748b"), (2, ic_ortho, "#2563eb")):
            v = float(data_map.get(hz, {}).get("mean", 0.0))
            bh = (abs(v) / max_abs) * (plot_h / 2.0 - 4.0)
            y = zero_y - bh if v >= 0 else zero_y
            parts.append(
                f'<rect x="{cx + offset:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.0):.1f}" fill="{color}" rx="2">'
                f"<title>h={html.escape(hz)}d: {v:.4f}</title></rect>"
            )
        parts.append(f'<text x="{cx:.1f}" y="{h_svg - 10}" text-anchor="middle" class="ax">{html.escape(hz)}d</text>')
    parts.append(
        f'<rect x="{w - 155}" y="4" width="10" height="10" fill="#64748b"/><text x="{w - 141}" y="13" class="ax">Raw IC</text>'
        f'<rect x="{w - 85}" y="4" width="10" height="10" fill="#2563eb"/><text x="{w - 71}" y="13" class="ax">Ortho IC</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _svg_bar_series(items: list[tuple[str, float]], *, label: str, pos_color: str = "#0d9488", neg_color: str = "#dc2626") -> str:
    if not items:
        return f"<p class='muted'>No {html.escape(label)} data.</p>"
    max_abs = max(max(abs(v) for _, v in items), 1e-6)
    w, h_svg = 520, 170
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 30
    plot_w = w - pad_l - pad_r
    plot_h = h_svg - pad_t - pad_b
    zero_y = pad_t + plot_h / 2.0
    step = plot_w / len(items)
    bar_w = min(36.0, step * 0.55)

    parts = [
        f'<svg viewBox="0 0 {w} {h_svg}" class="chart-svg" role="img" aria-label="{html.escape(label)}">',
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" stroke="#cbd5e1" stroke-width="1"/>',
    ]
    for idx, (name, val) in enumerate(items):
        cx = pad_l + (idx + 0.5) * step
        bh = (abs(val) / max_abs) * (plot_h / 2.0 - 6.0)
        y = zero_y - bh if val >= 0 else zero_y
        color = pos_color if val >= 0 else neg_color
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.0):.1f}" fill="{color}" rx="2">'
            f"<title>{html.escape(name)}: {val:.5f}</title></rect>"
        )
        parts.append(f'<text x="{cx:.1f}" y="{h_svg - 10}" text-anchor="middle" class="ax">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_heatmap_2d(ablation: Mapping[str, Any] | None) -> str:
    if not ablation or not ablation.get("sharpe_grid"):
        return "<p class='muted'>No 2D parameter grid configured.</p>"
    grid: list[list[float]] = ablation["sharpe_grid"]
    axes: list[list[Any]] = ablation.get("axis_values", [])
    names: list[str] = ablation.get("param_names", [])
    center = ablation.get("center_coords", [-1, -1])
    rows, cols = len(grid), len(grid[0])
    flat = [v for row in grid for v in row]
    max_abs = max(max(abs(v) for v in flat), 0.1)
    cell_w, cell_h = 68, 36
    pad_l, pad_t = 76, 36
    w = pad_l + cols * cell_w + 16
    h_svg = pad_t + rows * cell_h + 24

    parts = [f'<svg viewBox="0 0 {w} {h_svg}" class="chart-svg" role="img" aria-label="2D Parameter Ablation">']
    for j in range(cols):
        lbl = str(axes[1][j]) if len(axes) > 1 and j < len(axes[1]) else str(j)
        parts.append(f'<text x="{pad_l + (j + 0.5) * cell_w:.1f}" y="{pad_t - 10}" text-anchor="middle" class="ax">{html.escape(lbl)}</text>')
    for i in range(rows):
        lbl = str(axes[0][i]) if len(axes) > 0 and i < len(axes[0]) else str(i)
        parts.append(f'<text x="{pad_l - 8}" y="{pad_t + (i + 0.6) * cell_h:.1f}" text-anchor="end" class="ax">{html.escape(lbl)}</text>')
        for j in range(cols):
            val = float(grid[i][j])
            intensity = min(1.0, abs(val) / max_abs)
            if val >= 0:
                fill = f"rgba(13, 148, 136, {0.15 + 0.75 * intensity:.2f})"
            else:
                fill = f"rgba(220, 38, 38, {0.15 + 0.75 * intensity:.2f})"
            x = pad_l + j * cell_w
            y = pad_t + i * cell_h
            is_center = (i == center[0] and j == center[1])
            stroke = "#0f172a" if is_center else "#ffffff"
            sw = 2.5 if is_center else 1.0
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="3"/>'
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="middle" class="cell-txt">{val:.2f}</text>'
            )
    axis_note = " x ".join(names)
    parts.append(f'<text x="{pad_l}" y="{h_svg - 6}" class="ax">Grid: {html.escape(axis_note)} (bold border = selected params)</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_audit_html(audit: AuditReport | Mapping[str, Any]) -> str:
    """Pure deterministic function converting AuditReport / audit.json dict to offline HTML."""
    raw_obj = audit.to_dict() if isinstance(audit, AuditReport) else dict(audit)
    payload = json.loads(canonical_json(raw_obj))
    if not isinstance(payload, dict):
        raise TypeError("audit payload must serialize to a JSON object")

    digest = canonical_sha256(payload)
    factor_name = str(payload.get("factor_name", "unknown"))
    overall = str(payload.get("overall_status", "REJECT"))
    profile = str(payload.get("thresholds", {}).get("profile", "screening"))
    market_id = str(payload.get("market_profile_id", "cn_a_mainboard"))
    perspective = str(payload.get("primary_perspective", "long_only_excess"))
    gates: dict[str, Any] = payload.get("gates", {})
    rejections: list[str] = list(payload.get("rejection_reasons", []))

    g1 = gates.get("gate1_hygiene", {})
    g2 = gates.get("gate2_execution", {})
    g3 = gates.get("gate3_falsify", {})
    g4 = gates.get("gate4_oos_decay", {})

    # Build visual SVG fragments directly from fact JSON
    g1_m = g1.get("metrics", {})
    svg_ic = _svg_ic_decay(g1_m.get("ic_decay_raw", {}), g1_m.get("ic_decay_ortho", {}))

    q_map = g1_m.get("quantiles_ortho", {}).get("mean_return_by_quantile", {})
    svg_quant = _svg_bar_series([(k, float(v)) for k, v in q_map.items()], label="Quantile Returns")

    style_map = g1_m.get("style_exposures", {})
    svg_styles = _svg_bar_series(
        [(k, float(v)) for k, v in style_map.items()],
        label="Style Exposures",
        pos_color="#2563eb",
        neg_color="#d97706",
    )

    g3_m = g3.get("metrics", {})
    svg_heat = _svg_heatmap_2d(g3_m.get("ablation_2d"))

    g4_m = g4.get("metrics", {})
    trend_buckets = g4_m.get("temporal_ic_trend_ortho", {}).get("buckets", [])
    svg_trend = _svg_bar_series(
        [(str(b["bucket"]), float(b["mean_ic"])) for b in trend_buckets],
        label="Temporal IC Trend",
    )

    # Render gate check rows
    gate_sections: list[str] = []
    for gid in ("gate1_hygiene", "gate2_execution", "gate3_falsify", "gate4_oos_decay"):
        g = gates.get(gid)
        if not g:
            continue
        rows_html = []
        for chk in g.get("checks", []):
            rows_html.append(
                "<tr>"
                f"<td><code>{html.escape(str(chk.get('name')))}</code></td>"
                f"<td>{_badge(str(chk.get('status')))}</td>"
                f"<td><code>{html.escape(_fmt_num(chk.get('value')))}</code></td>"
                f"<td><code>{html.escape(str(chk.get('threshold')))}</code></td>"
                f"<td>{html.escape(str(chk.get('reason')))}</td>"
                "</tr>"
            )
        gate_sections.append(
            f"<section class='card'>"
            f"<div class='card-hd'><h2>{html.escape(gid)}</h2>{_badge(str(g.get('status')))}</div>"
            f"<table><thead><tr><th>Check</th><th>Status</th><th>Value</th><th>Threshold</th><th>Detail</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            f"</section>"
        )

    rej_html = (
        "<div class='alert-reject'><strong>Falsification Evidence Chain:</strong><ul>"
        + "".join(f"<li><code>{html.escape(r)}</code></li>" for r in rejections)
        + "</ul></div>"
        if rejections
        else "<div class='alert-pass'><strong>No hard falsification triggers fired.</strong></div>"
    )

    g2_m = g2.get("metrics", {})
    primary_lbl = "LO Excess Net Sharpe (Primary)" if perspective == "long_only_excess" else "LS Net Sharpe (Primary)"
    kpi_cards = [
        ("Overall Verdict", _badge(overall)),
        ("Ortho 1d IC / t_NW", f"{_fmt_num(g1_m.get('ic_decay_ortho', {}).get('1', {}).get('mean'))} / {_fmt_num(g1_m.get('ic_decay_ortho', {}).get('1', {}).get('t_stat'), 2)}"),
        (primary_lbl, f"{_fmt_num(g2_m.get('primary_net', {}).get('sharpe'), 2)} (LS aux: {_fmt_num(g2_m.get('long_short_net', {}).get('sharpe'), 2)})"),
        ("Perm p / SPA p", f"{_fmt_num(g3_m.get('permutation', {}).get('cs_pvalue'), 3)} / {_fmt_num(g3_m.get('spa', {}).get('pvalue_consistent'), 3)}"),
        ("PBO / DSR (M=" + str(payload.get("trial_count_m", 1)) + ")", f"{_fmt_num((g3_m.get('cscv_pbo') or {}).get('pbo'), 3)} / {_fmt_num(g3_m.get('dsr', {}).get('dsr'), 3)}"),
        ("OOS/IS IC Ratio", _fmt_num(g4_m.get("ic_retention_ratio_ortho"), 2)),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='kpi-lbl'>{html.escape(k)}</div><div class='kpi-val'>{v}</div></div>"
        for k, v in kpi_cards
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>null-alpha Audit — {html.escape(factor_name)}</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px; margin-bottom:18px; }}
  h1 {{ margin:0; font-size:22px; }}
  h2 {{ margin:0; font-size:16px; }}
  h3 {{ margin:0 0 8px 0; font-size:14px; color:#334155; }}
  .meta {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; }}
  .kpi-lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .kpi-val {{ font-size:18px; font-weight:700; margin-top:4px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:14px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px 16px; margin-bottom:14px; }}
  .card-hd {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
  .badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:700; }}
  .badge-pass {{ background:#dcfce7; color:#166534; }}
  .badge-warn {{ background:#fef9c3; color:#854d0e; }}
  .badge-reject {{ background:#fee2e2; color:#991b1b; }}
  .alert-reject {{ background:#fef2f2; border:1px solid #fecaca; color:#7f1d1d; border-radius:8px; padding:10px 14px; margin-bottom:16px; }}
  .alert-pass {{ background:#f0fdf4; border:1px solid #bbf7d0; color:#14532d; border-radius:8px; padding:10px 14px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
  .chart-svg {{ width:100%; height:auto; display:block; }}
  .ax {{ font-size:10px; fill:#475569; font-family:ui-monospace,monospace; }}
  .cell-txt {{ font-size:11px; fill:#0f172a; font-weight:600; font-family:ui-monospace,monospace; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  details pre {{ max-height:360px; overflow:auto; background:#0f172a; color:#e2e8f0; padding:12px; border-radius:6px; font-size:11px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>null-alpha Factor Falsification Report: <code>{html.escape(factor_name)}</code></h1>
      <div class="meta">
        Market: <code>{html.escape(market_id)}</code> ·
        Primary: <code>{html.escape(perspective)}</code> ·
        Gate Profile: <code>{html.escape(profile)}</code> ·
        Snapshot: <code>{html.escape(str(payload.get("snapshot_id")))}</code> ·
        Manifest SHA-256: <code>{html.escape(str(payload.get("manifest_sha256", ""))[:16])}</code> ·
        Audit Digest: <code>{digest[:16]}</code>
      </div>
    </div>
    <div>{_badge(overall)}</div>
  </header>

  {rej_html}
  <div class="kpis">{kpi_html}</div>

  <div class="grid2">
    <div class="card"><h3>IC Decay Spectrum (Raw vs 5-Style Orthogonalized)</h3>{svg_ic}</div>
    <div class="card"><h3>Orthogonalized Quantile Returns</h3>{svg_quant}</div>
    <div class="card"><h3>Raw Factor Style Exposures</h3>{svg_styles}</div>
    <div class="card"><h3>2D Parameter Plateau / Cliff Ablation (IS Sharpe)</h3>{svg_heat}</div>
  </div>
  <div class="card"><h3>Temporal IC Trend (IS &rarr; OOS Lockbox)</h3>{svg_trend}</div>

  {''.join(gate_sections)}

  <details class="card">
    <summary><strong>Canonical audit.json Fact Payload</strong></summary>
    <pre id="raw-json">{html.escape(json.dumps(payload, indent=2, sort_keys=True))}</pre>
  </details>
</div>
<script id="audit-fact-json" type="application/json">{_safe_json_for_script(payload)}</script>
</body>
</html>
"""


def write_audit_html(audit: AuditReport | Mapping[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_audit_html(audit), encoding="utf-8")
    return path
