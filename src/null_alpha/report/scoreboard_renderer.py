"""Deterministic zero-CDN single-file offline HTML comparison scoreboard driven strictly by batch_summary.json."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from null_alpha.batch import BatchAuditSummary
from null_alpha.contracts.canonical import canonical_json, canonical_sha256
from null_alpha.report.html_renderer import _safe_json_for_script

__all__ = ["render_scoreboard_html", "write_scoreboard_html"]


def _fmt(val: Any, digits: int = 3, pct: bool = False) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        v = float(val)
        return f"{v * 100.0:.{digits}f}%" if pct else f"{v:.{digits}f}"
    return "—"


def _badge(status: str) -> str:
    cls = {"PASS": "b-pass", "WARN": "b-warn", "REJECT": "b-rej"}.get(status, "b-warn")
    return f'<span class="badge {cls}">{html.escape(status)}</span>'


def _svg_sharpe_chart(rows: list[dict[str, Any]]) -> str:
    scored = [
        (str(r["factor_name"]), float(r["primary_net_sharpe"]), str(r["overall_status"]))
        for r in rows
        if isinstance(r.get("primary_net_sharpe"), (int, float))
        and math.isfinite(float(r["primary_net_sharpe"]))
    ]
    if not scored:
        return "<p class='muted'>No Gate 2 Sharpe data available (factors stopped at Gate 1).</p>"

    w = 720
    row_h = 30
    pad_l, pad_r, pad_t, pad_b = 140, 72, 18, 22
    h_svg = pad_t + pad_b + row_h * len(scored)
    max_abs = max(max(abs(v) for _, v, _ in scored), 0.5)
    plot_w = w - pad_l - pad_r
    zero_x = pad_l + plot_w / 2.0

    parts = [
        f'<svg viewBox="0 0 {w} {h_svg}" class="chart-svg" role="img" aria-label="Primary Net Sharpe Comparison">',
        f'<line x1="{zero_x:.1f}" y1="{pad_t - 4}" x2="{zero_x:.1f}" y2="{h_svg - pad_b}" stroke="#94a3b8" stroke-width="1"/>',
    ]
    color_map = {"PASS": "#0d9488", "WARN": "#d97706", "REJECT": "#dc2626"}
    for i, (name, val, status) in enumerate(scored):
        cy = pad_t + i * row_h + row_h / 2.0
        bw = (abs(val) / max_abs) * (plot_w / 2.0 - 6.0)
        x = zero_x if val >= 0 else zero_x - bw
        col = color_map.get(status, "#64748b")
        parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" class="lbl">{html.escape(name)}</text>'
            f'<rect x="{x:.1f}" y="{cy - 9:.1f}" width="{max(bw, 2.0):.1f}" height="18" fill="{col}" rx="3">'
            f"<title>{html.escape(name)}: Sharpe={val:.3f} ({html.escape(status)})</title></rect>"
            f'<text x="{(x + bw + 6) if val >= 0 else (x - 6):.1f}" y="{cy + 4:.1f}" '
            f'text-anchor="{"start" if val >= 0 else "end"}" class="val">{val:+.2f}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_scoreboard_html(summary: BatchAuditSummary | Mapping[str, Any]) -> str:
    """Render a deterministic zero-CDN offline HTML comparison scoreboard from BatchAuditSummary."""
    raw_obj = summary.to_dict() if isinstance(summary, BatchAuditSummary) else dict(summary)
    data = json.loads(canonical_json(raw_obj))
    digest = canonical_sha256(data)
    rows = list(data.get("rows", []))
    counts = data.get("counts", {})
    snap_meta = data.get("snapshot_metadata", {})
    prov = snap_meta.get("field_provenance", {})

    table_rows_html: list[str] = []
    for r in rows:
        fname = html.escape(str(r.get("factor_name", "")))
        desc = html.escape(str(r.get("description", "")))
        status = str(r.get("overall_status", "WARN"))
        html_link = r.get("html_relpath")
        name_cell = (
            f'<a href="{html.escape(str(html_link))}"><strong>{fname}</strong></a>'
            if html_link
            else f"<strong>{fname}</strong>"
        )
        g_pills = "".join(
            f'<span class="gp { {"PASS": "b-pass", "WARN": "b-warn", "REJECT": "b-rej"}.get(st, "b-warn") }" '
            f'title="{html.escape(gid)}: {html.escape(st)}">{html.escape(gid.replace("gate", "G").split("_")[0])}</span>'
            for gid, st in r.get("gate_statuses", {}).items()
        )
        table_rows_html.append(
            f'<tr data-status="{html.escape(status)}">'
            f"<td>{name_cell}<div class='sub'>{desc}</div></td>"
            f"<td>{_badge(status)}<div class='g-row'>{g_pills}</div></td>"
            f"<td class='num'>{_fmt(r.get('raw_ic_t'), 2)}</td>"
            f"<td class='num'>{_fmt(r.get('ortho_ic_t'), 2)}</td>"
            f"<td class='num'>{_fmt(r.get('primary_net_sharpe'), 2)}</td>"
            f"<td class='num'>{_fmt(r.get('primary_net_ann_return'), 1, pct=True)}</td>"
            f"<td class='num'>{_fmt(r.get('avg_one_way_turnover'), 1, pct=True)}</td>"
            f"<td class='num'>{_fmt(r.get('perm_p_value'), 3)}</td>"
            f"<td class='num'>{_fmt(r.get('spa_p_value'), 3)}</td>"
            f"<td class='num'>{_fmt(r.get('dsr'), 2)}</td>"
            f"<td class='num'>{_fmt(r.get('oos_ic_retention'), 2)}</td>"
            f"<td class='reason'>{html.escape(str(r.get('primary_reason', '')))}</td>"
            "</tr>"
        )

    prov_html = ""
    if prov:
        prov_items = "".join(
            f"<li><code>{html.escape(str(k))}</code>: {html.escape(str(v))}</li>"
            for k, v in sorted(prov.items())
        )
        prov_html = (
            "<section class='card'><h2>Snapshot Data Provenance</h2>"
            f"<ul class='prov-list'>{prov_items}</ul></section>"
        )

    payload_json = _safe_json_for_script(data)
    title = f"null-alpha Batch Scoreboard · {data.get('market_profile_id', '')} · {data.get('snapshot_id', '')}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
:root {{
  --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569; --line: #e2e8f0;
  --pass-bg: #dcfce7; --pass-fg: #166534;
  --warn-bg: #fef3c7; --warn-fg: #92400e;
  --rej-bg: #fee2e2; --rej-fg: #991b1b;
  --accent: #1d4ed8;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }}
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px 48px; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 20px; }}
h1 {{ margin: 0 0 6px; font-size: 22px; }}
h2 {{ margin: 0 0 12px; font-size: 16px; }}
.meta {{ color: var(--muted); font-size: 13px; }}
.meta code {{ background: #eef2ff; padding: 1px 6px; border-radius: 4px; color: #1e3a8a; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
.kpi .k {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .v {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin-bottom: 18px; overflow-x: auto; }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
.pill {{ border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 5px 12px; border-radius: 999px; cursor: pointer; font-size: 13px; }}
.pill.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; text-align: left; }}
th {{ font-size: 12px; color: var(--muted); background: #f1f5f9; white-space: nowrap; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.reason {{ max-width: 280px; font-size: 12px; color: var(--muted); }}
.sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
.b-pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
.b-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
.b-rej {{ background: var(--rej-bg); color: var(--rej-fg); }}
.g-row {{ display: flex; gap: 3px; margin-top: 4px; }}
.gp {{ font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px; }}
.chart-svg {{ width: 100%; max-width: 780px; height: auto; display: block; }}
.lbl {{ font-size: 12px; fill: #0f172a; font-weight: 600; }}
.val {{ font-size: 11px; fill: #334155; font-variant-numeric: tabular-nums; }}
.muted {{ color: var(--muted); font-size: 13px; }}
.prov-list {{ margin: 0; padding-left: 18px; font-size: 13px; color: var(--muted); }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>null-alpha · Cross-Sectional Factor Falsification Scoreboard</h1>
      <div class="meta">
        Market: <code>{html.escape(str(data.get("market_profile_id", "")))}</code> ·
        Primary: <code>{html.escape(str(data.get("primary_perspective", "")))}</code> ·
        Profile: <code>{html.escape(str(data.get("gate_profile", "")))}</code> ·
        Snapshot: <code>{html.escape(str(data.get("snapshot_id", "")))}</code> ·
        IS End: <code>{html.escape(str(data.get("is_end_date", "")))}</code> ·
        OOS Start: <code>{html.escape(str(data.get("oos_lockbox_start") or "N/A"))}</code>
      </div>
    </div>
    <div class="meta">Scoreboard SHA-256: <code>{digest[:16]}</code></div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="k">Factors Audited</div><div class="v">{int(data.get("n_factors", 0))}</div></div>
    <div class="kpi"><div class="k">PASS</div><div class="v" style="color:var(--pass-fg)">{int(counts.get("PASS", 0))}</div></div>
    <div class="kpi"><div class="k">WARN (Soft)</div><div class="v" style="color:var(--warn-fg)">{int(counts.get("WARN", 0))}</div></div>
    <div class="kpi"><div class="k">REJECT (Falsified)</div><div class="v" style="color:var(--rej-fg)">{int(counts.get("REJECT", 0))}</div></div>
  </div>

  <section class="card">
    <h2>After-Cost Primary Net Sharpe ({html.escape(str(data.get("primary_perspective", "")))})</h2>
    {_svg_sharpe_chart(rows)}
  </section>

  <section class="card">
    <h2>Factor Falsification Matrix</h2>
    <div class="toolbar">
      <button class="pill active" data-filter="ALL">All ({len(rows)})</button>
      <button class="pill" data-filter="PASS">PASS ({int(counts.get("PASS", 0))})</button>
      <button class="pill" data-filter="WARN">WARN ({int(counts.get("WARN", 0))})</button>
      <button class="pill" data-filter="REJECT">REJECT ({int(counts.get("REJECT", 0))})</button>
    </div>
    <table id="scoreboard-table">
      <thead>
        <tr>
          <th>Factor</th>
          <th>Verdict</th>
          <th>Raw IC t</th>
          <th>Ortho IC t</th>
          <th>Net Sharpe</th>
          <th>Ann Ret</th>
          <th>Turnover</th>
          <th>Perm p</th>
          <th>SPA p</th>
          <th>DSR</th>
          <th>OOS IC Ret</th>
          <th>Primary Ruling</th>
        </tr>
      </thead>
      <tbody>
        {"".join(table_rows_html)}
      </tbody>
    </table>
  </section>

  {prov_html}
</div>
<script id="batch-summary-json" type="application/json">{payload_json}</script>
<script>
(function() {{
  var pills = document.querySelectorAll(".pill");
  var rows = document.querySelectorAll("#scoreboard-table tbody tr");
  pills.forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      pills.forEach(function(p) {{ p.classList.remove("active"); }});
      btn.classList.add("active");
      var f = btn.getAttribute("data-filter");
      rows.forEach(function(tr) {{
        tr.style.display = (f === "ALL" || tr.getAttribute("data-status") === f) ? "" : "none";
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def write_scoreboard_html(summary: BatchAuditSummary | Mapping[str, Any], out_path: Path) -> Path:
    """Write deterministic zero-CDN offline HTML comparison scoreboard."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_scoreboard_html(summary), encoding="utf-8")
    return out_path
