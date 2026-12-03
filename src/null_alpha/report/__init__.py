"""Deterministic offline report rendering."""

from __future__ import annotations

from null_alpha.report.html_renderer import render_audit_html, write_audit_html
from null_alpha.report.scoreboard_renderer import render_scoreboard_html, write_scoreboard_html

__all__ = [
    "render_audit_html",
    "render_scoreboard_html",
    "write_audit_html",
    "write_scoreboard_html",
]
