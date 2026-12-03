"""CLI-layer open-source China A-share data fetcher (strictly isolated from offline core kernel).

Downloads verified releases from the open-source ``chenditc/investment_data`` GitHub repository
(``qlib_bin.tar.gz`` + ``qlib_bin.manifest.json``) and optional ``ts_a_stock_list`` metadata from
DoltHub's public SQL API.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import polars as pl

from null_alpha.pit.adapters.qlib_cn import verify_qlib_archive

__all__ = [
    "DEFAULT_INVESTMENT_DATA_REPO",
    "fetch_dolthub_stock_list",
    "fetch_qlib_cn_release",
]

DEFAULT_INVESTMENT_DATA_REPO = "chenditc/investment_data"
_USER_AGENT = "null-alpha-data-fetch/0.1"


def _http_get_json(url: str, *, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download_file(url: str, dest: Path, *, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_qlib_cn_release(
    cache_dir: Path,
    *,
    repo: str = DEFAULT_INVESTMENT_DATA_REPO,
    tag: str = "latest",
    timeout: int = 120,
) -> tuple[Path, Path, dict[str, Any]]:
    """Download and SHA-256-verify qlib_bin.tar.gz and qlib_bin.manifest.json from GitHub Releases."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if tag == "latest":
        release_url = f"https://api.github.com/repos/{repo}/releases/latest"
    else:
        release_url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"

    release_meta = _http_get_json(release_url, timeout=30)
    assets = {a["name"]: a["browser_download_url"] for a in release_meta.get("assets", [])}
    if "qlib_bin.tar.gz" not in assets or "qlib_bin.manifest.json" not in assets:
        raise ValueError(
            f"Release {release_meta.get('tag_name')} of {repo} does not contain "
            "'qlib_bin.tar.gz' and 'qlib_bin.manifest.json'"
        )

    manifest_path = cache_dir / "qlib_bin.manifest.json"
    archive_path = cache_dir / "qlib_bin.tar.gz"

    _http_download_file(assets["qlib_bin.manifest.json"], manifest_path, timeout=30)

    # Reuse cached archive if SHA-256 already matches manifest
    if archive_path.is_file():
        try:
            info = verify_qlib_archive(archive_path, manifest_path)
            return archive_path, manifest_path, info
        except ValueError:
            pass

    _http_download_file(assets["qlib_bin.tar.gz"], archive_path, timeout=timeout)
    info = verify_qlib_archive(archive_path, manifest_path)
    return archive_path, manifest_path, info


def fetch_dolthub_stock_list(
    out_parquet: Path,
    *,
    owner: str = "chenditc",
    repo: str = "investment_data",
    branch: str = "master",
    page_size: int = 1000,
    timeout: int = 30,
) -> Path:
    """Fetch complete historical A-share stock list (list_date & delist_date) from DoltHub SQL API."""
    out_parquet = Path(out_parquet)
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        sql = (
            "SELECT ts_code, symbol, exchange, list_date, delist_date "
            f"FROM ts_a_stock_list ORDER BY ts_code LIMIT {int(page_size)} OFFSET {int(offset)}"
        )
        url = (
            f"https://www.dolthub.com/api/v1alpha1/{owner}/{repo}/{branch}?q="
            + urllib.parse.quote(sql)
        )
        payload = _http_get_json(url, timeout=timeout)
        batch = payload.get("rows", [])
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size

    if not rows:
        raise RuntimeError("DoltHub ts_a_stock_list query returned 0 rows")

    df = pl.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_parquet)
    return out_parquet
