"""Download a small sample of Argoverse 2 Motion Forecasting scenarios.

Data: Argoverse 2, CC BY-NC-SA 4.0 (https://www.argoverse.org/av2).
Source: public bucket s3://argoverse (anonymous HTTPS access).

Usage:
    uv run python scripts/fetch_sample.py --split val --count 50 --out data/raw
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET_URL = "https://argoverse.s3.amazonaws.com"
PREFIX = "datasets/av2/motion-forecasting"
SPLITS = ("train", "val", "test")
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SCENARIO_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
FILE_NAME = re.compile(r"^(scenario_|log_map_archive_)[0-9a-f-]{36}\.(parquet|json)$")
TIMEOUT_S = 30
MAX_WORKERS = 8
MAX_COUNT = 500  # sample only: the full split is tens of GB

_log = logging.getLogger("fetch_sample")


def list_keys(split: str, count: int) -> list[str]:
    """Return object keys of the first `count` scenarios (2 files each)."""
    keys: list[str] = []
    token = None
    while len(keys) < count * 2:
        params = {"list-type": "2", "prefix": f"{PREFIX}/{split}/", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{BUCKET_URL}/?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
            root = ET.fromstring(resp.read())
        keys.extend(el.text for el in root.findall("s3:Contents/s3:Key", S3_NS) if el.text)
        token_el = root.find("s3:NextContinuationToken", S3_NS)
        if token_el is None:
            break
        token = token_el.text
    return keys[: count * 2]


def local_path(key: str, out_dir: Path) -> Path:
    """Map a bucket key to a local path; reject anything unexpected."""
    parts = key.split("/")
    scenario_id, name = parts[-2], parts[-1]
    if not SCENARIO_ID.match(scenario_id) or not FILE_NAME.match(name):
        raise ValueError(f"unexpected key: {key!r}")
    return out_dir / scenario_id / name


def download(key: str, out_dir: Path) -> Path:
    dest = local_path(key, out_dir)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
        tmp.write_bytes(resp.read())
    tmp.rename(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)
    if not 1 <= args.count <= MAX_COUNT:
        parser.error(f"--count must be between 1 and {MAX_COUNT}")

    keys = list_keys(args.split, args.count)
    failed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(download, k, args.out / args.split): k for k in keys}
        for fut, key in futures.items():
            try:
                fut.result()
            except Exception:
                _log.exception("download failed: %s", key)
                failed += 1
    print(f"downloaded {len(keys) - failed}/{len(keys)} files to {args.out / args.split}")
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
