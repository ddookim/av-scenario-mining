"""Compute ego risk metrics for every cleaned scenario.

Usage:
    uv run python -m av_mining.compute_metrics --tracks data/clean/val/tracks.parquet --out data/metrics/val
Reads one Parquet row group at a time (ingest writes one group per scenario).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from av_mining.loader import EGO_TRACK_ID, Scenario
from av_mining.metrics import scenario_metrics

METRICS_FILE = "metrics.parquet"
SUMMARY_FILE = "summary.json"
TTC_BUCKETS_S = (0.0, 1.0, 2.0, 3.0, 5.0)


def iter_clean_scenarios(tracks_path: Path) -> Iterator[Scenario]:
    pf = pq.ParquetFile(tracks_path)
    for i in range(pf.num_row_groups):
        group = pf.read_row_group(i).to_pandas()
        for scenario_id, df in group.groupby("scenario_id", sort=False):
            is_ego = df["track_id"] == EGO_TRACK_ID
            yield Scenario(
                scenario_id=str(scenario_id), city=str(df["city"].iloc[0]),
                ego=df[is_ego].reset_index(drop=True), actors=df[~is_ego].reset_index(drop=True),
                num_timesteps=int(df["timestep"].max()) + 1,
            )


def run(tracks_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (METRICS_FILE + ".part")
    started = time.monotonic()
    scenarios = pairs = 0
    ttc_values: list[np.ndarray] = []
    writer: pq.ParquetWriter | None = None
    try:
        for sc in iter_clean_scenarios(tracks_path):
            scenarios += 1
            m = scenario_metrics(sc)
            if m.empty:
                continue
            table = pa.Table.from_pandas(m, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema)
            writer.write_table(table.cast(writer.schema))
            pairs += len(m)
            ttc_values.append(m["ttc"].dropna().to_numpy())
    finally:
        if writer is not None:
            writer.close()
    if writer is not None:
        tmp.replace(out_dir / METRICS_FILE)

    ttc = np.concatenate(ttc_values) if ttc_values else np.array([])
    summary = {
        "scenarios": scenarios,
        "pairs": pairs,
        "pairs_with_ttc": int(ttc.size),
        "ttc_histogram": {
            f"{lo}-{hi}s": int(((ttc >= lo) & (ttc < hi)).sum())
            for lo, hi in zip(TTC_BUCKETS_S, TTC_BUCKETS_S[1:])
        } | {"5s": int((ttc == 5.0).sum())},
        "seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/clean/val/tracks.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/metrics/val"))
    args = parser.parse_args(argv)
    if not args.tracks.exists():
        print(f"[metrics] FAIL: {args.tracks} not found; run av_mining.ingest first")
        return 1
    print(f"[metrics] {json.dumps(run(args.tracks, args.out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
