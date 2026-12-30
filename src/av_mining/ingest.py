"""Load -> clean -> gate -> write. One scenario in memory at a time.

Usage:
    uv run python -m av_mining.ingest --raw data/raw/val --out data/clean/val
Exit code 1 when the run-level gate fails, so later stages do not run on bad data.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from av_mining.clean import clean_scenario
from av_mining.gate import check_scenario, summarize
from av_mining.loader import iter_scenarios

TRACKS_FILE = "tracks.parquet"
REPORT_FILE = "report.json"

_log = logging.getLogger(__name__)


def run(raw_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / (TRACKS_FILE + ".part")
    skipped: list[str] = []
    reports: list[dict] = []
    rows_written = 0
    writer: pq.ParquetWriter | None = None
    started = time.monotonic()

    try:
        for sc in iter_scenarios(raw_dir, skipped):
            cleaned, report = clean_scenario(sc)
            report["gate_failures"] = check_scenario(report)
            reports.append(report)
            if report["gate_failures"]:
                continue
            table = pa.Table.from_pandas(
                pd.concat([cleaned.ego, cleaned.actors], ignore_index=True), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema)
            writer.write_table(table.cast(writer.schema))
            rows_written += table.num_rows
    finally:
        if writer is not None:
            writer.close()

    if writer is not None:
        tmp_path.replace(out_dir / TRACKS_FILE)  # publish only a complete file

    summary = summarize(reports)
    summary.update(
        unreadable=skipped,
        rows_written=rows_written,
        seconds=round(time.monotonic() - started, 2),
        rejected={r["scenario_id"]: r["gate_failures"] for r in reports if r["gate_failures"]},
        cleaning_reasons=_total_reasons(reports),
    )
    if skipped:
        summary["ok"] = False  # an unreadable file is a data problem, not a pass
    (out_dir / REPORT_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _total_reasons(reports: list[dict]) -> dict:
    total: dict = {}
    for report in reports:
        for reason, count in report["reasons"].items():
            total[reason] = total.get(reason, 0) + count
    total["ego_velocity_invalid"] = sum(r["ego_velocity_invalid"] for r in reports)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/val"))
    parser.add_argument("--out", type=Path, default=Path("data/clean/val"))
    args = parser.parse_args(argv)

    summary = run(args.raw, args.out)
    status = "PASS" if summary["ok"] else "FAIL"
    print(
        f"[ingest] {status}: {summary['passed']}/{summary['total']} scenarios, "
        f"{summary['rows_written']} rows, {summary['seconds']}s, "
        f"cleaning {summary['cleaning_reasons']}, failures {summary['failures']}, "
        f"unreadable {len(summary['unreadable'])}"
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
