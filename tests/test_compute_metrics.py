import json
from pathlib import Path

import pandas as pd

from av_mining import compute_metrics, ingest

FIXTURES = Path(__file__).parent / "fixtures" / "val"


def test_metrics_run_on_ingested_fixtures(tmp_path):
    ingest.run(FIXTURES, tmp_path / "clean")

    summary = compute_metrics.run(tmp_path / "clean" / ingest.TRACKS_FILE, tmp_path / "metrics")

    metrics = pd.read_parquet(tmp_path / "metrics" / compute_metrics.METRICS_FILE)
    saved = json.loads((tmp_path / "metrics" / compute_metrics.SUMMARY_FILE).read_text())
    assert summary["scenarios"] == 2
    assert len(metrics) == summary["pairs"] > 0
    assert saved["pairs_with_ttc"] == int(metrics["ttc"].notna().sum())
    assert (metrics["ttc"].dropna().between(0, 5)).all()


def test_missing_tracks_file_fails(tmp_path):
    assert compute_metrics.main(["--tracks", str(tmp_path / "none.parquet")]) == 1
