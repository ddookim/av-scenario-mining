import json
import shutil
from pathlib import Path

import pandas as pd

from av_mining.ingest import REPORT_FILE, TRACKS_FILE, main, run

FIXTURES = Path(__file__).parent / "fixtures" / "val"


def test_run_writes_clean_tracks_and_report(tmp_path):
    summary = run(FIXTURES, tmp_path)

    tracks = pd.read_parquet(tmp_path / TRACKS_FILE)
    report = json.loads((tmp_path / REPORT_FILE).read_text())
    assert summary["ok"] is True
    assert report["total"] == 2
    assert report["passed"] == 2
    assert len(tracks) == summary["rows_written"]
    assert tracks["scenario_id"].nunique() == 2
    assert set(tracks["object_type"]) <= {"vehicle", "bus", "pedestrian", "cyclist", "motorcyclist"}
    assert not (tmp_path / (TRACKS_FILE + ".part")).exists()


def test_unreadable_file_fails_the_run(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURES, raw)
    bad = raw / "broken"
    bad.mkdir()
    (bad / "scenario_broken.parquet").write_bytes(b"not parquet")

    code = main(["--raw", str(raw), "--out", str(tmp_path / "out")])

    report = json.loads((tmp_path / "out" / REPORT_FILE).read_text())
    assert code == 1
    assert report["unreadable"] == ["scenario_broken.parquet"]
    assert report["passed"] == 2


def test_empty_input_fails(tmp_path):
    code = main(["--raw", str(tmp_path), "--out", str(tmp_path / "out")])
    assert code == 1
    assert not (tmp_path / "out" / TRACKS_FILE).exists()
