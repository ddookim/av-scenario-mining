from pathlib import Path

import pandas as pd
import pytest

from av_mining.loader import EGO_TRACK_ID, ScenarioError, iter_scenarios, load_scenario

FIXTURES = Path(__file__).parent / "fixtures" / "val"
FIRST = "00010486-9a07-48ae-b493-cf4545855937"


def _fixture_path(scenario_id: str = FIRST) -> Path:
    return FIXTURES / scenario_id / f"scenario_{scenario_id}.parquet"


def test_load_scenario_splits_ego_from_actors():
    sc = load_scenario(_fixture_path())

    assert sc.scenario_id == FIRST
    assert sc.city == "austin"
    assert sc.num_timesteps == 110
    assert (sc.ego["track_id"] == EGO_TRACK_ID).all()
    assert len(sc.ego) == 110
    assert sc.ego["timestep"].is_monotonic_increasing
    assert not (sc.actors["track_id"] == EGO_TRACK_ID).any()


def test_iter_scenarios_yields_every_fixture():
    ids = [sc.scenario_id for sc in iter_scenarios(FIXTURES)]
    assert ids == sorted(p.name for p in FIXTURES.iterdir())


def test_missing_column_raises(tmp_path):
    df = pd.read_parquet(_fixture_path()).drop(columns=["velocity_x"])
    path = tmp_path / "scenario_bad.parquet"
    df.to_parquet(path)

    with pytest.raises(ScenarioError, match="velocity_x"):
        load_scenario(path)


def test_missing_ego_raises(tmp_path):
    df = pd.read_parquet(_fixture_path())
    path = tmp_path / "scenario_noego.parquet"
    df[df["track_id"] != EGO_TRACK_ID].to_parquet(path)

    with pytest.raises(ScenarioError, match="ego"):
        load_scenario(path)


def test_iter_scenarios_skips_corrupt_file(tmp_path):
    good = tmp_path / FIRST
    good.mkdir()
    good.joinpath(f"scenario_{FIRST}.parquet").write_bytes(_fixture_path().read_bytes())
    bad = tmp_path / "broken"
    bad.mkdir()
    bad.joinpath("scenario_broken.parquet").write_bytes(b"not parquet")
    skipped: list[str] = []

    ids = [sc.scenario_id for sc in iter_scenarios(tmp_path, skipped)]

    assert ids == [FIRST]
    assert skipped == ["scenario_broken.parquet"]
