import numpy as np
import pandas as pd

from av_mining.clean import (
    DT_S, EDGE_TRIM, MIN_TRACK_STEPS, clean_scenario, clean_tracks, smooth_velocity, trim_edges,
)
from av_mining.loader import Scenario


def _track(track_id="t1", n=30, speed=10.0, object_type="vehicle", start=0):
    """Straight-line track along x at constant speed, consistent velocity field."""
    steps = np.arange(start, start + n)
    return pd.DataFrame({
        "scenario_id": "s1", "city": "austin", "track_id": track_id,
        "object_type": object_type, "timestep": steps, "observed": steps < 50,
        "position_x": steps * DT_S * speed, "position_y": 0.0, "heading": 0.0,
        "velocity_x": speed, "velocity_y": 0.0,
    })


def test_clean_track_only_loses_edges():
    df = _track(n=30)
    out, reasons = clean_tracks(df)

    assert out["timestep"].tolist() == list(range(EDGE_TRIM, 30 - EDGE_TRIM))
    assert out["velocity_x"].tolist() == [10.0] * (30 - 2 * EDGE_TRIM)
    assert out["velocity_valid"].all()
    assert reasons == {"edge_trim": 2 * EDGE_TRIM}


def test_input_frame_is_not_mutated():
    df = _track()
    before = df.copy()
    clean_tracks(df)
    pd.testing.assert_frame_equal(df, before)


def test_unobserved_future_rows_are_kept():
    out, _ = clean_tracks(_track(n=70))
    assert (~out["observed"]).sum() == 70 - 50 - EDGE_TRIM


def test_non_dynamic_types_are_removed():
    df = pd.concat([_track("car"), _track("cone", object_type="construction", speed=0.0)])
    out, reasons = clean_tracks(df)
    assert set(out["track_id"]) == {"car"}
    assert reasons["non_dynamic_type"] == 30


def test_tracks_too_short_after_trim_are_removed():
    df = pd.concat([_track("long"), _track("short", n=MIN_TRACK_STEPS + 2 * EDGE_TRIM - 1)])
    out, reasons = clean_tracks(df)
    assert set(out["track_id"]) == {"long"}
    assert reasons["short_track"] == MIN_TRACK_STEPS - 1


def test_trim_edges_drops_both_ends_per_track():
    df = pd.concat([_track("a", n=20), _track("b", n=12)])
    out = trim_edges(df)
    assert out.groupby("track_id").size().to_dict() == {"a": 10, "b": 2}


def test_isolated_velocity_spike_is_smoothed():
    df = _track(n=20)
    df.loc[8, "velocity_x"] = 60.0
    out = smooth_velocity(df)
    assert out["velocity_x"].tolist() == [10.0] * 20
    assert out["velocity_valid"].all()


def test_zero_velocity_run_while_moving_is_marked_invalid():
    df = _track(n=30)
    df.loc[10:13, "velocity_x"] = 0.0  # 4-frame dropout: too long for the median
    out = smooth_velocity(df)
    assert not out["velocity_valid"].all()
    assert out.loc[~out["velocity_valid"], "timestep"].between(9, 14).all()


def test_impossible_position_rows_are_removed():
    df = _track(n=30)
    df.loc[12, "position_x"] += 100.0  # 1 km/s jump
    out, reasons = clean_tracks(df)
    assert reasons["position_jump"] == 1
    assert 12 not in out["timestep"].tolist()


def _scenario(ego, actors):
    return Scenario("s1", "austin", ego, actors, num_timesteps=int(ego["timestep"].max()) + 1)


def test_clean_scenario_reports_counts():
    ego = _track("AV", n=110)
    actors = pd.concat([_track("car", n=110), _track("cone", object_type="static", speed=0.0)])

    cleaned, report = clean_scenario(_scenario(ego, actors))

    assert len(cleaned.ego) == 110 - 2 * EDGE_TRIM
    assert report["ego_expected_rows"] == 110 - 2 * EDGE_TRIM
    assert set(cleaned.actors["track_id"]) == {"car"}
    assert report["reasons"]["non_dynamic_type"] == 30
    assert report["actor_rows_in"] == 140
    assert report["actor_rows_out"] == 110 - 2 * EDGE_TRIM
