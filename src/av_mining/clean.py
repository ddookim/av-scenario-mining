"""Row- and track-level cleaning for Argoverse 2 scenarios.

Rules come from a 50-scenario profile of the val split (see docs/cleaning.md):
- `observed=False` marks the 6 s future window (timesteps 50-109), not missing data: kept.
- Velocity and position disagree near track edges (median |v - dp/dt| 2.7-3.3 m/s at the first
  and last frame, down to 0.5 m/s by frame 5), so 5 frames are trimmed at each end.
- A 5-frame rolling median removes isolated velocity spikes.
- Remaining spikes (e.g. runs of zero velocity while the position moves) are not guessed:
  they are marked `velocity_valid=False` so risk metrics can skip them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

from av_mining.loader import Scenario

DT_S = 0.1                 # Argoverse 2 sampling: 10 Hz
DYNAMIC_TYPES = frozenset({"vehicle", "bus", "pedestrian", "cyclist", "motorcyclist"})
EDGE_TRIM = 5              # frames dropped at each end of a track
MIN_TRACK_STEPS = 10       # 1 s after trimming
MEDIAN_WINDOW = 5
MAX_SPEED_MPS = 40.0       # 144 km/h, above the urban maximum seen (28 m/s)
MAX_ACCEL_MPS2 = 15.0      # above any road vehicle's physical limit (about 10 m/s^2)

_KEY = ["track_id", "timestep"]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(_KEY, kind="stable")


def _step_s(df: pd.DataFrame) -> pd.Series:
    return df.groupby("track_id")["timestep"].diff() * DT_S


def _position_outliers(df: pd.DataFrame) -> pd.Series:
    """Rows whose position is impossible relative to both neighbours (or the last row)."""
    g = df.groupby("track_id")
    speed_in = np.hypot(g["position_x"].diff(), g["position_y"].diff()) / _step_s(df)
    speed_out = speed_in.groupby(df["track_id"]).shift(-1)
    return (speed_in > MAX_SPEED_MPS) & ((speed_out > MAX_SPEED_MPS) | speed_out.isna())


def trim_edges(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the first and last EDGE_TRIM frames of every track."""
    g = df.groupby("track_id")
    from_start = g.cumcount()
    from_end = g.cumcount(ascending=False)
    return df[(from_start >= EDGE_TRIM) & (from_end >= EDGE_TRIM)]


def smooth_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling median of each velocity component, then flag implausible accelerations."""
    g = df.groupby("track_id")
    smoothed = {
        col: g[col].transform(
            lambda s: s.rolling(MEDIAN_WINDOW, center=True, min_periods=1).median())
        for col in ("velocity_x", "velocity_y")
    }
    df = df.assign(**smoothed)
    speed = np.hypot(df["velocity_x"], df["velocity_y"])
    accel_in = speed.groupby(df["track_id"]).diff().abs() / _step_s(df)
    accel_out = accel_in.groupby(df["track_id"]).shift(-1)
    invalid = (accel_in > MAX_ACCEL_MPS2) | (accel_out > MAX_ACCEL_MPS2)
    return df.assign(velocity_valid=~invalid)


def _prepare(df: pd.DataFrame, reasons: Counter) -> pd.DataFrame:
    """Rules shared by ego and actors: edge trim, minimum length, velocity smoothing."""
    before = len(df)
    df = trim_edges(_sorted(df))
    reasons["edge_trim"] += before - len(df)

    long_enough = df.groupby("track_id")["timestep"].transform("size") >= MIN_TRACK_STEPS
    reasons["short_track"] += int((~long_enough).sum())
    df = smooth_velocity(df[long_enough])
    reasons["velocity_invalid"] += int((~df["velocity_valid"]).sum())
    return df


def clean_tracks(df: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Apply every rule to non-ego tracks. Returns a new frame and row counts per reason."""
    reasons: Counter = Counter()

    dynamic = df["object_type"].isin(DYNAMIC_TYPES)
    reasons["non_dynamic_type"] = int((~dynamic).sum())
    df = _sorted(df[dynamic])

    jump = _position_outliers(df)
    reasons["position_jump"] = int(jump.sum())
    df = _prepare(df[~jump], reasons)
    return df.reset_index(drop=True), +reasons  # unary + drops zero counts


def clean_scenario(sc: Scenario) -> tuple[Scenario, dict]:
    """Clean one scenario. The ego gets the shared rules but is never type-filtered."""
    ego_reasons: Counter = Counter()
    ego = _prepare(sc.ego, ego_reasons).reset_index(drop=True)
    actors, reasons = clean_tracks(sc.actors)
    report = {
        "scenario_id": sc.scenario_id,
        "city": sc.city,
        "num_timesteps": sc.num_timesteps,
        "ego_rows": len(ego),
        "ego_expected_rows": max(sc.num_timesteps - 2 * EDGE_TRIM, 0),
        "ego_velocity_invalid": ego_reasons["velocity_invalid"],
        "actor_rows_in": len(sc.actors),
        "actor_rows_out": len(actors),
        "reasons": dict(reasons),
    }
    return replace(sc, ego=ego, actors=actors), report
