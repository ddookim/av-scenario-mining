"""Ego-centred risk metrics: closest point of approach and time to collision.

Model: constant velocity over the horizon, heading held fixed, objects as oriented boxes.
Argoverse 2 motion forecasting has no object sizes, so typical dimensions per type are assumed
(BOX_DIMS). Circles were rejected: an enclosing circle of a car (r = 2.5 m) makes traffic in the
next lane (3.5 m apart) overlap at TTC 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from av_mining.loader import Scenario

# (length, width) in metres; assumed typical sizes, not from the dataset
BOX_DIMS = {
    "vehicle": (4.6, 1.9),
    "bus": (12.0, 2.6),
    "pedestrian": (0.6, 0.6),
    "cyclist": (1.8, 0.6),
    "motorcyclist": (2.2, 0.8),
}
EGO_DIMS = BOX_DIMS["vehicle"]
# Ego pose is taken as the rear-axle centre (Argoverse 1 API convention; not confirmed for AV2).
# The box centre sits this far ahead of it along the heading (about half a 2.8 m wheelbase).
EGO_REAR_AXLE_TO_CENTER_M = 1.4
HORIZON_S = 5.0
SAMPLE_S = 0.1            # TTC resolution: first overlapping sample, rounded up to 0.1 s
# 2 s TTC threshold x 42 m/s max relative speed in the 50-scenario sample, plus margin.
# TTC values above 2 s are complete only for slower closing pairs.
CANDIDATE_RADIUS_M = 90.0
_EPS = 1e-9

_COLS = ["timestep", "position_x", "position_y", "heading", "velocity_x", "velocity_y"]


def cpa(rel_pos: np.ndarray, rel_vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre-point closest approach. Returns (distance, time); time < 0 means already passed."""
    vv = np.einsum("ij,ij->i", rel_vel, rel_vel)
    rv = np.einsum("ij,ij->i", rel_pos, rel_vel)
    t = np.where(vv > _EPS, -rv / np.maximum(vv, _EPS), 0.0)
    at = rel_pos + rel_vel * np.maximum(t, 0.0)[:, None]
    return np.hypot(at[:, 0], at[:, 1]), t


def _axes(heading: np.ndarray) -> np.ndarray:
    """Unit axes (P, 2 axes, 2 components): length direction, width direction."""
    c, s = np.cos(heading), np.sin(heading)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)


def ttc_obb(rel_pos, rel_vel, heading_a, dims_a, heading_b, dims_b) -> np.ndarray:
    """Time until box B (at rel_pos, moving rel_vel relative to A) first overlaps box A.

    Separating axis test on the 4 box axes, sampled every SAMPLE_S up to HORIZON_S.
    NaN when there is no overlap within the horizon.
    """
    times = np.arange(0.0, HORIZON_S + _EPS, SAMPLE_S)            # (H,)
    ax_a, ax_b = _axes(heading_a), _axes(heading_b)               # (P, 2, 2)
    axes = np.concatenate([ax_a, ax_b], 1)                        # (P, 4, 2)
    half_a, half_b = dims_a / 2, dims_b / 2                       # (P, 2)

    # projected half-extent of each box on each test axis: (P, 4)
    reach_a = np.abs(np.einsum("pkd,pad->pka", ax_a, axes)) * half_a[:, :, None]
    reach_b = np.abs(np.einsum("pkd,pad->pka", ax_b, axes)) * half_b[:, :, None]
    limit = reach_a.sum(1) + reach_b.sum(1)                       # (P, 4)

    # centre separation on each axis over time: (P, 4, H)
    p0 = np.einsum("pd,pad->pa", rel_pos, axes)
    dp = np.einsum("pd,pad->pa", rel_vel, axes)
    sep = np.abs(p0[:, :, None] + dp[:, :, None] * times[None, None, :])
    overlap = (sep <= limit[:, :, None]).all(1)                   # (P, H)

    first = overlap.argmax(1)
    return np.where(overlap.any(1), times[first], np.nan)


def pair_frame(ego: pd.DataFrame, actors: pd.DataFrame) -> pd.DataFrame:
    """Join each actor row to the ego row of the same timestep, within CANDIDATE_RADIUS_M.

    Rows with an invalid velocity on either side are skipped.
    """
    e = ego.loc[ego["velocity_valid"], _COLS].add_prefix("ego_").rename(
        columns={"ego_timestep": "timestep"})
    a = actors.loc[actors["velocity_valid"], ["track_id", "object_type", *_COLS]]
    pairs = a.merge(e, on="timestep", how="inner")
    ego_cx = pairs["ego_position_x"] + EGO_REAR_AXLE_TO_CENTER_M * np.cos(pairs["ego_heading"])
    ego_cy = pairs["ego_position_y"] + EGO_REAR_AXLE_TO_CENTER_M * np.sin(pairs["ego_heading"])
    rel_x = pairs["position_x"] - ego_cx
    rel_y = pairs["position_y"] - ego_cy
    pairs = pairs.assign(
        rel_x=rel_x, rel_y=rel_y,
        rel_vx=pairs["velocity_x"] - pairs["ego_velocity_x"],
        rel_vy=pairs["velocity_y"] - pairs["ego_velocity_y"],
        distance=np.hypot(rel_x, rel_y),
    )
    return pairs[pairs["distance"] <= CANDIDATE_RADIUS_M].reset_index(drop=True)


def scenario_metrics(sc: Scenario) -> pd.DataFrame:
    """One row per (timestep, actor) near the ego: distance, DCPA, TCPA, TTC."""
    pairs = pair_frame(sc.ego, sc.actors)
    if pairs.empty:
        return pairs.assign(dcpa=[], tcpa=[], ttc=[], scenario_id=[])

    rel_pos = pairs[["rel_x", "rel_y"]].to_numpy()
    rel_vel = pairs[["rel_vx", "rel_vy"]].to_numpy()
    dcpa, tcpa = cpa(rel_pos, rel_vel)
    n = len(pairs)
    dims_b = np.array([BOX_DIMS[t] for t in pairs["object_type"]], dtype=float)
    ttc = ttc_obb(
        rel_pos, rel_vel,
        pairs["ego_heading"].to_numpy(), np.tile(np.array(EGO_DIMS, float), (n, 1)),
        pairs["heading"].to_numpy(), dims_b,
    )
    return pairs.assign(scenario_id=sc.scenario_id, dcpa=dcpa, tcpa=tcpa, ttc=ttc)[
        ["scenario_id", "timestep", "track_id", "object_type", "distance", "dcpa", "tcpa", "ttc"]]
