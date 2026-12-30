import math

import numpy as np
import pandas as pd
import pytest

from av_mining.metrics import (
    BOX_DIMS, CANDIDATE_RADIUS_M, EGO_REAR_AXLE_TO_CENTER_M, HORIZON_S, cpa, pair_frame, ttc_obb,
)

CAR = BOX_DIMS["vehicle"]          # (length, width)
PED = BOX_DIMS["pedestrian"]


def _ttc(rel_pos, rel_vel, heading_a=0.0, heading_b=0.0, dims_a=CAR, dims_b=CAR):
    out = ttc_obb(
        np.array([rel_pos], dtype=float), np.array([rel_vel], dtype=float),
        np.array([heading_a]), np.array([dims_a], dtype=float),
        np.array([heading_b]), np.array([dims_b], dtype=float),
    )
    return float(out[0])


# --- closest point of approach (centre points) ---

@pytest.mark.parametrize("r, v, dcpa, tcpa", [
    ((40, 0), (-20, 0), 0.0, 2.0),        # head-on
    ((40, 3), (-20, 0), 3.0, 2.0),        # head-on with lateral offset
    ((20, -20), (-10, 10), 0.0, 2.0),     # right-angle crossing
    ((10, 0), (0, 0), 10.0, 0.0),         # no relative motion
])
def test_cpa_analytic_cases(r, v, dcpa, tcpa):
    d, t = cpa(np.array([r], float), np.array([v], float))
    assert d[0] == pytest.approx(dcpa)
    assert t[0] == pytest.approx(tcpa)


def test_cpa_diverging_reports_negative_time_and_current_distance():
    d, t = cpa(np.array([[10.0, 0.0]]), np.array([[5.0, 0.0]]))
    assert t[0] == pytest.approx(-2.0)
    assert d[0] == pytest.approx(10.0)


# --- time to collision with oriented boxes ---

def test_head_on_ttc():
    # centres 40 m apart, closing 20 m/s, contact when centres are one car length apart
    expected = (40 - CAR[0]) / 20
    assert _ttc((40, 0), (-20, 0), heading_b=math.pi) == pytest.approx(expected, abs=0.1)


def test_rear_end_ttc():
    expected = (20 - CAR[0]) / 5
    assert _ttc((20, 0), (-5, 0)) == pytest.approx(expected, abs=0.1)


def test_adjacent_lane_traffic_never_collides():
    assert math.isnan(_ttc((0, 3.5), (0, 0)))         # side by side
    assert math.isnan(_ttc((30, 3.5), (-15, 0)))      # being overtaken in the next lane


def test_overlap_now_is_zero():
    assert _ttc((2, 0), (0, 0)) == 0.0


def test_collision_beyond_horizon_is_nan():
    assert math.isnan(_ttc((200, 0), (-20, 0)))


def test_box_rotation_is_respected():
    # actor turned 90 degrees: its half-length now lies along y
    reach = CAR[1] / 2 + CAR[0] / 2
    assert _ttc((0, reach + 0.5), (0, 0), heading_b=math.pi / 2) != 0.0
    assert _ttc((0, reach - 0.5), (0, 0), heading_b=math.pi / 2) == 0.0


def test_pedestrian_crossing_ahead():
    # ego at 10 m/s along x; pedestrian 20 m ahead walking into the lane at 1.5 m/s
    ttc = _ttc((20, -3), (-10, 1.5), dims_b=PED)
    assert 0 < ttc < HORIZON_S


# --- pairing ego with actors ---

def _rows(track_id, timesteps, x, y=0.0, vx=0.0, valid=True, object_type="vehicle"):
    return pd.DataFrame({
        "scenario_id": "s1", "track_id": track_id, "object_type": object_type,
        "timestep": timesteps, "position_x": x, "position_y": y, "heading": 0.0,
        "velocity_x": vx, "velocity_y": 0.0, "velocity_valid": valid,
    })


def test_pair_frame_matches_timesteps_and_applies_radius():
    ego = _rows("AV", [5, 6], 0.0)
    near = _rows("near", [5, 6, 7], 10.0)
    far = _rows("far", [5], CANDIDATE_RADIUS_M + EGO_REAR_AXLE_TO_CENTER_M + 1)

    pairs = pair_frame(ego, pd.concat([near, far]))

    assert sorted(pairs["timestep"]) == [5, 6]
    assert set(pairs["track_id"]) == {"near"}
    # ego heading 0: box centre sits EGO_REAR_AXLE_TO_CENTER_M ahead of the pose
    assert pairs["rel_x"].tolist() == pytest.approx([10.0 - EGO_REAR_AXLE_TO_CENTER_M] * 2)


def test_pair_frame_skips_invalid_velocity():
    ego = _rows("AV", [5, 6], 0.0, valid=[True, False])
    actor = _rows("a", [5, 6], 10.0)
    pairs = pair_frame(ego, actor)
    assert pairs["timestep"].tolist() == [5]
