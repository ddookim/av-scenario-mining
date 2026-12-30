"""Stream Argoverse 2 motion-forecasting scenarios one file at a time."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

EGO_TRACK_ID = "AV"
REQUIRED_COLUMNS = frozenset({
    "scenario_id", "city", "track_id", "object_type", "timestep", "observed",
    "position_x", "position_y", "heading", "velocity_x", "velocity_y",
})

_log = logging.getLogger(__name__)


class ScenarioError(ValueError):
    """A scenario file that cannot be used."""


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    city: str
    ego: pd.DataFrame      # ego vehicle rows, sorted by timestep
    actors: pd.DataFrame   # every other track
    num_timesteps: int


def load_scenario(path: Path) -> Scenario:
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ScenarioError(f"{path.name}: missing columns {sorted(missing)}")
    if df.empty:
        raise ScenarioError(f"{path.name}: no rows")
    if df["scenario_id"].nunique() != 1:
        raise ScenarioError(f"{path.name}: more than one scenario_id")

    is_ego = df["track_id"] == EGO_TRACK_ID
    ego = df[is_ego].sort_values("timestep").reset_index(drop=True)
    if ego.empty:
        raise ScenarioError(f"{path.name}: no ego track {EGO_TRACK_ID!r}")

    return Scenario(
        scenario_id=str(df["scenario_id"].iloc[0]),
        city=str(df["city"].iloc[0]),
        ego=ego,
        actors=df[~is_ego].reset_index(drop=True),
        num_timesteps=int(df["timestep"].max()) + 1,
    )


def iter_scenarios(root: Path, skipped: list[str] | None = None) -> Iterator[Scenario]:
    """Yield scenarios under `root`; bad files are logged and named in `skipped`."""
    for path in sorted(root.glob("*/scenario_*.parquet")):
        try:
            yield load_scenario(path)
        except (ScenarioError, OSError, ValueError):
            _log.exception("skipping scenario file: %s", path)
            if skipped is not None:
                skipped.append(path.name)
