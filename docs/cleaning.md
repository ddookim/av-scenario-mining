# Cleaning decisions

Profiled on 50 scenarios from the Argoverse 2 Motion Forecasting val split (140,813 rows, 2,860 tracks, 6 cities).
Every rule below is backed by a measurement on that sample.

## What the data looked like

| Check | Result | Decision |
|---|---|---|
| `observed=False` rows | 55.6% of rows, always timesteps 50-109 | This is the 6 s future window, not missing data. Kept. |
| Gaps inside a track | 0 | No gap handling needed yet. |
| Speed from positions | max 28 m/s | Positions are plausible. |
| Acceleration from the velocity field | p99.9 43 m/s^2, max 187 m/s^2 | Velocity field has spikes. Investigated below. |
| Object types | 9% static, background, construction, riderless bicycle, unknown | Only vehicle, bus, pedestrian, cyclist and motorcyclist are kept. |

## Where the velocity spikes come from

71% of spikes sit in the first 1-4 frames of a track, and many in the last frame.
Velocity is zero while the object is already moving, or drops to zero at the end.

Median |velocity - position derivative| by distance from the track edge (moving objects, tracks of 30+ frames):

| Frames from edge | 1 | 2 | 3 | 4 | 5 | middle |
|---|---|---|---|---|---|---|
| From start (m/s) | 2.65 | 2.11 | 1.52 | 0.92 | 0.50 | 0.22 |
| From end (m/s) | 3.30 | 2.44 | 1.57 | 0.82 | 0.35 | 0.22 |

Both signals settle about 5 frames (0.5 s) in from either edge.

## Options compared

Acceleration from velocity after each option (dynamic object types only):

| Option | p99 | p99.9 | max | Note |
|---|---|---|---|---|
| Raw | 9.2 | 43.4 | 187.5 | |
| Replace spike rows with position derivative | 9.2 | 50.0 | 148.6 | Worse: switching sources creates new jumps |
| Replace when velocity and position derivative disagree by > 3 m/s | 10.7 | 37.2 | 53.1 | Worse: position derivative is itself noisy (p99 11.4) |
| Trim 5 frames at each end | 5.4 | 14.6 | 137.5 | Large gain, keeps 78.6% of rows |
| Trim 5 + 5-frame rolling median | 4.9 | 13.6 | 137.5 | Remaining max comes from multi-frame zero-velocity runs |

## Final rules

1. Keep dynamic object types only.
2. Remove a position that is impossible (> 40 m/s) relative to both neighbours.
3. Trim 5 frames at each end of every track, ego included.
4. Drop tracks shorter than 10 frames after trimming.
5. Apply a 5-frame rolling median to each velocity component.
6. Mark rows whose acceleration in or out exceeds 15 m/s^2 as `velocity_valid=False`. They stay in the data; risk metrics skip them.

Result on the same 50 scenarios: 100,919 rows kept, 99.87% with valid velocity.
Acceleration between valid rows: p99 4.6, p99.9 10.3, max 14.8 m/s^2. Ego keeps 100 rows (110 - 2 x 5) in every scenario.
