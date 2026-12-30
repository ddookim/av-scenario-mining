# Risk metrics

For every timestep, each dynamic actor within 90 m of the ego gets four values:

| Metric | Meaning |
|---|---|
| `distance` | Centre-to-centre distance now (m) |
| `dcpa`, `tcpa` | Closest point of approach of the centre points under constant velocity: distance (m) and time (s). Negative `tcpa` means the closest point is already behind |
| `ttc` | Time until the two boxes first overlap under constant velocity, sampled every 0.1 s up to 5 s. Empty when they never overlap |

## Model

- Constant velocity, heading held fixed, over a 5 s horizon.
- Objects are oriented boxes. Overlap is checked with the separating axis test on the 4 box axes.
- Rows with `velocity_valid=False` (see [cleaning.md](cleaning.md)) are skipped on either side.

## Why boxes and not circles

A circle enclosing a car has a radius of about 2.5 m. Two such circles overlap at 5 m, but cars in neighbouring lanes are about 3.5 m apart. Every side-by-side car would get TTC 0. Tests cover side-by-side and overtaking traffic in the next lane: both return no TTC.

## Assumptions

| Assumption | Value | Status |
|---|---|---|
| Object sizes (length x width) | vehicle 4.6 x 1.9, bus 12.0 x 2.6, pedestrian 0.6 x 0.6, cyclist 1.8 x 0.6, motorcyclist 2.2 x 0.8 m | Typical values. Argoverse 2 motion forecasting has no sizes |
| Ego position reference | Rear-axle centre; box centre 1.4 m ahead | Argoverse 1 API convention. Not confirmed for Argoverse 2 |
| Actor position reference | Box centre | Assumed |

The rear-axle assumption was added after a check on real data. Without it, three pairs reported TTC 0 for a car 4.4 m behind a stopped ego, with 1.4 m lateral offset. That is a physically impossible overlap. With the offset, none remain.

## Candidate radius

Relative speed between the ego and actors in the sample: p99 30.1 m/s, max 41.6 m/s. A 2 s TTC threshold needs 2 x 42 = 84 m, so the radius is 90 m. Raising it from 50 m added 25,000 pairs and changed no pair with TTC under 2 s. TTC values above 2 s are complete only for slower closing pairs.

## Result on 50 val scenarios

85,290 ego-actor pairs in 0.35 s. 798 pairs have a TTC within 5 s.

| TTC | 0-1 s | 1-2 s | 2-3 s | 3-5 s | 5 s |
|---|---|---|---|---|---|
| Pairs | 2 | 16 | 219 | 534 | 27 |

18 pairs under 2 s, in 4 scenarios.

## Known limitation

Constant velocity with a fixed heading cannot see a steering manoeuvre. The lowest TTC in the sample (0.7 s) is a car starting behind a stopped ego and steering left around it. Three steps later the TTC is gone. Event detection (week 4-5) will need a persistence rule, for example TTC under the threshold for several consecutive steps.
