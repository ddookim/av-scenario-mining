# av-scenario-mining

Pipeline that finds risky driving scenes (near-collisions, hard braking, cut-ins) in autonomous driving logs.
Input is the public Argoverse 2 Motion Forecasting dataset.

Status: week 1 of 8. Data access, scenario loader, tests and CI are in place. Risk metrics are not implemented yet.

## Quick start

```bash
uv sync
uv run python scripts/fetch_sample.py --split val --count 50   # about 12 MB into data/raw/val
uv run pytest -q
```

## Layout

| Path | Purpose |
|---|---|
| `scripts/fetch_sample.py` | Downloads a bounded sample from the public `s3://argoverse` bucket over anonymous HTTPS |
| `src/av_mining/loader.py` | Streams scenarios one file at a time and splits the ego vehicle from other tracks |
| `tests/fixtures/` | Two unmodified scenarios used by the tests |

## Data and license

Data: Argoverse 2, licensed CC BY-NC-SA 4.0 (non-commercial). This project uses it for non-commercial research and portfolio purposes.
Code: MIT.
