# av-scenario-mining

Pipeline that finds risky driving scenes (near-collisions, hard braking, cut-ins) in autonomous driving logs.
Input is the public Argoverse 2 Motion Forecasting dataset.

Status: week 2 of 8. Data access, loading, cleaning and a quality gate are in place. Risk metrics are not implemented yet.

## Quick start

```bash
uv sync
uv run python scripts/fetch_sample.py --split val --count 50   # about 12 MB into data/raw/val
uv run python -m av_mining.ingest --raw data/raw/val --out data/clean/val
uv run pytest -q
```

## Layout

| Path | Purpose |
|---|---|
| `scripts/fetch_sample.py` | Downloads a bounded sample from the public `s3://argoverse` bucket over anonymous HTTPS |
| `src/av_mining/loader.py` | Streams scenarios one file at a time and splits the ego vehicle from other tracks |
| `src/av_mining/clean.py` | Cleaning rules, each one backed by a measurement ([docs/cleaning.md](docs/cleaning.md)) |
| `src/av_mining/gate.py` | Scenario-level and run-level quality gate |
| `src/av_mining/ingest.py` | Load, clean, gate and stream to Parquet with a JSON report |
| `tests/fixtures/` | Two unmodified scenarios used by the tests |

## Week 2 result (50 val scenarios)

50/50 scenarios pass the gate. 100,919 rows written in 0.63 s, peak memory about 150 MB.
Acceleration between valid rows went from p99.9 43 m/s^2 (max 187) to p99.9 10.3 (max 14.8).

## Data and license

Data: Argoverse 2, licensed CC BY-NC-SA 4.0 (non-commercial). This project uses it for non-commercial research and portfolio purposes.
Code: MIT.
