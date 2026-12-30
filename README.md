# av-scenario-mining

Pipeline that finds risky driving scenes (near-collisions, hard braking, cut-ins) in autonomous driving logs.
Input is the public Argoverse 2 Motion Forecasting dataset.

Status: week 3 of 8. Data access, cleaning, a quality gate and ego risk metrics (closest approach, time to collision) are in place. Event detection is not implemented yet.

## Quick start

```bash
uv sync
uv run python scripts/fetch_sample.py --split val --count 50   # about 12 MB into data/raw/val
uv run python -m av_mining.ingest --raw data/raw/val --out data/clean/val
uv run python -m av_mining.compute_metrics --tracks data/clean/val/tracks.parquet --out data/metrics/val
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
| `src/av_mining/metrics.py` | Closest point of approach and oriented-box time to collision ([docs/metrics.md](docs/metrics.md)) |
| `src/av_mining/compute_metrics.py` | Runs the metrics over cleaned scenarios, one Parquet row group at a time |
| `tests/fixtures/` | Two unmodified scenarios used by the tests |

## Results on 50 val scenarios

| Stage | Result |
|---|---|
| Cleaning | 50/50 scenarios pass the gate. 100,919 rows in 0.63 s, peak memory about 150 MB. Acceleration between valid rows: p99.9 43 to 10.3 m/s^2, max 187 to 14.8 |
| Metrics | 85,290 ego-actor pairs in 0.35 s. 18 pairs with TTC under 2 s, in 4 scenarios |

## Data and license

Data: Argoverse 2, licensed CC BY-NC-SA 4.0 (non-commercial). This project uses it for non-commercial research and portfolio purposes.
Code: MIT.
