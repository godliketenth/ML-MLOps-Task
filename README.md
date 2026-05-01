# MLOps Batch Job – Rolling-Mean Signal Generator

A minimal MLOps-style batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness**.

The pipeline loads OHLCV market data, computes a rolling mean on the `close` price, generates a binary trading signal, and outputs structured metrics and logs.

---

## Project Structure

```
.
├── run.py              # Main pipeline script
├── config.yaml         # YAML configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies (pinned)
├── Dockerfile          # Docker build file
├── README.md           # This file
├── metrics.json        # Sample output – metrics (generated)
└── run.log             # Sample output – logs (generated)
```

---

## How It Works

1. **Load & validate config** — Parses `config.yaml`, validates required fields (`seed`, `window`, `version`).
2. **Set random seed** — Ensures deterministic, reproducible runs via `numpy.random.seed(seed)`.
3. **Load & validate dataset** — Reads `data.csv`, checks for the `close` column, handles missing/empty/invalid files.
4. **Compute rolling mean** — Calculates a rolling mean on `close` using the configured `window`. The first `window - 1` rows produce `NaN` and are excluded from signal computation.
5. **Generate signal** — `signal = 1` if `close > rolling_mean`, else `signal = 0`.
6. **Write metrics & logs** — Outputs `metrics.json` (machine-readable) and `run.log` (human-readable). Metrics are also printed to stdout.

---

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### Verify outputs

```bash
cat metrics.json
cat run.log
```

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container will:
- Execute the pipeline with the bundled `data.csv` and `config.yaml`
- Print the final `metrics.json` to stdout
- Exit with code `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

```yaml
seed: 42       # Random seed for reproducibility
window: 5      # Rolling mean window size
version: "v1"  # Pipeline version tag
```

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 20,
  "seed": 42,
  "status": "success"
}
```

---

## Error Handling

The pipeline validates inputs and writes an error metrics file on failure:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

Handled error cases:
- Missing input file
- Invalid CSV format / empty file
- Missing required column (`close`)
- Invalid or missing config fields

---

## Logging (`run.log`)

Uses Python's `logging` module. Every run logs:
- Job start timestamp
- Config loaded & validated (seed / window / version)
- Rows loaded
- Processing steps (rolling mean, signal generation)
- Metrics summary
- Job end + final status
- Any exceptions / validation errors
