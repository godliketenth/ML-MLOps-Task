#!/usr/bin/env python3
"""
MLOps-style batch job: rolling-mean signal generator.

Loads OHLCV data, computes a rolling mean on the 'close' column,
generates a binary signal (1 if close > rolling_mean, else 0),
and writes structured metrics JSON + detailed logs.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse and return CLI arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps batch job – rolling-mean signal generator"
    )
    parser.add_argument(
        "--input", required=True, type=str,
        help="Path to the input OHLCV CSV file (e.g. data.csv)"
    )
    parser.add_argument(
        "--config", required=True, type=str,
        help="Path to the YAML configuration file (e.g. config.yaml)"
    )
    parser.add_argument(
        "--output", required=True, type=str,
        help="Path for the output metrics JSON file (e.g. metrics.json)"
    )
    parser.add_argument(
        "--log-file", required=True, type=str,
        help="Path for the log file (e.g. run.log)"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both file and stdout."""
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    """Load and validate the YAML config file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file does not contain a valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Basic type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")

    return cfg


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_data(input_path: str) -> pd.DataFrame:
    """Load and validate the input CSV dataset."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Input CSV is empty (no data rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int) -> pd.Series:
    """Compute rolling mean on the 'close' column.

    The first (window - 1) rows will have NaN values because there are not
    enough preceding data points to fill the window.  These NaN rows are
    intentionally kept so that the DataFrame length stays consistent; they
    are excluded from signal computation downstream.
    """
    return df["close"].rolling(window=window).mean()


def generate_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """Generate binary signal: 1 if close > rolling_mean, else 0.

    Rows where rolling_mean is NaN (first window-1 rows) are set to NaN
    and excluded from the signal_rate metric.
    """
    signal = pd.Series(np.nan, index=close.index)
    valid = rolling_mean.notna()
    signal[valid] = (close[valid] > rolling_mean[valid]).astype(int)
    return signal


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def build_success_metrics(
    version: str, rows: int, signal_rate: float, latency_ms: int, seed: int
) -> dict:
    """Build the success metrics dict."""
    return {
        "version": version,
        "rows_processed": rows,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> dict:
    """Build the error metrics dict."""
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    """Write metrics dict as JSON to *output_path*."""
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_file)

    # We need `version` for error metrics even if config loading fails,
    # so we default it and override once config is loaded successfully.
    version = "unknown"

    start_time = time.perf_counter()

    try:
        logger.info("=== Job started ===")

        # --- 1. Load & validate config ---------------------------------
        logger.info("Loading config from '%s' ...", args.config)
        cfg = load_config(args.config)
        version = str(cfg["version"])
        seed = int(cfg["seed"])
        window = int(cfg["window"])
        logger.info(
            "Config validated — seed=%d, window=%d, version=%s",
            seed, window, version,
        )

        # --- 2. Set seed for reproducibility ---------------------------
        np.random.seed(seed)
        logger.info("Random seed set to %d", seed)

        # --- 3. Load & validate dataset --------------------------------
        logger.info("Loading dataset from '%s' ...", args.input)
        df = load_data(args.input)
        logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))

        # --- 4. Rolling mean -------------------------------------------
        logger.info("Computing rolling mean (window=%d) on 'close' ...", window)
        df["rolling_mean"] = compute_rolling_mean(df, window)
        nan_count = df["rolling_mean"].isna().sum()
        logger.info(
            "Rolling mean computed — %d valid values, %d NaN (first %d rows excluded)",
            len(df) - nan_count, nan_count, window - 1,
        )

        # --- 5. Signal generation --------------------------------------
        logger.info("Generating binary signal (close > rolling_mean) ...")
        df["signal"] = generate_signal(df["close"], df["rolling_mean"])
        valid_signals = df["signal"].dropna()
        signal_rate = valid_signals.mean()
        logger.info(
            "Signal generated — %d signals, signal_rate=%.4f",
            len(valid_signals), signal_rate,
        )

        # --- 6. Metrics ------------------------------------------------
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = build_success_metrics(
            version=version,
            rows=len(df),
            signal_rate=signal_rate,
            latency_ms=elapsed_ms,
            seed=seed,
        )
        logger.info("Metrics summary: %s", json.dumps(metrics, indent=2))

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        logger.exception("Job failed with error: %s", exc)
        metrics = build_error_metrics(version=version, error_message=str(exc))

    # Always write metrics (success or error)
    write_metrics(metrics, args.output)
    logger.info("Metrics written to '%s'", args.output)

    # Print final metrics to stdout (Docker requirement)
    print(json.dumps(metrics, indent=2))

    status = metrics.get("status", "unknown")
    logger.info("=== Job finished — status: %s ===", status)

    if status != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
