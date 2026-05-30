"""
Smoke tests for the PerfDash data pipeline.
Validates JSON ingestion, pandas transformation, and derived column correctness.
"""

import json
import pytest
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/benchmark_results.json")


@pytest.fixture(scope="module")
def raw_data():
    with open(DATA_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def df(raw_data):
    df = pd.DataFrame(raw_data)
    df["date"] = pd.to_datetime(df["date"])
    df["latency_s"] = df["latency_ms"] / 1000
    df["status"] = df["pass"].map({True: "✅ Pass", False: "❌ Fail"})
    df["gpu_memory_pct"] = (df["memory_used_gb"] / 40 * 100).round(1)
    return df


# ── Schema tests ──────────────────────────────────────────────────────────────

def test_data_file_exists():
    assert DATA_PATH.exists(), "benchmark_results.json not found"


def test_required_columns_present(df):
    required = {
        "run_id", "date", "model", "workload", "gpu",
        "throughput_samples_per_sec", "latency_ms",
        "gpu_util_pct", "memory_used_gb", "pass",
    }
    assert required.issubset(set(df.columns)), f"Missing columns: {required - set(df.columns)}"


def test_no_empty_dataframe(df):
    assert len(df) > 0, "DataFrame is empty after loading"


# ── Type & value tests ────────────────────────────────────────────────────────

def test_date_column_is_datetime(df):
    assert pd.api.types.is_datetime64_any_dtype(df["date"]), "date column must be datetime"


def test_throughput_positive(df):
    assert (df["throughput_samples_per_sec"] > 0).all(), "All throughput values must be positive"


def test_latency_positive(df):
    assert (df["latency_ms"] > 0).all(), "All latency values must be positive"


def test_gpu_util_in_range(df):
    assert df["gpu_util_pct"].between(0, 100).all(), "GPU utilisation must be 0–100"


def test_pass_column_is_bool(df):
    assert df["pass"].dtype == bool or set(df["pass"].unique()).issubset({True, False}), \
        "pass column must be boolean"


# ── Transformation tests ──────────────────────────────────────────────────────

def test_latency_s_derived_correctly(df):
    expected = df["latency_ms"] / 1000
    pd.testing.assert_series_equal(df["latency_s"], expected, check_names=False)


def test_status_mapping(df):
    assert set(df["status"].unique()).issubset({"✅ Pass", "❌ Fail"}), \
        "status must only contain Pass or Fail values"


def test_pass_status_consistent(df):
    passing = df[df["pass"] == True]["status"]
    assert (passing == "✅ Pass").all(), "All pass=True rows must have status '✅ Pass'"


def test_gpu_memory_pct_range(df):
    assert df["gpu_memory_pct"].between(0, 100).all(), "Memory % must be 0–100"


# ── Filter simulation tests ───────────────────────────────────────────────────

def test_filter_by_gpu(df):
    gpus = df["gpu"].unique()
    for gpu in gpus:
        filtered = df[df["gpu"] == gpu]
        assert (filtered["gpu"] == gpu).all(), f"Filter by GPU={gpu} returned wrong rows"


def test_filter_by_workload(df):
    workloads = df["workload"].unique()
    for wl in workloads:
        filtered = df[df["workload"] == wl]
        assert len(filtered) > 0, f"No results for workload: {wl}"


def test_filter_by_model(df):
    models = df["model"].unique()
    for model in models:
        filtered = df[df["model"] == model]
        assert len(filtered) > 0, f"No results for model: {model}"
