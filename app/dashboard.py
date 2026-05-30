"""
PerfDash — GPU Benchmark Results Dashboard
Collects, transforms, and visualizes GPU cluster workload benchmark data.
Supports filter controls by model, workload type, GPU, and run date.
"""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PerfDash — GPU Benchmark Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data loading & transformation pipeline ───────────────────────────────────
DATA_PATH = Path(os.getenv("BENCHMARK_DATA_PATH", "data/benchmark_results.json"))


@st.cache_data(ttl=60)
def load_and_transform(path: Path) -> pd.DataFrame:
    """
    Collection → Transformation → Visualization pipeline.
    Reads JSON benchmark results, normalises types, derives computed columns.
    """
    with open(path) as f:
        raw = json.load(f)

    df = pd.DataFrame(raw)
    df["date"] = pd.to_datetime(df["date"])
    df["latency_s"] = df["latency_ms"] / 1000
    df["status"] = df["pass"].map({True: "✅ Pass", False: "❌ Fail"})
    df["gpu_memory_pct"] = (df["memory_used_gb"] / 40 * 100).round(1)  # normalised to 40 GB max
    return df


df_full = load_and_transform(DATA_PATH)

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.header("🔧 Filters")

gpus = ["All"] + sorted(df_full["gpu"].unique().tolist())
selected_gpu = st.sidebar.selectbox("GPU", gpus)

workloads = ["All"] + sorted(df_full["workload"].unique().tolist())
selected_workload = st.sidebar.selectbox("Workload Type", workloads)

models = ["All"] + sorted(df_full["model"].unique().tolist())
selected_model = st.sidebar.selectbox("Model", models)

min_date = df_full["date"].min().date()
max_date = df_full["date"].max().date()
date_range = st.sidebar.date_input("Run Date Range", value=(min_date, max_date),
                                    min_value=min_date, max_value=max_date)

# ── Apply filters ─────────────────────────────────────────────────────────────
df = df_full.copy()
if selected_gpu != "All":
    df = df[df["gpu"] == selected_gpu]
if selected_workload != "All":
    df = df[df["workload"] == selected_workload]
if selected_model != "All":
    df = df[df["model"] == selected_model]
if len(date_range) == 2:
    df = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("⚡ PerfDash — GPU Benchmark Dashboard")
st.caption("Performance test result collection, transformation, and visualization for GPU cluster workloads.")

if df.empty:
    st.warning("No results match the current filters.")
    st.stop()

# ── KPI row ───────────────────────────────────────────────────────────────────
total_runs = len(df)
pass_rate = df["pass"].mean() * 100
avg_throughput = df["throughput_samples_per_sec"].mean()
avg_latency = df["latency_ms"].mean()
avg_gpu_util = df["gpu_util_pct"].mean()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Runs", total_runs)
c2.metric("Pass Rate", f"{pass_rate:.1f}%", delta=f"{pass_rate - 90:.1f}% vs 90% target")
c3.metric("Avg Throughput", f"{avg_throughput:,.0f} samples/s")
c4.metric("Avg Latency", f"{avg_latency:.1f} ms")
c5.metric("Avg GPU Util", f"{avg_gpu_util:.1f}%")

st.divider()

# ── Row 1: Throughput over time + Pass/Fail breakdown ─────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Throughput Over Time")
    fig_line = px.line(
        df.sort_values("date"),
        x="date", y="throughput_samples_per_sec",
        color="model", markers=True,
        labels={"throughput_samples_per_sec": "Throughput (samples/s)", "date": "Run Date"},
        template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white",
    )
    fig_line.update_layout(legend_title="Model", height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig_line, use_container_width=True)

with col2:
    st.subheader("Pass / Fail")
    status_counts = df["status"].value_counts().reset_index()
    status_counts.columns = ["status", "count"]
    fig_pie = px.pie(
        status_counts, values="count", names="status",
        color="status",
        color_discrete_map={"✅ Pass": "#4CAF50", "❌ Fail": "#f44336"},
        hole=0.45,
    )
    fig_pie.update_layout(height=320, margin=dict(t=10, b=10), showlegend=True)
    st.plotly_chart(fig_pie, use_container_width=True)

# ── Row 2: GPU comparison bar + Latency distribution ─────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader("Throughput by GPU & Workload")
    gpu_wl = df.groupby(["gpu", "workload"])["throughput_samples_per_sec"].mean().reset_index()
    fig_bar = px.bar(
        gpu_wl, x="workload", y="throughput_samples_per_sec", color="gpu",
        barmode="group",
        labels={"throughput_samples_per_sec": "Avg Throughput (samples/s)", "workload": ""},
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig_bar.update_layout(height=320, margin=dict(t=10, b=10), legend_title="GPU")
    st.plotly_chart(fig_bar, use_container_width=True)

with col4:
    st.subheader("Latency Distribution by Workload")
    fig_box = px.box(
        df, x="workload", y="latency_ms", color="workload",
        labels={"latency_ms": "Latency (ms)", "workload": ""},
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig_box.update_layout(height=320, margin=dict(t=10, b=10), showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

# ── Row 3: GPU utilisation heatmap ───────────────────────────────────────────
st.subheader("GPU Utilisation & Memory — All Runs")
fig_scatter = px.scatter(
    df, x="throughput_samples_per_sec", y="gpu_util_pct",
    size="memory_used_gb", color="model",
    hover_data=["run_id", "gpu", "workload", "latency_ms", "status"],
    labels={
        "throughput_samples_per_sec": "Throughput (samples/s)",
        "gpu_util_pct": "GPU Utilisation (%)",
        "memory_used_gb": "Memory (GB)",
    },
)
fig_scatter.update_layout(height=350, margin=dict(t=10, b=10))
st.plotly_chart(fig_scatter, use_container_width=True)

# ── Raw results table ─────────────────────────────────────────────────────────
with st.expander("📋 Raw Benchmark Results"):
    display_cols = ["run_id", "date", "model", "workload", "gpu",
                    "throughput_samples_per_sec", "latency_ms", "gpu_util_pct",
                    "memory_used_gb", "status"]
    st.dataframe(
        df[display_cols].sort_values("date", ascending=False).reset_index(drop=True),
        use_container_width=True,
    )
