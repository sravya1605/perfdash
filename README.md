# ⚡ PerfDash — GPU Benchmark Dashboard

Interactive Streamlit dashboard for **GPU cluster workload benchmark result collection, transformation, and visualization**.  
Built to surface benchmark insights across transformer inference, CNN training, and LLM inference runs — with filter controls by model, workload type, GPU, and run date.

![CI](https://github.com/sravya1605/perfdash/actions/workflows/ci.yml/badge.svg)

---

## 📊 What it does

- **Collects** benchmark results from JSON (extensible to REST API or database)
- **Transforms** raw data via a pandas pipeline: type normalisation, derived metrics (latency_s, gpu_memory_pct, pass/fail status)
- **Visualises** benchmark insights across 4 chart types:
  - Throughput over time per model
  - GPU vs workload throughput comparison
  - Latency distribution by workload (box plots)
  - GPU utilisation & memory scatter (bubble chart)
- **Filter controls**: GPU, workload type (CNN Training, Transformer Inference, LLM Inference), model, date range
- **KPI header**: pass rate vs 90% target, avg throughput, avg latency, avg GPU utilisation

---

## 🚀 Quickstart

### Run locally
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```
Open [http://localhost:8501](http://localhost:8501)

### Run with Docker
```bash
docker build -t perfdash .
docker run -p 8501:8501 perfdash
```

### Deploy with Helm (Kubernetes)
```bash
# Single-command spin-up on any cluster
helm install perfdash ./helm/perfdash

# Override values (e.g. scale replicas, change ingress host)
helm install perfdash ./helm/perfdash \
  --set replicaCount=3 \
  --set ingress.hosts[0].host=perfdash.mycluster.com
```

---

## 🗂️ Project structure

```
perfdash/
├── app/
│   └── dashboard.py          # Streamlit dashboard — full pipeline
├── data/
│   └── benchmark_results.json # Sample GPU benchmark results (20 runs)
├── tests/
│   └── test_pipeline.py      # pytest smoke tests — 14 test cases
├── helm/
│   └── perfdash/
│       ├── Chart.yaml
│       ├── values.yaml        # Configurable: replicas, resources, ingress
│       └── templates/
│           ├── deployment.yaml
│           └── service.yaml
├── .github/
│   └── workflows/
│       └── ci.yml             # Build → Test → Docker → Helm validate
├── Dockerfile
└── requirements.txt
```

---

## 🧪 Tests

14 pytest smoke tests covering:
- Schema validation (required columns, types)
- Data transformation correctness (latency derivation, status mapping)
- Filter simulation (GPU, workload, model)
- Value range assertions (GPU util 0–100%, throughput > 0)

```bash
pytest tests/ -v
```

---

## ⚙️ CI/CD Pipeline (GitHub Actions)

On every push to `main` or PR:
1. **pytest** — runs all 14 data pipeline smoke tests
2. **Docker build** — builds image, smoke-tests container starts on port 8501
3. **Helm lint + dry-run** — validates chart renders without errors

GitOps continuous delivery via **Argo CD** — point it at this repo and the Helm chart for automated rollouts on merge.

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `BENCHMARK_DATA_PATH` | `data/benchmark_results.json` | Path to benchmark results JSON |
| `replicaCount` (Helm) | `2` | Number of pod replicas |
| `resources.limits.memory` (Helm) | `512Mi` | Pod memory limit |
| `ingress.hosts[0].host` (Helm) | `perfdash.local` | Ingress hostname |

---

## 📈 Sample benchmark data

20 runs across 5 models (ResNet-50, BERT-Large, GPT-2, VGG-16, Llama-7B),  
3 workload types (CNN Training, Transformer Inference, LLM Inference),  
2 GPUs (A100, H100), 10-day date range.
