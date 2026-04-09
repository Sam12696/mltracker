# mltracker

> A lightweight Python SDK and REST API for tracking ML experiments, metrics, parameters, and artifacts.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why mltracker?

MLflow is powerful but heavy to set up. mltracker gives you the core of experiment tracking in a single installable package — a Python SDK, a REST API, and a live dashboard — with no external services, no databases, and no configuration files.

Track your runs. Compare your experiments. Ship faster.

---

## Requirements

- Python 3.9 or higher
- pip

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sam12696/mltracker.git
cd mltracker
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Activate on macOS/Linux:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

### 3. Install the package

```bash
pip install -e .
```

---

## Quick Start

```python
import mltracker

with mltracker.start_run(experiment="my_model") as run:
    run.log_param("learning_rate", 0.001)
    run.log_param("batch_size", 32)

    for epoch in range(10):
        loss = 1.0 / (epoch + 1)
        run.log_metric("loss", loss, step=epoch)
        run.log_metric("accuracy", 1 - loss * 0.8, step=epoch)

    mltracker.log_artifact("model.pkl")
```

That's it. Runs are saved automatically to `.mltracker/` in your working directory.

---

## Running the Example

A full example that simulates three model runs across two experiments is included:

```bash
python examples/track_experiment.py
```

Expected output:

```
INFO  Started run dba4d8cb (experiment=classification)
INFO  Logged artifact: model.pkl (27 bytes)
INFO  Run dba4d8cb finished in 0.078s

--- Run 1: Logistic Regression ---
  > Run ID: dba4d8cb-...
  > Final loss: 0.0437
  > Final accuracy: 0.9629

--- Run 2: Random Forest ---
  > Run ID: 44db4a35-...
  > Final loss: 0.0133
  > Final accuracy: 0.99

--- Run 3: Neural Network ---
  > Run ID: e6003e5a-...
  > Final accuracy: 0.9817
```

---

## Dashboard & REST API

Start the tracking server:

```bash
python -m mltracker.cli
```

Or after install:

```bash
mltracker-server
```

Then open:

| URL | Description |
|---|---|
| `http://127.0.0.1:5000/` | Live experiment dashboard |
| `http://127.0.0.1:5000/docs` | Interactive REST API docs (Swagger UI) |

The dashboard auto-refreshes every 10 seconds and shows:
- All experiments and run counts
- Per-run status, duration, params, metrics
- Sparkline charts for metric history

### CLI options

```bash
mltracker-server --host 0.0.0.0 --port 8080 --store ./my_store
```

---

## REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/experiments` | List all experiments |
| `POST` | `/api/experiments?name=` | Create an experiment |
| `GET` | `/api/runs` | List all runs (filter by `?experiment=`) |
| `POST` | `/api/runs` | Create a new run |
| `GET` | `/api/runs/{run_id}` | Get full run detail |
| `POST` | `/api/runs/{run_id}/metrics` | Log a metric |
| `POST` | `/api/runs/{run_id}/params` | Log a parameter |
| `POST` | `/api/runs/{run_id}/tags` | Set a tag |
| `PUT` | `/api/runs/{run_id}/finish` | Mark a run as finished or failed |

---

## Running the Tests

```bash
# Install test dependencies
pip install -e ".[dev]"

# Run all tests
python -m pytest tests/ -v
```

Expected output:

```
collected 36 items

tests/test_client.py::TestStartRun::test_run_created_and_finished PASSED
tests/test_client.py::TestStartRun::test_run_persisted PASSED
tests/test_client.py::TestStartRun::test_run_failed_on_exception PASSED
tests/test_client.py::TestStartRun::test_no_nested_run_pollution PASSED
tests/test_client.py::TestStartRun::test_tags_applied PASSED
tests/test_client.py::TestLogging::test_log_param PASSED
tests/test_client.py::TestLogging::test_log_metric PASSED
tests/test_client.py::TestLogging::test_log_artifact PASSED
tests/test_client.py::TestLogging::test_log_outside_run_raises PASSED
tests/test_client.py::TestLogging::test_no_active_run_after_context_exits PASSED
tests/test_client.py::TestAPIRoutes::test_list_experiments_empty PASSED
tests/test_client.py::TestAPIRoutes::test_create_and_list_experiment PASSED
tests/test_client.py::TestAPIRoutes::test_create_run_via_api PASSED
tests/test_client.py::TestAPIRoutes::test_log_metric_via_api PASSED
tests/test_client.py::TestAPIRoutes::test_get_run_detail PASSED
tests/test_client.py::TestAPIRoutes::test_get_run_404 PASSED
tests/test_client.py::TestAPIRoutes::test_dashboard_returns_html PASSED
tests/test_experiment.py::TestRun::test_new_generates_unique_ids PASSED
tests/test_experiment.py::TestRun::test_log_param PASSED
tests/test_experiment.py::TestRun::test_log_metric_appends PASSED
tests/test_experiment.py::TestRun::test_latest_metric PASSED
tests/test_experiment.py::TestRun::test_latest_metric_missing_key PASSED
tests/test_experiment.py::TestRun::test_finish_sets_status_and_time PASSED
tests/test_experiment.py::TestRun::test_duration_seconds PASSED
tests/test_experiment.py::TestRun::test_log_tag PASSED
tests/test_experiment.py::TestRun::test_initial_status_is_running PASSED
tests/test_experiment.py::TestExperiment::test_creates_with_unique_id PASSED
tests/test_experiment.py::TestExperiment::test_name_stored PASSED
tests/test_store.py::TestLocalStore::test_create_and_retrieve_experiment PASSED
tests/test_store.py::TestLocalStore::test_list_experiments PASSED
tests/test_store.py::TestLocalStore::test_save_and_load_run PASSED
tests/test_store.py::TestLocalStore::test_load_run_missing_returns_none PASSED
tests/test_store.py::TestLocalStore::test_list_runs_by_experiment PASSED
tests/test_store.py::TestLocalStore::test_run_added_to_experiment PASSED
tests/test_store.py::TestLocalStore::test_save_artifact PASSED
tests/test_store.py::TestLocalStore::test_save_artifact_missing_file_raises PASSED

36 passed in 5.76s
```

### Run with coverage

```bash
python -m pytest tests/ -v --cov=mltracker --cov-report=term-missing
```

---

## How It Works

```
Python SDK  -->  LocalStore (JSON files)  <--  REST API (FastAPI)
                                                      |
                                               Dashboard (HTML)
```

| Layer | File | Responsibility |
|---|---|---|
| **SDK** | `mltracker/client.py` | `start_run()`, `log_param()`, `log_metric()`, `log_artifact()` |
| **Domain** | `mltracker/experiment.py` | `Run`, `Experiment`, `Metric`, `Artifact` dataclasses |
| **Storage** | `mltracker/store/local.py` | Reads/writes runs as JSON files on disk |
| **API** | `mltracker/server/app.py` | FastAPI routes for all tracking operations |
| **Dashboard** | `mltracker/server/templates/` | Single-page HTML dashboard with live metric sparklines |
| **CLI** | `mltracker/cli.py` | `mltracker-server` command to start the server |

---

## Project Structure

```
mltracker/
├── mltracker/
│   ├── __init__.py          # Public SDK API
│   ├── client.py            # SDK: start_run(), log_param(), log_metric(), log_artifact()
│   ├── experiment.py        # Run, Experiment, Metric, Artifact dataclasses
│   ├── cli.py               # mltracker-server CLI entry point
│   ├── store/
│   │   └── local.py         # File-based JSON storage backend
│   └── server/
│       ├── app.py           # FastAPI REST API + route definitions
│       └── templates/
│           └── dashboard.html  # Live experiment dashboard
├── examples/
│   └── track_experiment.py  # Simulates 3 model runs across 2 experiments
├── tests/
│   ├── test_client.py       # SDK + REST API tests
│   ├── test_experiment.py   # Run and Experiment dataclass tests
│   └── test_store.py        # LocalStore persistence tests
├── setup.py
└── requirements.txt
```

---

## License

MIT
