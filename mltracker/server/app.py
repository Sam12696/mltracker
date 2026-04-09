"""FastAPI application — REST API + HTML dashboard."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from mltracker.store.local import LocalStore

TEMPLATES_DIR = Path(__file__).parent / "templates"


# ── Pydantic schemas ──────────────────────────────────────────────────

class LogMetricRequest(BaseModel):
    key: str
    value: float
    step: int = 0


class LogParamRequest(BaseModel):
    key: str
    value: Any


class LogTagRequest(BaseModel):
    key: str
    value: str


class CreateRunRequest(BaseModel):
    experiment_name: str
    tags: Optional[Dict[str, str]] = None


# ── App factory ───────────────────────────────────────────────────────

def create_app(store: Optional[LocalStore] = None) -> FastAPI:
    store = store or LocalStore()

    app = FastAPI(
        title="mltracker",
        description="Lightweight ML experiment tracking API",
        version="0.1.0",
    )

    # ── Experiments ──────────────────────────────────────────────────

    @app.get("/api/experiments", tags=["experiments"])
    def list_experiments():
        exps = store.list_experiments()
        return [
            {
                "name": e.name,
                "experiment_id": e.experiment_id,
                "created_at": e.created_at,
                "run_count": len(e.runs),
            }
            for e in exps
        ]

    @app.post("/api/experiments", tags=["experiments"], status_code=201)
    def create_experiment(name: str):
        exp = store.get_or_create_experiment(name)
        return {"name": exp.name, "experiment_id": exp.experiment_id}

    # ── Runs ─────────────────────────────────────────────────────────

    @app.get("/api/runs", tags=["runs"])
    def list_runs(experiment: Optional[str] = None):
        runs = store.list_runs(experiment_name=experiment)
        return [_run_summary(r) for r in runs]

    @app.post("/api/runs", tags=["runs"], status_code=201)
    def create_run(body: CreateRunRequest):
        from mltracker.experiment import Run
        store.get_or_create_experiment(body.experiment_name)
        run = Run.new(body.experiment_name)
        if body.tags:
            for k, v in body.tags.items():
                run.log_tag(k, v)
        store.save_run(run)
        return _run_summary(run)

    @app.get("/api/runs/{run_id}", tags=["runs"])
    def get_run(run_id: str):
        run = store.load_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return _run_detail(run)

    @app.post("/api/runs/{run_id}/metrics", tags=["runs"])
    def log_metric(run_id: str, body: LogMetricRequest):
        run = _get_run_or_404(store, run_id)
        run.log_metric(body.key, body.value, body.step)
        store.save_run(run)
        return {"status": "ok"}

    @app.post("/api/runs/{run_id}/params", tags=["runs"])
    def log_param(run_id: str, body: LogParamRequest):
        run = _get_run_or_404(store, run_id)
        run.log_param(body.key, body.value)
        store.save_run(run)
        return {"status": "ok"}

    @app.post("/api/runs/{run_id}/tags", tags=["runs"])
    def log_tag(run_id: str, body: LogTagRequest):
        run = _get_run_or_404(store, run_id)
        run.log_tag(body.key, body.value)
        store.save_run(run)
        return {"status": "ok"}

    @app.put("/api/runs/{run_id}/finish", tags=["runs"])
    def finish_run(run_id: str, status: str = "finished"):
        run = _get_run_or_404(store, run_id)
        run.finish(status)
        store.save_run(run)
        return {"status": run.status, "duration_seconds": run.duration_seconds}

    # ── Dashboard ────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        template = (TEMPLATES_DIR / "dashboard.html").read_text()
        return HTMLResponse(content=template)

    return app


# ── Helpers ───────────────────────────────────────────────────────────

def _get_run_or_404(store: LocalStore, run_id: str):
    run = store.load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


def _run_summary(run) -> dict:
    return {
        "run_id": run.run_id,
        "experiment_name": run.experiment_name,
        "status": run.status,
        "start_time": run.start_time,
        "end_time": run.end_time,
        "duration_seconds": run.duration_seconds,
        "tags": run.tags,
        "param_count": len(run.params),
        "metric_count": len(run.metrics),
        "artifact_count": len(run.artifacts),
    }


def _run_detail(run) -> dict:
    return {
        **_run_summary(run),
        "params": run.params,
        "metrics": {
            k: [{"step": m.step, "value": m.value, "timestamp": m.timestamp} for m in v]
            for k, v in run.metrics.items()
        },
        "artifacts": [
            {"filename": a.filename, "size_bytes": a.size_bytes, "timestamp": a.timestamp}
            for a in run.artifacts
        ],
    }
