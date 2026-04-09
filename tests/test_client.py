"""Tests for the Python SDK (client.py)."""
import pytest
from pathlib import Path

import mltracker
from mltracker.store.local import LocalStore


@pytest.fixture(autouse=True)
def isolated_store(tmp_path):
    """Point the SDK at a temp store so tests don't pollute each other."""
    store = LocalStore(root=str(tmp_path / ".mltracker"))
    mltracker.set_store(store)
    yield store


class TestStartRun:
    def test_run_created_and_finished(self, isolated_store):
        with mltracker.start_run(experiment="test") as run:
            assert run.status == "running"
        assert run.status == "finished"

    def test_run_persisted(self, isolated_store):
        with mltracker.start_run(experiment="test") as run:
            run_id = run.run_id
        loaded = isolated_store.load_run(run_id)
        assert loaded is not None
        assert loaded.status == "finished"

    def test_run_failed_on_exception(self, isolated_store):
        with pytest.raises(ValueError):
            with mltracker.start_run(experiment="test") as run:
                raise ValueError("boom")
        assert run.status == "failed"

    def test_no_nested_run_pollution(self, isolated_store):
        with mltracker.start_run(experiment="exp1") as run1:
            pass
        with mltracker.start_run(experiment="exp2") as run2:
            pass
        assert run1.run_id != run2.run_id

    def test_tags_applied(self, isolated_store):
        with mltracker.start_run(experiment="test", tags={"env": "ci"}) as run:
            pass
        assert run.tags["env"] == "ci"


class TestLogging:
    def test_log_param(self, isolated_store):
        with mltracker.start_run(experiment="test") as run:
            mltracker.log_param("lr", 0.001)
        assert run.params["lr"] == 0.001

    def test_log_metric(self, isolated_store):
        with mltracker.start_run(experiment="test") as run:
            mltracker.log_metric("loss", 0.9, step=0)
            mltracker.log_metric("loss", 0.7, step=1)
        assert len(run.metrics["loss"]) == 2
        assert run.latest_metric("loss") == 0.7

    def test_log_artifact(self, isolated_store, tmp_path):
        src = tmp_path / "weights.pkl"
        src.write_bytes(b"data")
        with mltracker.start_run(experiment="test") as run:
            mltracker.log_artifact(str(src))
        assert len(run.artifacts) == 1
        assert run.artifacts[0].filename == "weights.pkl"

    def test_log_outside_run_raises(self, isolated_store):
        with pytest.raises(RuntimeError, match="No active run"):
            mltracker.log_param("key", "value")

    def test_no_active_run_after_context_exits(self, isolated_store):
        with mltracker.start_run(experiment="test"):
            pass
        assert mltracker.active_run() is None


class TestAPIRoutes:
    """Smoke-test the REST API via TestClient."""

    def _app(self, store):
        from mltracker.server.app import create_app
        return create_app(store=store)

    def test_list_experiments_empty(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        resp = client.get("/api/experiments")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_create_and_list_experiment(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        client.post("/api/experiments?name=my_exp")
        resp = client.get("/api/experiments")
        names = [e["name"] for e in resp.json()]
        assert "my_exp" in names

    def test_create_run_via_api(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        resp = client.post("/api/runs", json={"experiment_name": "exp"})
        assert resp.status_code == 201
        assert "run_id" in resp.json()

    def test_log_metric_via_api(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        run_id = client.post("/api/runs", json={"experiment_name": "exp"}).json()["run_id"]
        resp = client.post(f"/api/runs/{run_id}/metrics", json={"key": "loss", "value": 0.5, "step": 0})
        assert resp.status_code == 200

    def test_get_run_detail(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        run_id = client.post("/api/runs", json={"experiment_name": "exp"}).json()["run_id"]
        client.post(f"/api/runs/{run_id}/params", json={"key": "lr", "value": 0.01})
        run = client.get(f"/api/runs/{run_id}").json()
        assert run["params"]["lr"] == 0.01

    def test_get_run_404(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        resp = client.get("/api/runs/nonexistent")
        assert resp.status_code == 404

    def test_dashboard_returns_html(self, isolated_store):
        from fastapi.testclient import TestClient
        client = TestClient(self._app(isolated_store))
        resp = client.get("/")
        assert resp.status_code == 200
        assert "mltracker" in resp.text
