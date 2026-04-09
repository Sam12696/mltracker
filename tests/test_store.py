"""Tests for LocalStore persistence."""
import pytest
from pathlib import Path

from mltracker.experiment import Run
from mltracker.store.local import LocalStore


@pytest.fixture
def store(tmp_path):
    return LocalStore(root=str(tmp_path / ".mltracker"))


class TestLocalStore:
    def test_create_and_retrieve_experiment(self, store):
        exp = store.get_or_create_experiment("my_exp")
        assert exp.name == "my_exp"

        # Idempotent — same ID on second call
        exp2 = store.get_or_create_experiment("my_exp")
        assert exp.experiment_id == exp2.experiment_id

    def test_list_experiments(self, store):
        store.get_or_create_experiment("exp_a")
        store.get_or_create_experiment("exp_b")
        names = [e.name for e in store.list_experiments()]
        assert "exp_a" in names
        assert "exp_b" in names

    def test_save_and_load_run(self, store):
        run = Run.new("exp")
        run.log_param("lr", 0.01)
        run.log_metric("loss", 0.5, step=0)
        store.get_or_create_experiment("exp")
        store.save_run(run)

        loaded = store.load_run(run.run_id)
        assert loaded is not None
        assert loaded.params["lr"] == 0.01
        assert loaded.metrics["loss"][0].value == 0.5

    def test_load_run_missing_returns_none(self, store):
        assert store.load_run("nonexistent-id") is None

    def test_list_runs_by_experiment(self, store):
        store.get_or_create_experiment("exp_a")
        store.get_or_create_experiment("exp_b")
        r1 = Run.new("exp_a")
        r2 = Run.new("exp_b")
        store.save_run(r1)
        store.save_run(r2)

        runs_a = store.list_runs(experiment_name="exp_a")
        assert len(runs_a) == 1
        assert runs_a[0].run_id == r1.run_id

    def test_run_added_to_experiment(self, store):
        store.get_or_create_experiment("exp")
        run = Run.new("exp")
        store.save_run(run)
        exp = store.get_or_create_experiment("exp")
        assert run.run_id in exp.runs

    def test_save_artifact(self, store, tmp_path):
        src = tmp_path / "model.pkl"
        src.write_bytes(b"fake weights")
        store.get_or_create_experiment("exp")
        run = Run.new("exp")
        store.save_run(run)

        artifact = store.save_artifact(run.run_id, str(src))
        assert artifact.filename == "model.pkl"
        assert artifact.size_bytes == len(b"fake weights")
        assert Path(artifact.path).exists()

    def test_save_artifact_missing_file_raises(self, store):
        with pytest.raises(FileNotFoundError):
            store.save_artifact("run-id", "/nonexistent/model.pkl")
