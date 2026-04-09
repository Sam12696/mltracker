"""Tests for Run and Experiment dataclasses."""
import time
import pytest

from mltracker.experiment import Run, Experiment, Metric


class TestRun:
    def test_new_generates_unique_ids(self):
        r1 = Run.new("exp")
        r2 = Run.new("exp")
        assert r1.run_id != r2.run_id

    def test_log_param(self):
        run = Run.new("exp")
        run.log_param("lr", 0.01)
        assert run.params["lr"] == 0.01

    def test_log_metric_appends(self):
        run = Run.new("exp")
        run.log_metric("loss", 0.9, step=0)
        run.log_metric("loss", 0.7, step=1)
        assert len(run.metrics["loss"]) == 2

    def test_latest_metric(self):
        run = Run.new("exp")
        run.log_metric("loss", 0.9, step=0)
        run.log_metric("loss", 0.5, step=1)
        assert run.latest_metric("loss") == 0.5

    def test_latest_metric_missing_key(self):
        run = Run.new("exp")
        assert run.latest_metric("nonexistent") is None

    def test_finish_sets_status_and_time(self):
        run = Run.new("exp")
        run.finish("finished")
        assert run.status == "finished"
        assert run.end_time is not None

    def test_duration_seconds(self):
        run = Run.new("exp")
        time.sleep(0.05)
        run.finish()
        assert run.duration_seconds >= 0.05

    def test_log_tag(self):
        run = Run.new("exp")
        run.log_tag("env", "production")
        assert run.tags["env"] == "production"

    def test_initial_status_is_running(self):
        run = Run.new("exp")
        assert run.status == "running"


class TestExperiment:
    def test_creates_with_unique_id(self):
        e1 = Experiment(name="exp1")
        e2 = Experiment(name="exp2")
        assert e1.experiment_id != e2.experiment_id

    def test_name_stored(self):
        exp = Experiment(name="my_exp")
        assert exp.name == "my_exp"
