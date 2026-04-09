"""High-level Python SDK — the main interface users interact with."""
from __future__ import annotations
import logging
from contextlib import contextmanager
from typing import Any, Generator, Optional

from mltracker.experiment import Run
from mltracker.store.local import LocalStore

logger = logging.getLogger(__name__)

# Module-level default store — can be overridden with set_store()
_store: LocalStore = LocalStore()
_active_run: Optional[Run] = None


def set_store(store: LocalStore) -> None:
    """Point the SDK at a different store (e.g. for testing)."""
    global _store
    _store = store


def get_store() -> LocalStore:
    return _store


def active_run() -> Optional[Run]:
    return _active_run


@contextmanager
def start_run(
    experiment: str = "default",
    run_name: Optional[str] = None,
    tags: Optional[dict] = None,
) -> Generator[Run, None, None]:
    """Context manager that creates a run, yields it, then saves it.

    Usage::

        with mltracker.start_run(experiment="my_exp") as run:
            run.log_param("lr", 0.01)
            run.log_metric("loss", 0.5, step=1)
    """
    global _active_run

    _store.get_or_create_experiment(experiment)
    run = Run.new(experiment)
    if run_name:
        run.log_tag("run_name", run_name)
    if tags:
        for k, v in tags.items():
            run.log_tag(k, str(v))

    _active_run = run
    _store.save_run(run)
    logger.info("Started run %s (experiment=%s)", run.run_id[:8], experiment)

    try:
        yield run
        run.finish("finished")
    except Exception as exc:
        run.finish("failed")
        logger.error("Run %s failed: %s", run.run_id[:8], exc)
        raise
    finally:
        _store.save_run(run)
        _active_run = None
        logger.info(
            "Run %s %s in %.3fs",
            run.run_id[:8],
            run.status,
            run.duration_seconds or 0,
        )


def log_param(key: str, value: Any) -> None:
    """Log a parameter to the active run."""
    _require_active_run().log_param(key, value)
    _store.save_run(_active_run)


def log_metric(key: str, value: float, step: int = 0) -> None:
    """Log a metric value (optionally at a given step)."""
    _require_active_run().log_metric(key, value, step)
    _store.save_run(_active_run)


def log_artifact(path: str) -> None:
    """Copy a file into the artifact store and record it on the active run."""
    run = _require_active_run()
    artifact = _store.save_artifact(run.run_id, path)
    run.artifacts.append(artifact)
    _store.save_run(run)
    logger.info("Logged artifact: %s (%d bytes)", artifact.filename, artifact.size_bytes)


def log_tag(key: str, value: str) -> None:
    """Set a tag on the active run."""
    _require_active_run().log_tag(key, value)
    _store.save_run(_active_run)


def _require_active_run() -> Run:
    if _active_run is None:
        raise RuntimeError(
            "No active run. Use 'with mltracker.start_run(...) as run:' first."
        )
    return _active_run
