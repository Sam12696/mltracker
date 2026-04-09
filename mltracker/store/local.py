"""File-based store — persists experiments and runs as JSON on disk."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from mltracker.experiment import Artifact, Experiment, Metric, Run


def _to_dict(obj) -> dict:
    """Recursively convert dataclasses to plain dicts for JSON serialisation."""
    import dataclasses
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    return obj


class LocalStore:
    """Stores experiments and runs as JSON files under a root directory.

    Directory layout::

        <root>/
          experiments.json          ← index of all experiments
          runs/
            <run_id>.json           ← one file per run
          artifacts/
            <run_id>/               ← copied artifact files
    """

    def __init__(self, root: str = ".mltracker") -> None:
        self.root = Path(root)
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    @property
    def _experiments_file(self) -> Path:
        return self.root / "experiments.json"

    @property
    def _runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def _artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------

    def _load_experiments(self) -> Dict[str, dict]:
        if not self._experiments_file.exists():
            return {}
        return json.loads(self._experiments_file.read_text())

    def _save_experiments(self, data: Dict[str, dict]) -> None:
        self._experiments_file.write_text(json.dumps(data, indent=2))

    def get_or_create_experiment(self, name: str) -> Experiment:
        data = self._load_experiments()
        if name in data:
            d = data[name]
            return Experiment(
                name=d["name"],
                experiment_id=d["experiment_id"],
                created_at=d["created_at"],
                runs=d["runs"],
            )
        exp = Experiment(name=name)
        data[name] = _to_dict(exp)
        self._save_experiments(data)
        return exp

    def list_experiments(self) -> List[Experiment]:
        data = self._load_experiments()
        return [
            Experiment(
                name=d["name"],
                experiment_id=d["experiment_id"],
                created_at=d["created_at"],
                runs=d["runs"],
            )
            for d in data.values()
        ]

    def _add_run_to_experiment(self, experiment_name: str, run_id: str) -> None:
        data = self._load_experiments()
        if experiment_name in data:
            if run_id not in data[experiment_name]["runs"]:
                data[experiment_name]["runs"].append(run_id)
            self._save_experiments(data)

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def _run_file(self, run_id: str) -> Path:
        return self._runs_dir / f"{run_id}.json"

    def save_run(self, run: Run) -> None:
        self._run_file(run.run_id).write_text(json.dumps(_to_dict(run), indent=2))
        self._add_run_to_experiment(run.experiment_name, run.run_id)

    def load_run(self, run_id: str) -> Optional[Run]:
        f = self._run_file(run_id)
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        run = Run(
            run_id=d["run_id"],
            experiment_name=d["experiment_name"],
            status=d["status"],
            start_time=d["start_time"],
            end_time=d["end_time"],
            params=d["params"],
            metrics={
                k: [Metric(**m) for m in v]
                for k, v in d["metrics"].items()
            },
            artifacts=[Artifact(**a) for a in d["artifacts"]],
            tags=d["tags"],
        )
        return run

    def list_runs(self, experiment_name: Optional[str] = None) -> List[Run]:
        runs = []
        for f in self._runs_dir.glob("*.json"):
            run = self.load_run(f.stem)
            if run and (experiment_name is None or run.experiment_name == experiment_name):
                runs.append(run)
        return sorted(runs, key=lambda r: r.start_time, reverse=True)

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    def save_artifact(self, run_id: str, src_path: str) -> Artifact:
        src = Path(src_path)
        if not src.exists():
            raise FileNotFoundError(f"Artifact not found: {src_path}")
        dest_dir = self._artifacts_dir / run_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        shutil.copy2(src, dest)
        return Artifact(
            filename=src.name,
            path=str(dest),
            size_bytes=dest.stat().st_size,
        )
