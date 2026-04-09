from __future__ import annotations
import uuid
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Metric:
    key: str
    value: float
    step: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class Param:
    key: str
    value: Any


@dataclass
class Artifact:
    filename: str
    path: str
    size_bytes: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class Run:
    run_id: str
    experiment_name: str
    status: str = "running"           # running | finished | failed
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, List[Metric]] = field(default_factory=dict)
    artifacts: List[Artifact] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def new(experiment_name: str) -> "Run":
        return Run(
            run_id=str(uuid.uuid4()),
            experiment_name=experiment_name,
        )

    def log_param(self, key: str, value: Any) -> None:
        self.params[key] = value

    def log_metric(self, key: str, value: float, step: int = 0) -> None:
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append(Metric(key=key, value=value, step=step))

    def log_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def finish(self, status: str = "finished") -> None:
        self.status = status
        self.end_time = time.time()

    @property
    def duration_seconds(self) -> Optional[float]:
        if self.end_time:
            return round(self.end_time - self.start_time, 3)
        return None

    def latest_metric(self, key: str) -> Optional[float]:
        entries = self.metrics.get(key)
        if entries:
            return entries[-1].value
        return None


@dataclass
class Experiment:
    name: str
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    runs: List[str] = field(default_factory=list)   # list of run_ids
