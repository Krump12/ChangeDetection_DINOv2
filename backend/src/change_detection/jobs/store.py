from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, List, Optional
from uuid import uuid4

from backend.src.api.schemas import BatchPredictionJob, JobStatus, PredictionResult


@dataclass
class JobState:
    job: BatchPredictionJob
    results: List[PredictionResult] = field(default_factory=list)


class JobStore:
    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._lock = Lock()

    def create(self, total_pairs: int = 0, message: Optional[str] = None) -> BatchPredictionJob:
        job = BatchPredictionJob(
            job_id=str(uuid4()),
            status=JobStatus.queued,
            total_pairs=total_pairs,
            message=message,
        )
        with self._lock:
            self._jobs[job.job_id] = JobState(job=job)
        return job

    def get(self, job_id: str) -> BatchPredictionJob:
        with self._lock:
            return self._jobs[job_id].job

    def results(self, job_id: str) -> List[PredictionResult]:
        with self._lock:
            return list(self._jobs[job_id].results)

    def update(self, job_id: str, **changes: object) -> BatchPredictionJob:
        with self._lock:
            state = self._jobs[job_id]
            state.job = state.job.model_copy(update=changes)
            return state.job

    def add_result(self, job_id: str, result: PredictionResult) -> None:
        with self._lock:
            state = self._jobs[job_id]
            state.results.append(result)
            processed = state.job.processed_pairs + 1
            failed = state.job.failed_pairs + (1 if result.status == "failed" else 0)
            state.job = state.job.model_copy(update={"processed_pairs": processed, "failed_pairs": failed})


job_store = JobStore()
