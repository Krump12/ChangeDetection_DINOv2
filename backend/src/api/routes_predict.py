from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException

from backend.src.api.schemas import (
    BatchPredictionJob,
    BatchPredictionRequest,
    JobStatus,
    PredictionResultsResponse,
)
from backend.src.change_detection.data.pairing import discover_pairs
from backend.src.change_detection.engine.predictor import run_batch_prediction
from backend.src.change_detection.jobs.store import job_store
from backend.src.change_detection.models import dinov2_siamese  # noqa: F401

router = APIRouter(prefix="/predict", tags=["predict"])


def _run_job(job_id: str, request: BatchPredictionRequest) -> None:
    try:
        job_store.update(job_id, status=JobStatus.running, message="running")
        results = run_batch_prediction(request, job_id=job_id, on_result=lambda result: job_store.add_result(job_id, result))
        failed = sum(1 for result in results if result.status == "failed")
        final_status = JobStatus.completed_with_errors if failed else JobStatus.completed
        job_store.update(job_id, status=final_status, failed_pairs=failed, message="finished")
    except Exception as exc:
        job_store.update(job_id, status=JobStatus.failed, message=str(exc))


@router.post("/batch", response_model=BatchPredictionJob, status_code=202)
def start_batch_prediction(request: BatchPredictionRequest, background_tasks: BackgroundTasks) -> BatchPredictionJob:
    pairs, skipped = discover_pairs(request.pre_dir, request.post_dir)
    job = job_store.create(total_pairs=len(pairs) + len(skipped), message="queued")
    background_tasks.add_task(_run_job, job.job_id, request)
    return job


@router.get("/jobs/{job_id}", response_model=BatchPredictionJob)
def get_job(job_id: str) -> BatchPredictionJob:
    try:
        return job_store.get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@router.get("/jobs/{job_id}/results", response_model=PredictionResultsResponse)
def get_results(job_id: str) -> PredictionResultsResponse:
    try:
        return PredictionResultsResponse(results=job_store.results(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
