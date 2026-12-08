"""FastAPI application: single-step float64 CTR training with bounded staged
gradient merging, global-norm clipping, SGD and atomic rollback.

Run locally (CPU):

    PYTHONPATH=/tmp/ctr-pylibs uvicorn app.main:app --host 0.0.0.0 --port 8000

or with Docker Compose (see docker-compose.yml).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import asdict

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from . import __version__
from .calibration import (
    CalibrationError,
    DuplicateExposureError,
    LabelBatchRejected,
    calibration_store,
)
from .engine import (
    DTYPE,
    StepComputationError,
    SampleRecord,
    compare_paths,
    run_sharded_step,
)
from .models import (
    CalibrationQueryIn,
    CalibrationRecordIn,
    CompareRequest,
    ErrorBody,
    HealthResponse,
    LabelBatchIn,
    PredictRequest,
    PredictResponse,
    ResetRequest,
    TrainRequest,
    TrainStepResponse,
)
from .state import state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ctr-training")

app = FastAPI(
    title="CTR Sharded Gradient Training API",
    version=__version__,
    description=(
        "CPU PyTorch + float64 single-step CTR model training. "
        "Product-vector · query-vector logits, mean BCE over the whole step, "
        "per-product gradient merge, global L2 clipping and one SGD step. "
        "Bounded gradient staging with a reported peak row count and sample-read "
        "counter; failed/non-finite steps roll back the entire update."
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_records(samples) -> list[SampleRecord]:
    return [
        SampleRecord(product_id=s.product_id, query=list(s.query), label=s.label)
        for s in samples
    ]


def _to_shards(req: TrainRequest) -> list[list[SampleRecord]]:
    return [[SampleRecord(s.product_id, list(s.query), s.label) for s in shard]
            for shard in req.shards]


def _path_public(result, include_vectors: bool) -> dict:
    payload = {
        "grad_norm_before_clip": result.grad_norm_before_clip,
        "grad_norm_after_clip": result.grad_norm_after_clip,
        "clip_coef": result.clip_coef,
        "clip_applied": result.clip_applied,
        "loss_before_update": result.loss_before_update,
        "click_probs_before": result.click_probs_before,
        "click_probs_after": result.click_probs_after,
    }
    if include_vectors:
        payload["products_after"] = result.products_after.tolist()
        payload["grad_full"] = result.grad_full.tolist()
        payload["clipped_grad"] = result.clipped_grad.tolist()
    return payload


def _train_success_response(req: TrainRequest, report, step_before: int, step_after: int) -> TrainStepResponse:
    r = report.result
    return TrainStepResponse(
        ok=True,
        committed=True,
        rolled_back=False,
        step=step_after,
        step_before=step_before,
        step_after=step_after,
        lr=req.lr,
        clip_threshold=req.clip_threshold,
        max_staged_rows=req.max_staged_rows,
        num_shards=report.num_shards,
        num_samples=report.num_samples,
        shard_sample_counts=report.shard_sample_counts,
        product_ids_seen=report.product_ids_seen,
        distinct_products=len(report.product_ids_seen),
        grad_norm_before_clip=r.grad_norm_before_clip,
        grad_norm_after_clip=r.grad_norm_after_clip,
        clip_coef=r.clip_coef,
        clip_applied=r.clip_applied,
        peak_staged_rows=report.peak_staged_rows,
        sample_reads=report.sample_reads,
        flush_count=report.flush_count,
        loss_before_update=r.loss_before_update,
        click_probs_before=r.click_probs_before,
        click_probs_after=r.click_probs_after,
        shard_partials_raw=[
            {str(pid): row.tolist() for pid, row in partial.items()}
            for partial in report.shard_partials_raw
        ],
        merged_gradients={str(pid): g.tolist() for pid, g in report.merged_gradients.items()},
        products_after=r.products_after.tolist() if req.include_vectors else None,
        # Convenience aliases matching the task's reporting vocabulary.
        pre_clip_norm=r.grad_norm_before_clip,
        norm_before_clip=r.grad_norm_before_clip,
        pre_clip_grad_norm=r.grad_norm_before_clip,
        peak_staged_row_count=report.peak_staged_rows,
        samples_read=report.sample_reads,
    )


def _rollback_response(step_before: int, exc: Exception) -> TrainStepResponse:
    logger.warning("Training step failed and was rolled back: %s: %s", type(exc).__name__, exc)
    return TrainStepResponse(
        ok=False,
        committed=False,
        rolled_back=True,
        step=state.step,
        step_before=step_before,
        step_after=None,
        error=ErrorBody(type=type(exc).__name__, message=str(exc)),
        # Alias fields for clients that look for them.
        rollback=True,
        current_step=state.step,
    )


def _predict_with_products(products: torch.Tensor, req: PredictRequest) -> PredictResponse:
    n_products, dim = products.shape
    records = _to_records(req.samples)
    if not records:
        raise StepComputationError("predict requires at least one sample")
    pids = torch.empty(len(records), dtype=torch.long)
    queries = torch.empty((len(records), dim), dtype=DTYPE)
    for i, s in enumerate(records):
        pid = int(s.product_id)
        if pid < 0 or pid >= n_products:
            raise StepComputationError(
                f"product_id {pid} out of range [0, {n_products}) at sample {i}"
            )
        q = torch.as_tensor(list(s.query), dtype=DTYPE)
        if q.ndim != 1 or q.shape[0] != dim:
            raise StepComputationError(
                f"query dimension at sample {i} is {tuple(q.shape)}, expected ({dim},)"
            )
        if not bool(torch.isfinite(q).all()):
            raise StepComputationError(f"non-finite query at sample {i}")
        pids[i] = pid
        queries[i] = q
    with torch.no_grad():
        logits = (products[pids] * queries).sum(dim=1)
        if not bool(torch.isfinite(logits).all()):
            raise StepComputationError("non-finite logits while predicting")
        probs = torch.sigmoid(logits)
    return PredictResponse(
        step=state.step,
        n_products=n_products,
        dim=dim,
        dtype="float64",
        probabilities=[float(x) for x in probs.tolist()],
        logits=[float(x) for x in logits.tolist()],
    )


def _score_one(products: torch.Tensor, product_id: int, query: list[float]) -> tuple[float, float]:
    """Score one product/query pair with the current committed model.

    Returns ``(logit, click_probability)`` in float64.  Raises
    :class:`StepComputationError` for an out-of-range product, a dimension
    mismatch or non-finite input — the same validation rules as ``/predict``.
    """
    n_products, dim = products.shape
    pid = int(product_id)
    if pid < 0 or pid >= n_products:
        raise StepComputationError(
            f"product_id {pid} out of range [0, {n_products})"
        )
    q = torch.as_tensor(list(query), dtype=DTYPE)
    if q.ndim != 1 or q.shape[0] != dim:
        raise StepComputationError(
            f"query dimension is {tuple(q.shape)}, expected ({dim},)"
        )
    if not bool(torch.isfinite(q).all()):
        raise StepComputationError("non-finite query vector")
    with torch.no_grad():
        logit_t = torch.dot(products[pid], q)
        if not bool(torch.isfinite(logit_t)):
            raise StepComputationError("non-finite logit while scoring calibration record")
        logit = float(logit_t)
        probability = float(torch.sigmoid(logit_t))
    if not math.isfinite(probability):
        raise StepComputationError("non-finite click probability while scoring calibration record")
    return logit, probability


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="ctr-sharded-training",
        version=__version__,
        dtype="float64",
        device="cpu",
        step=state.step,
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "ctr-sharded-training",
        "version": __version__,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "health": "GET /health",
            "state": "GET /state?include_vectors=true",
            "reset": "POST /state/reset",
            "predict": "POST /predict  (alias POST /query)",
            "train_step": "POST /train/step",
            "compare_paths": "POST /train/compare",
            "calibration_record": "POST /calibration/records",
            "calibration_labels": "POST /calibration/labels",
            "calibration_query": "POST /calibration/query  (aliases POST /calibration/summary, POST /calibration/check; GET /calibration/summary)",
            "calibration_records": "GET /calibration/records",
            "calibration_state": "GET /calibration/state",
            "calibration_reset": "POST /calibration/reset  (clears only the calibration ledger)",
        },
        "contract": {
            "sample": {"product_id": "int >= 0", "query": "float64-compatible list[float]", "label": "0|1"},
            "train_request": {
                "shards": "list[list[Sample]]",
                "lr": "float > 0",
                "clip_threshold": "float > 0 (global L2 norm cap)",
                "max_staged_rows": "int >= 1 (bounded staging table capacity)",
            },
            "reports": ["grad_norm_before_clip", "peak_staged_rows", "sample_reads"],
            "rollback": "on computation failure / non-finite values the whole step is restored",
            "calibration": {
                "record": "POST /calibration/records {exposure_id, product_id, query, sampling_probability in (0,1]}; server freezes step + sigmoid probability",
                "labels": "POST /calibration/labels {evaluation_id, labels:[{exposure_id, label:0|1}]}; unknown/duplicate id rejects the whole batch",
                "query": "POST /calibration/query {low?:[0,1], high?:[0,1]}; interval [low,high), high==1 closes the top; IPW w=1/pi; confirmed only when avg_prediction > actual_ctr_upper",
            },
        },
    }


@app.get("/state", tags=["state"])
def get_state(include_vectors: bool = True) -> dict:
    with state.lock:
        return state.status(include_vectors=include_vectors)


@app.post("/state/reset", tags=["state"])
def reset_state(req: ResetRequest | None = None) -> dict:
    body = req if req is not None else ResetRequest()
    with state.lock:
        cfg = state.reset(
            seed=body.seed,
            n_products=body.n_products,
            dim=body.dim,
            scale=body.scale,
        )
        payload = state.status(include_vectors=body.include_vectors)
    return {"ok": True, "reset": True, "config": asdict(cfg), **payload}


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
@app.post("/query", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse | JSONResponse:
    with state.lock:
        try:
            return _predict_with_products(state.products, req)
        except StepComputationError as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}},
            )


@app.post("/train/step", response_model=TrainStepResponse, tags=["training"])
def train_step(req: TrainRequest) -> TrainStepResponse:
    """Run one full step: bounded sharded merge -> global clip -> SGD commit."""
    shards = _to_shards(req)
    with state.lock:
        snapshot = state.snapshot()
        step_before = snapshot[1]
        try:
            report = run_sharded_step(
                state.products,
                shards,
                lr=req.lr,
                clip_threshold=req.clip_threshold,
                max_staged_rows=req.max_staged_rows,
            )
        except Exception as exc:  # any failure -> restore the whole pre-step state
            state.restore(snapshot)
            return _rollback_response(step_before, exc)

        step_after = state.commit(report.result.products_after)
        return _train_success_response(req, report, step_before, step_after)


@app.post("/train/compare", tags=["training"], response_model=None)
def train_compare(req: CompareRequest) -> dict | JSONResponse:
    """Run the whole-batch autograd reference and the sharded bounded-staging
    path from the SAME initial matrix and return the 1e-9 equivalence check.

    Does not mutate server state (unless ``initial_products`` is supplied, which
    is only used as the common starting matrix for the two local paths).
    """
    shards = _to_shards(req)
    flat_samples = [s for shard in shards for s in shard]

    with state.lock:
        if req.initial_products is not None:
            try:
                common0 = torch.as_tensor(req.initial_products, dtype=DTYPE)
                if common0.ndim != 2:
                    raise StepComputationError("initial_products must be a 2D matrix")
                if not bool(torch.isfinite(common0).all()):
                    raise StepComputationError("initial_products contain non-finite values")
            except StepComputationError as exc:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}},
                )
        else:
            common0 = state.products.detach().clone()

        try:
            ref, sharded, comparison = compare_paths(
                common0,
                flat_samples,
                shards,
                lr=req.lr,
                clip_threshold=req.clip_threshold,
                max_staged_rows=req.max_staged_rows,
            )
        except Exception as exc:
            logger.warning("compare failed: %s: %s", type(exc).__name__, exc)
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
            )

    return {
        "ok": True,
        "tolerance": comparison.tolerance,
        "common_initial_products": common0.tolist(),
        "request": {
            "lr": req.lr,
            "clip_threshold": req.clip_threshold,
            "max_staged_rows": req.max_staged_rows,
            "num_shards": len(shards),
            "num_samples": len(flat_samples),
        },
        "reference_whole_batch": {
            "path": "torch-autograd-bce-mean-full-batch-float64",
            **_path_public(ref, include_vectors=True),
        },
        "sharded_bounded_staging": {
            "path": "streaming-counting-reader-bounded-stage-merge-float64",
            **_path_public(sharded.result, include_vectors=True),
            "peak_staged_rows": sharded.peak_staged_rows,
            "sample_reads": sharded.sample_reads,
            "flush_count": sharded.flush_count,
            "shard_sample_counts": sharded.shard_sample_counts,
            "product_ids_seen": sharded.product_ids_seen,
            "shard_partials_raw": [
                {str(pid): row.tolist() for pid, row in partial.items()}
                for partial in sharded.shard_partials_raw
            ],
            "merged_gradients": {
                str(pid): g.tolist() for pid, g in sharded.merged_gradients.items()
            },
        },
        "comparison": {
            "tolerance": comparison.tolerance,
            "norm_abs_diff": comparison.norm_abs_diff,
            "max_param_abs_diff": comparison.max_param_abs_diff,
            "loss_abs_diff": comparison.loss_abs_diff,
            "norm_match": comparison.norm_match,
            "params_match": comparison.params_match,
            "match": comparison.match,
        },
    }


# ---------------------------------------------------------------------------
# Calibration audit API
# ---------------------------------------------------------------------------

def _calibration_error_response(exc: CalibrationError) -> JSONResponse:
    status_code = 409 if isinstance(exc, DuplicateExposureError) else 400
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "accepted": False, "error": exc.to_error_body()},
    )


@app.post("/calibration/records", tags=["calibration"], response_model=None)
@app.post("/calibration/record", tags=["calibration"], response_model=None)
def calibration_record(req: CalibrationRecordIn) -> dict | JSONResponse:
    """Record one exposure and freeze the current step + click probability.

    The click probability is computed from the *currently committed* model with
    the same float64 dot-product/sigmoid path as ``/predict``; afterwards it is
    stored with the record and never recomputed, so later training/reset cannot
    move records between probability bins.
    """
    with state.lock:
        step_at_record = state.step
        try:
            logit, probability = _score_one(state.products, req.product_id, req.query)
        except StepComputationError as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": {"type": type(exc).__name__,
                                                "message": str(exc)}},
            )
    try:
        record = calibration_store.add_record(
            exposure_id=req.exposure_id,
            product_id=req.product_id,
            query=req.query,
            sampling_probability=req.sampling_probability,
            predicted_probability=probability,
            logit=logit,
            step=step_at_record,
        )
    except CalibrationError as exc:
        return _calibration_error_response(exc)
    return {
        "ok": True,
        "recorded": True,
        "record": record.to_public_dict(),
    }


@app.post("/calibration/labels", tags=["calibration"], response_model=None)
def calibration_label_batch(req: LabelBatchIn) -> dict | JSONResponse:
    """Atomically report/correct 0/1 labels for a batch under one evaluation id.

    Unknown exposure ids or duplicate ids within the batch reject the entire
    batch; no label in the batch is applied.
    """
    items = [(item.exposure_id, item.label) for item in req.labels]
    try:
        result = calibration_store.apply_label_batch(req.evaluation_id, items)
    except LabelBatchRejected as exc:
        logger.warning("Calibration label batch rejected (%s): %s",
                       exc.reason, exc)
        return _calibration_error_response(exc)
    except CalibrationError as exc:
        return _calibration_error_response(exc)
    return {"ok": True, "accepted": True, **result}


@app.post("/calibration/query", tags=["calibration"])
@app.post("/calibration/summary", tags=["calibration"])
@app.post("/calibration/check", tags=["calibration"])
def calibration_query(req: CalibrationQueryIn) -> dict:
    """Weighted calibration summary for one half-open probability interval."""
    return calibration_store.summarize(
        low=req.low, high=req.high, include_items=req.include_records
    )


@app.get("/calibration/summary", tags=["calibration"])
@app.get("/calibration/query", tags=["calibration"])
@app.get("/calibration/check", tags=["calibration"])
def calibration_query_get(
    low: float | None = Query(default=None, ge=0.0, le=1.0),
    high: float | None = Query(default=None, ge=0.0, le=1.0),
    include_records: bool = Query(default=True),
) -> dict:
    """GET variant of ``POST /calibration/query`` for curl/browser use."""
    if low is not None and high is not None and low > high:
        raise HTTPException(status_code=422, detail="interval low must be <= high")
    return calibration_store.summarize(low=low, high=high, include_items=include_records)


@app.get("/calibration/records", tags=["calibration"])
def calibration_records(include_query: bool = Query(default=True)) -> dict:
    """List every frozen calibration record with its current label state."""
    records = calibration_store.list_records(include_query=include_query)
    return {"ok": True, "count": len(records), "records": records}


@app.get("/calibration/state", tags=["calibration"])
def calibration_state() -> dict:
    """Ledger counters and the audit trail of accepted label batches."""
    return {"ok": True, **calibration_store.status()}


@app.post("/calibration/reset", tags=["calibration"])
def calibration_reset() -> dict:
    """Clear the calibration ledger only.

    This is a test/demo hygiene helper.  It does **not** reset the model;
    ``POST /state/reset`` likewise leaves calibration records and their frozen
    predictions untouched.
    """
    calibration_store.clear()
    return {
        "ok": True,
        "reset": "calibration_ledger",
        "cleared_records": True,
        "model_state_untouched": True,
        "model_step": state.step,
    }


def create_app() -> FastAPI:
    """Factory used by tests / alternative runners."""
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("CTR_HOST", "0.0.0.0"),
        port=int(os.getenv("CTR_PORT", "8000")),
        workers=1,
    )
