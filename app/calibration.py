"""Calibration audit store: frozen model predictions + late 0/1 labels.

The search team wants to know whether the CTR model over-predicts click rate
*before* all click reports have arrived.  This module keeps a separate,
process-in-memory ledger of calibration exposures that is deliberately
independent of :mod:`app.state`:

* A calibration record is created from an exposure (``exposure_id``), the
  product/query it was scored with and the sampling probability ``pi`` of the
  exposure entering the evaluation sample.  At recording time the server freezes
  the current model step and the predicted click probability ``p``.  Later
  training steps and ``POST /state/reset`` change the live model but never the
  frozen ``p`` and never the ledger, so interval bucketing always uses the
  predictions that were actually made at exposure time.
* Click labels arrive in batches keyed by an evaluation number
  (``evaluation_id``).  A batch is applied atomically: an unknown exposure id or
  a duplicated id inside the batch rejects the *whole* batch, so no label is
  ever half-updated.  Repeated submissions correct earlier labels and the full
  event history is kept per exposure.
* Calibration queries select one probability interval with the fixed
  half-open convention ``[low, high)``; when ``high == 1`` the top end is closed
  (``[low, 1]``) so predictions exactly equal to 1 are included.
* Every aggregate uses inverse-sampling-probability weights ``w = 1/pi``.
  For unresolved (pending) labels the reachable weighted actual-CTR range is
  obtained by assigning pending labels 0 (lower bound) or 1 (upper bound).
  The model is reported as *confirmed overestimation* only when the weighted
  average frozen prediction is strictly greater than the upper bound.  An
  interval with no exposures reports an empty result.

The math here is pure Python ``float`` (the frozen probabilities originate
from the server's float64 model and cross JSON as doubles); :func:`math.fsum`
is used for the weighted sums.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# Verdict codes returned in ``verdict``.
VERDICT_EMPTY = "empty"
VERDICT_CONFIRMED_OVERESTIMATION = "confirmed_overestimation"
VERDICT_NOT_CONFIRMED = "not_confirmed"

# Error reasons (stable strings for clients / tests).
REASON_DUPLICATE_RECORD = "duplicate_exposure"
REASON_DUPLICATE_IN_BATCH = "duplicate_exposure_in_batch"
REASON_UNKNOWN_EXPOSURE = "unknown_exposure"


class CalibrationError(RuntimeError):
    """Base class for calibration ledger errors."""

    def __init__(self, message: str, *, reason: str = "calibration_error",
                 details: dict[str, Any] | None = None):
        super().__init__(message)
        self.reason = reason
        self.details = details or {}

    def to_error_body(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "reason": self.reason,
            "message": str(self),
            **self.details,
        }


class DuplicateExposureError(CalibrationError):
    """A record is submitted for an exposure id that already exists."""

    def __init__(self, exposure_id: str):
        super().__init__(
            f"exposure_id {exposure_id!r} already has a calibration record; "
            "the recorded prediction is frozen and cannot be re-recorded",
            reason=REASON_DUPLICATE_RECORD,
            details={"exposure_id": exposure_id},
        )


class LabelBatchRejected(CalibrationError):
    """A label batch failed validation; nothing in it was applied."""

    def __init__(self, message: str, *, unknown: Sequence[str] = (),
                 duplicates: Sequence[str] = (), evaluation_id: str | None = None):
        details: dict[str, Any] = {
            "unknown_exposure_ids": list(unknown),
            "duplicate_exposure_ids": list(duplicates),
        }
        if evaluation_id is not None:
            details["evaluation_id"] = evaluation_id
        super().__init__(message, reason="label_batch_rejected", details=details)


@dataclass
class LabelEvent:
    """One accepted label report/correction for an exposure."""

    seq: int
    evaluation_id: str
    label: int
    previous_label: int | None
    kind: str  # "report" | "correction" | "repeat_same"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "evaluation_id": self.evaluation_id,
            "label": self.label,
            "previous_label": self.previous_label,
            "kind": self.kind,
        }


@dataclass
class CalibrationRecord:
    """One frozen calibration exposure with its current label state."""

    exposure_id: str
    product_id: int
    query: list[float]
    sampling_probability: float
    predicted_probability: float
    logit: float
    step: int
    weight: float
    created_seq: int
    label: int | None = None
    label_evaluation_id: str | None = None
    label_events: list[LabelEvent] = field(default_factory=list)

    def label_status(self) -> str:
        return "labeled" if self.label is not None else "pending"

    def to_public_dict(self, *, include_query: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "exposure_id": self.exposure_id,
            "product_id": self.product_id,
            "sampling_probability": self.sampling_probability,
            "weight": self.weight,
            "step_recorded": self.step,
            "logit_recorded": self.logit,
            "predicted_probability": self.predicted_probability,
            "label": self.label,
            "label_status": self.label_status(),
            "label_evaluation_id": self.label_evaluation_id,
            "label_events": [ev.to_dict() for ev in self.label_events],
        }
        if include_query:
            payload["query"] = list(self.query)
        return payload

    def to_item_dict(self) -> dict[str, Any]:
        """Per-row contribution used by interval query responses."""
        return {
            "exposure_id": self.exposure_id,
            "product_id": self.product_id,
            "step_recorded": self.step,
            "predicted_probability": self.predicted_probability,
            "sampling_probability": self.sampling_probability,
            "weight": self.weight,
            "label": self.label,
            "label_status": self.label_status(),
            "label_evaluation_id": self.label_evaluation_id,
            "weighted_prediction": self.weight * self.predicted_probability,
            "weighted_click": (self.weight * float(self.label)
                              if self.label is not None else None),
        }


# ---------------------------------------------------------------------------
# Interval semantics (pure)
# ---------------------------------------------------------------------------

def normalize_bounds(low: float | None, high: float | None) -> tuple[float, float]:
    """Apply defaults ``[0, 1]``; validation of range/order happens in schemas."""
    lo = 0.0 if low is None else float(low)
    hi = 1.0 if high is None else float(high)
    return lo, hi


def interval_contains(probability: float, low: float, high: float) -> bool:
    """Half-open membership ``[low, high)`` with the ``high == 1`` closure rule.

    The lower endpoint is always inclusive.  Normally the upper endpoint is
    exclusive; when the chosen upper endpoint is exactly ``1`` the interval is
    ``[low, 1]`` and predictions equal to ``1`` are included.  All comparisons
    are exact doubles against the frozen recorded probability.
    """
    p = float(probability)
    if p < low:
        return False
    if high == 1.0:
        return p <= 1.0
    return p < high


def interval_selector(low: float, high: float) -> str:
    upper = "]" if high == 1.0 else ")"
    return f"[{_format_bound(low)}, {_format_bound(high)}{upper}"


def _format_bound(x: float) -> str:
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return repr(x)


def _verdict_text(verdict: str, *, avg_prediction: float | None,
                  ctr_lower: float | None, ctr_upper: float | None,
                  num_pending: int) -> str:
    if verdict == VERDICT_EMPTY:
        return "区间内没有曝光，返回空结果，不做高估判定。"
    if verdict == VERDICT_CONFIRMED_OVERESTIMATION:
        margin = avg_prediction - ctr_upper  # type: ignore[operator]
        tail = (
            "（上界按所有待回报曝光均为点击的最有利情形计算）"
            if num_pending else "（标签已到齐，上下限重合为实际加权点击率）"
        )
        return (
            f"加权平均预测 {avg_prediction:.6f} 严格高于实际点击率可达上界 "
            f"{ctr_upper:.6f}（余量 {margin:+.6f}）{tail}，确认模型高估点击率。"
        )
    if num_pending:
        return (
            f"加权平均预测 {avg_prediction:.6f} 未高于可达上界 {ctr_upper:.6f}；"
            "仍有待回报标签（取 0/1 皆有可能），尚不能确认高估。"
        )
    return (
        f"加权平均预测 {avg_prediction:.6f} 未严格高于实际加权点击率 "
        f"{ctr_upper:.6f}，不能确认高估。"
    )


def summarize_records(
    records: Sequence[CalibrationRecord],
    low: float = 0.0,
    high: float = 1.0,
    *,
    include_items: bool = True,
) -> dict[str, Any]:
    """Aggregate the records falling in ``[low, high)`` (``high==1`` closed).

    Weighted by ``w = 1/pi``.  Returns the weighted mean frozen prediction and
    the reachable bounds of the weighted actual CTR with pending labels as
    0 (lower) / 1 (upper).
    """
    lo, hi = normalize_bounds(low, high)
    selected = [r for r in records if interval_contains(r.predicted_probability, lo, hi)]

    interval_info = {
        "low": lo,
        "high": hi,
        "lower_inclusive": True,
        "upper_inclusive": bool(hi == 1.0),
        "endpoint_one_inclusive": bool(hi == 1.0),
        "selector": interval_selector(lo, hi),
        "convention": "left-closed right-open; when high == 1 the upper end is inclusive",
    }

    n = len(selected)
    if n == 0:
        return {
            "ok": True,
            "empty": True,
            "verdict": VERDICT_EMPTY,
            "verdict_text": _verdict_text(VERDICT_EMPTY, avg_prediction=None,
                                          ctr_lower=None, ctr_upper=None, num_pending=0),
            "confirmed_overestimation": False,
            "interval": interval_info,
            "weighting": "inverse_sampling_probability w=1/sampling_probability",
            "num_exposures": 0,
            "num_labeled": 0,
            "num_pending": 0,
            "weight_total": 0.0,
            "avg_prediction": None,
            "actual_ctr_lower": None,
            "actual_ctr_upper": None,
            "actual_ctr_point": None,
            "prediction_minus_upper": None,
            "items": [] if include_items else None,
        }

    weights = [r.weight for r in selected]
    weight_total = math.fsum(weights)

    pred_num = math.fsum(r.weight * r.predicted_probability for r in selected)
    avg_prediction = pred_num / weight_total

    click_weight = math.fsum(
        r.weight * float(r.label) for r in selected if r.label is not None
    )
    pending_weight = math.fsum(r.weight for r in selected if r.label is None)
    num_labeled = sum(1 for r in selected if r.label is not None)
    num_pending = n - num_labeled

    ctr_lower = click_weight / weight_total
    ctr_upper = (click_weight + pending_weight) / weight_total
    ctr_point = ctr_lower if num_pending == 0 else None

    # Strict inequality: equality does NOT confirm overestimation.
    confirmed = avg_prediction > ctr_upper
    verdict = (
        VERDICT_CONFIRMED_OVERESTIMATION if confirmed else VERDICT_NOT_CONFIRMED
    )

    return {
        "ok": True,
        "empty": False,
        "verdict": verdict,
        "verdict_text": _verdict_text(
            verdict,
            avg_prediction=avg_prediction,
            ctr_lower=ctr_lower,
            ctr_upper=ctr_upper,
            num_pending=num_pending,
        ),
        "confirmed_overestimation": confirmed,
        "interval": interval_info,
        "weighting": "inverse_sampling_probability w=1/sampling_probability",
        "num_exposures": n,
        "num_labeled": num_labeled,
        "num_pending": num_pending,
        "weight_total": weight_total,
        "avg_prediction": avg_prediction,
        "actual_ctr_lower": ctr_lower,
        "actual_ctr_upper": ctr_upper,
        "actual_ctr_point": ctr_point,
        "prediction_minus_upper": avg_prediction - ctr_upper,
        "items": [r.to_item_dict() for r in selected] if include_items else None,
    }


# ---------------------------------------------------------------------------
# Thread-safe ledger
# ---------------------------------------------------------------------------

class CalibrationStore:
    """In-memory singleton ledger of calibration records and label batches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, CalibrationRecord] = {}
        self._created_seq = 0
        self._event_seq = 0
        self._label_batches: list[dict[str, Any]] = []

    # -- recording ----------------------------------------------------------

    def add_record(
        self,
        *,
        exposure_id: str,
        product_id: int,
        query: Sequence[float],
        sampling_probability: float,
        predicted_probability: float,
        logit: float,
        step: int,
    ) -> CalibrationRecord:
        eid = str(exposure_id)
        pi = float(sampling_probability)
        if not math.isfinite(pi) or pi <= 0.0 or pi > 1.0:
            raise CalibrationError(
                f"sampling_probability must be a finite value in (0, 1], got {pi!r}",
                reason="invalid_sampling_probability",
            )
        p = float(predicted_probability)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise CalibrationError(
                f"predicted_probability must be in [0, 1], got {p!r}",
                reason="invalid_predicted_probability",
            )
        with self._lock:
            if eid in self._records:
                raise DuplicateExposureError(eid)
            self._created_seq += 1
            record = CalibrationRecord(
                exposure_id=eid,
                product_id=int(product_id),
                query=[float(x) for x in query],
                sampling_probability=pi,
                predicted_probability=p,
                logit=float(logit),
                step=int(step),
                weight=1.0 / pi,
                created_seq=self._created_seq,
            )
            self._records[eid] = record
            return record

    # -- label batches (atomic) --------------------------------------------

    def apply_label_batch(
        self,
        evaluation_id: str,
        items: Sequence[tuple[str, int]],
    ) -> dict[str, Any]:
        """Validate the whole batch then apply every label.

        Raises :class:`LabelBatchRejected` (with unknown / duplicate ids) and
        leaves the ledger untouched when validation fails.
        """
        eval_id = str(evaluation_id)
        if not eval_id:
            raise CalibrationError("evaluation_id must be a non-empty string",
                                   reason="invalid_evaluation_id")
        if not items:
            raise CalibrationError("label batch must contain at least one item",
                                   reason="empty_label_batch")

        with self._lock:
            normalized: list[tuple[str, int]] = []
            seen: set[str] = set()
            duplicates: list[str] = []
            for raw_id, raw_label in items:
                eid = str(raw_id)
                label = int(raw_label)
                if label not in (0, 1):
                    # Schema layer normally rejects this with 422; keep the
                    # ledger safe if called directly.
                    raise CalibrationError(
                        f"label for exposure {eid!r} must be 0 or 1, got {label}",
                        reason="invalid_label",
                        details={"exposure_id": eid},
                    )
                normalized.append((eid, label))
                if eid in seen and eid not in duplicates:
                    duplicates.append(eid)
                seen.add(eid)

            unknown = [eid for eid, _ in normalized if eid not in self._records]

            if duplicates or unknown:
                problems = []
                if duplicates:
                    problems.append(
                        f"duplicate exposure id(s) within batch: {duplicates}"
                    )
                if unknown:
                    problems.append(f"unknown exposure id(s): {unknown}")
                raise LabelBatchRejected(
                    "label batch rejected as a whole — " + "; ".join(problems)
                    + "; no label was changed",
                    unknown=unknown,
                    duplicates=duplicates,
                    evaluation_id=eval_id,
                )

            # All ids known and unique -> apply atomically under the lock.
            reported: list[str] = []
            corrected: list[str] = []
            unchanged: list[str] = []
            for eid, label in normalized:
                record = self._records[eid]
                previous = record.label
                if previous is None:
                    kind = "report"
                    reported.append(eid)
                elif previous == label:
                    kind = "repeat_same"
                    unchanged.append(eid)
                else:
                    kind = "correction"
                    corrected.append(eid)
                self._event_seq += 1
                event = LabelEvent(
                    seq=self._event_seq,
                    evaluation_id=eval_id,
                    label=label,
                    previous_label=previous,
                    kind=kind,
                )
                record.label = label
                record.label_evaluation_id = eval_id
                record.label_events.append(event)

            audit = {
                "evaluation_id": eval_id,
                "batch_size": len(normalized),
                "reported": reported,
                "corrected": corrected,
                "unchanged": unchanged,
                "event_seq_total": self._event_seq,
            }
            self._label_batches.append(audit)
            return dict(audit)

    # -- queries / inspection ----------------------------------------------

    def summarize(self, low: float | None = None, high: float | None = None,
                  *, include_items: bool = True) -> dict[str, Any]:
        lo, hi = normalize_bounds(low, high)
        with self._lock:
            return summarize_records(
                list(self._records.values()), lo, hi, include_items=include_items
            )

    def get_record(self, exposure_id: str) -> CalibrationRecord | None:
        with self._lock:
            return self._records.get(str(exposure_id))

    def list_records(self, *, include_query: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_public_dict(include_query=include_query)
                    for r in self._records.values()]

    def status(self) -> dict[str, Any]:
        with self._lock:
            labeled = sum(1 for r in self._records.values() if r.label is not None)
            return {
                "num_exposures": len(self._records),
                "num_labeled": labeled,
                "num_pending": len(self._records) - labeled,
                "num_label_batches": len(self._label_batches),
                "label_batches": [dict(b) for b in self._label_batches],
            }

    def clear(self) -> None:
        """Drop the whole calibration ledger (test isolation / explicit reset).

        This never touches the model state in :mod:`app.state`; the model reset
        endpoint likewise never clears the calibration ledger.
        """
        with self._lock:
            self._records.clear()
            self._label_batches.clear()
            self._created_seq = 0
            self._event_seq = 0


# Process-wide singleton used by the FastAPI app.
calibration_store = CalibrationStore()
