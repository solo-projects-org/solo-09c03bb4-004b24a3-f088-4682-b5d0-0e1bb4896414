"""Pydantic request/response schemas.

The canonical field names follow the task wording (``shards``, ``lr``,
``clip_threshold``, ``max_staged_rows``).  A few common camelCase / short
aliases are accepted as well so the API is easy to drive from different
clients.  Responses always use the canonical snake_case names.
"""

from __future__ import annotations

from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel


class SampleIn(BaseModel):
    """One CTR training sample."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=True, extra="ignore")

    product_id: int = Field(
        validation_alias=AliasChoices("product_id", "productId", "pid"),
        description="Index of the preset product vector, in [0, n_products).",
    )
    query: list[float] = Field(
        validation_alias=AliasChoices("query", "query_vector", "queryVector", "q"),
        description="Query vector; length must equal the preset embedding dim.",
    )
    label: int = Field(
        ge=0,
        le=1,
        validation_alias=AliasChoices(
            "label", "y", "click", "clicked", "is_click", "click_label", "clickLabel"
        ),
        description="0/1 click label.",
    )


class TrainRequest(BaseModel):
    """One single-step sharded training request."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=True, extra="ignore")

    shards: list[list[SampleIn]] = Field(
        validation_alias=AliasChoices(
            "shards", "sample_shards", "sampleShards", "sharded_samples", "groups"
        ),
        description="Sample shards; the global BCE mean is over every sample in all shards.",
    )
    lr: float = Field(
        gt=0,
        validation_alias=AliasChoices("lr", "learning_rate", "learningRate", "eta"),
        description="SGD learning rate (must be finite and > 0).",
    )
    clip_threshold: float = Field(
        gt=0,
        validation_alias=AliasChoices(
            "clip_threshold", "clipThreshold", "clip_norm", "clipNorm", "clip",
            "max_grad_norm", "grad_clip", "threshold",
        ),
        description="Global L2 norm clipping threshold (must be finite and > 0).",
    )
    max_staged_rows: int = Field(
        ge=1,
        validation_alias=AliasChoices(
            "max_staged_rows",
            "maxStagedRows",
            "staged_row_limit",
            "max_staged",
            "max_rows",
            "stage_capacity",
            "max_staged_row_count",
            "staged_rows",
        ),
        description="Maximum number of product gradient rows kept in the staging table; >= 1.",
    )
    include_vectors: bool = Field(
        default=True,
        description="Whether to echo the full post-step product matrix in the response.",
    )


class CompareRequest(TrainRequest):
    """Same as :class:`TrainRequest`, optionally with an explicit common init."""

    initial_products: list[list[float]] | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "initial_products", "initialProducts", "products0", "initial_products_matrix"
        ),
        description=(
            "Common float64 initial product matrix for BOTH paths.  If omitted, "
            "the server's current preset products are snapshotted and used."
        ),
    )


class PredictRequest(BaseModel):
    """Click-probability query against the current committed model."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=True, extra="ignore")

    samples: list[SampleIn] = Field(
        validation_alias=AliasChoices("samples", "items", "records", "queries"),
    )


class ResetRequest(BaseModel):
    """Re-seed / resize the preset product vectors and reset the step counter."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    seed: int = 20261208
    n_products: int = Field(default=6, ge=1, le=10000)
    dim: int = Field(default=4, ge=1, le=4096)
    scale: float = Field(default=0.5, gt=0, le=100.0)
    include_vectors: bool = True


# ---------------------------------------------------------------------------
# Calibration audit schemas
# ---------------------------------------------------------------------------

def _coerce_id(value: Any) -> Any:
    """Normalize numeric/string ids to canonical strings (integral floats too)."""
    if value is None:
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class CalibrationRecordIn(BaseModel):
    """Record one exposure with the model prediction frozen at record time."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=True, extra="ignore")

    exposure_id: str = Field(
        validation_alias=AliasChoices(
            "exposure_id", "exposureId", "exposure", "eid", "曝光ID", "曝光id"
        ),
        description="Unique exposure identifier; ids are canonicalized to strings.",
    )
    product_id: int = Field(
        validation_alias=AliasChoices("product_id", "productId", "pid", "商品ID", "商品id"),
        description="Index of the preset product vector, in [0, n_products).",
    )
    query: list[float] = Field(
        validation_alias=AliasChoices(
            "query", "query_vector", "queryVector", "q", "查询向量"
        ),
        description="Query vector; length must equal the current model dim.",
    )
    sampling_probability: float = Field(
        gt=0,
        le=1,
        validation_alias=AliasChoices(
            "sampling_probability",
            "samplingProbability",
            "sample_probability",
            "sample_prob",
            "inclusion_probability",
            "inclusionProbability",
            "sampling_rate",
            "samplingRate",
            "pi",
            "入样概率",
        ),
        description="Inclusion/sampling probability pi in (0, 1]; weights are 1/pi.",
    )

    @field_validator("exposure_id", mode="before")
    @classmethod
    def _normalize_exposure_id(cls, value: Any) -> Any:
        return _coerce_id(value)


class LabelItemIn(BaseModel):
    """One exposure -> 0/1 click label inside a batch report/correction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    exposure_id: str = Field(
        validation_alias=AliasChoices(
            "exposure_id", "exposureId", "exposure", "eid", "曝光ID", "曝光id"
        ),
    )
    label: int = Field(
        ge=0,
        le=1,
        validation_alias=AliasChoices(
            "label", "y", "click", "clicked", "is_click", "click_label",
            "clickLabel", "标签",
        ),
        description="0/1 click label.",
    )

    @field_validator("exposure_id", mode="before")
    @classmethod
    def _normalize_exposure_id(cls, value: Any) -> Any:
        return _coerce_id(value)


class LabelBatchIn(BaseModel):
    """Atomic batch of label reports/corrections tied to an evaluation number."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    evaluation_id: str = Field(
        min_length=1,
        validation_alias=AliasChoices(
            "evaluation_id",
            "evaluationId",
            "eval_id",
            "evalId",
            "evaluation_no",
            "evaluationNo",
            "eval_no",
            "evalNo",
            "batch_id",
            "batchId",
            "评估号",
            "评估编号",
        ),
        description="Evaluation/batch number used to audit this label report.",
    )
    labels: list[LabelItemIn] = Field(
        min_length=1,
        validation_alias=AliasChoices(
            "labels", "items", "reports", "label_reports", "clicks", "标签", "补报"
        ),
        description="Exposure labels; unknown ids or duplicate ids reject the whole batch.",
    )

    @field_validator("evaluation_id", mode="before")
    @classmethod
    def _normalize_evaluation_id(cls, value: Any) -> Any:
        return _coerce_id(value)


class CalibrationQueryIn(BaseModel):
    """Interval selection for the calibration summary.

    The interval is ``[low, high)`` (left-closed, right-open); when ``high`` is
    exactly ``1`` the upper end is inclusive, i.e. ``[low, 1]``.  Omitting both
    bounds selects the full ``[0, 1]`` range.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    low: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "low", "lower", "lower_bound", "low_probability", "min_prob", "下限"
        ),
    )
    high: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices(
            "high", "upper", "upper_bound", "high_probability", "max_prob", "上限"
        ),
    )
    include_records: bool = Field(
        default=True,
        validation_alias=AliasChoices("include_records", "includeRecords", "with_items"),
    )

    @model_validator(mode="after")
    def _check_order(self) -> "CalibrationQueryIn":
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("interval low must be <= high")
        return self


# ---------------------------------------------------------------------------
# Response models (all fields optional so the rolled-back error shape also
# validates against the same model when response_model is used).
# ---------------------------------------------------------------------------

class ErrorBody(BaseModel):
    type: str
    message: str


class TrainStepResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    committed: bool = False
    rolled_back: bool = False
    step: int | None = None
    step_before: int | None = None
    step_after: int | None = None
    error: ErrorBody | None = None

    lr: float | None = None
    clip_threshold: float | None = None
    max_staged_rows: int | None = None
    num_shards: int | None = None
    num_samples: int | None = None
    shard_sample_counts: list[int] | None = None
    product_ids_seen: list[int] | None = None
    distinct_products: int | None = None

    grad_norm_before_clip: float | None = None
    grad_norm_after_clip: float | None = None
    clip_coef: float | None = None
    clip_applied: bool | None = None

    peak_staged_rows: int | None = None
    sample_reads: int | None = None
    flush_count: int | None = None

    loss_before_update: float | None = None
    click_probs_before: list[float] | None = None
    click_probs_after: list[float] | None = None

    shard_partials_raw: list[dict[str, list[float]]] | None = None
    merged_gradients: dict[str, list[float]] | None = None
    products_after: list[list[float]] | None = None


class PredictResponse(BaseModel):
    step: int
    n_products: int
    dim: int
    dtype: str = "float64"
    probabilities: list[float]
    logits: list[float]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    dtype: str
    device: str
    step: int


def camelize(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively camelCase keys (used only if a client explicitly asks)."""
    if isinstance(data, dict):
        return {to_camel(str(k)): camelize(v) for k, v in data.items()}
    if isinstance(data, list):
        return [camelize(v) for v in data]
    return data
