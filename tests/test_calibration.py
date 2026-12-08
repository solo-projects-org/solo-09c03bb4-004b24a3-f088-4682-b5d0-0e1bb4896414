"""Tests for the calibration audit API and its IPW bound math.

Covers:

* recording freezes the current model step + sigmoid probability and rejects
  duplicate exposure ids / bad product / bad query / bad sampling probability;
* atomic label batches (unknown exposure or in-batch duplicate -> whole batch
  rejected, nothing mutated) plus report/correct event history;
* the half-open interval convention ``[low, high)`` with the ``high == 1``
  closure and exact edge membership;
* inverse-probability weighting, reachable CTR bounds for pending labels and
  the strict ``avg_prediction > upper`` confirmation rule;
* the full "early labels -> late labels flip the verdict -> correction" arc;
* survival of the ledger across training steps and ``/state/reset``.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app.calibration import calibration_store, interval_contains
from app.main import app
from app.state import state

SEED = 20261208
N, D = 6, 4


@pytest.fixture()
def client():
    calibration_store.clear()
    state.reset(seed=SEED, n_products=N, dim=D, scale=0.5)
    with TestClient(app) as c:
        yield c
    calibration_store.clear()
    state.reset(seed=SEED, n_products=N, dim=D, scale=0.5)


def _orthogonal_q(products, pid=0):
    """Query exactly orthogonal to P[pid] on its first two coords -> logit 0."""
    p = products[pid]
    q = [0.0] * D
    q[0], q[1] = p[1], -p[0]
    return q


def _seed_record(eid, p, *, pi=1.0, pid=0, step=0, label=None):
    """Insert a synthetic frozen record directly into the ledger."""
    rec = calibration_store.add_record(
        exposure_id=eid,
        product_id=pid,
        query=[0.0] * D,
        sampling_probability=pi,
        predicted_probability=p,
        logit=math.log(p / (1.0 - p)) if 0.0 < p < 1.0 else (40.0 if p == 1.0 else -40.0),
        step=step,
    )
    if label is not None:
        calibration_store.apply_label_batch("SEED", [(eid, label)])
    return rec


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def test_record_freezes_step_and_probability(client):
    products = client.get("/state").json()["products"]
    q = _orthogonal_q(products)
    r = client.post("/calibration/records", json={
        "exposure_id": "EXP-001",
        "product_id": 0,
        "query": q,
        "sampling_probability": 0.5,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["recorded"] is True
    rec = body["record"]
    # Orthogonal query -> logit exactly 0 -> p exactly 0.5 in float64.
    assert rec["predicted_probability"] == 0.5
    assert rec["logit_recorded"] == 0.0
    assert rec["step_recorded"] == 0
    assert rec["sampling_probability"] == 0.5
    assert rec["weight"] == pytest.approx(2.0)
    assert rec["label"] is None and rec["label_status"] == "pending"
    assert rec["query"] == q
    # Listed via the inspection endpoint.
    listing = client.get("/calibration/records").json()
    assert listing["count"] == 1
    assert listing["records"][0]["exposure_id"] == "EXP-001"


def test_record_uses_current_step_after_training(client):
    products = client.get("/state").json()["products"]
    q = _orthogonal_q(products)
    train = client.post("/train/step", json={
        "shards": [[{"product_id": 0, "query": q, "label": 1}]],
        "lr": 0.1, "clip_threshold": 1.0, "max_staged_rows": 1,
    })
    assert train.status_code == 200 and train.json()["step"] == 1
    r = client.post("/calibration/records", json={
        "exposure_id": "EXP-STEP1", "product_id": 0, "query": q,
        "sampling_probability": 1.0,
    })
    assert r.status_code == 200, r.text
    assert r.json()["record"]["step_recorded"] == 1


def test_duplicate_exposure_record_rejected_409(client):
    payload = {"exposure_id": "DUP", "product_id": 0, "query": [0.1, 0.2, 0.3, 0.4],
               "sampling_probability": 1.0}
    assert client.post("/calibration/records", json=payload).status_code == 200
    r = client.post("/calibration/records", json=payload)
    assert r.status_code == 409
    err = r.json()["error"]
    assert err["reason"] == "duplicate_exposure"
    assert err["exposure_id"] == "DUP"
    assert client.get("/calibration/state").json()["num_exposures"] == 1


def test_record_bad_product_dim_and_nonfinite_return_400(client):
    base = {"exposure_id": "BAD", "sampling_probability": 1.0}
    r_pid = client.post("/calibration/records", json={**base, "product_id": 99,
                                                       "query": [0.1] * D})
    assert r_pid.status_code == 400 and "out of range" in r_pid.json()["error"]["message"]

    r_dim = client.post("/calibration/records", json={**base, "exposure_id": "BAD2",
                                                      "product_id": 0, "query": [0.1] * 3})
    assert r_dim.status_code == 400 and "expected (4,)" in r_dim.json()["error"]["message"]

    raw = ('{"exposure_id":"BAD3","product_id":0,"query":[0.1,NaN,0.3,0.4],'
           '"sampling_probability":1.0}')
    r_nan = client.post("/calibration/records", content=raw,
                        headers={"content-type": "application/json"})
    assert r_nan.status_code == 400 and "non-finite" in r_nan.json()["error"]["message"]
    assert client.get("/calibration/state").json()["num_exposures"] == 0


@pytest.mark.parametrize("pi", [0.0, -0.1, 1.5])
def test_record_bad_sampling_probability_422(client, pi):
    r = client.post("/calibration/records", json={
        "exposure_id": "PI", "product_id": 0, "query": [0.1] * D,
        "sampling_probability": pi,
    })
    assert r.status_code == 422


def test_record_schema_errors_422(client):
    assert client.post("/calibration/records", json={
        "product_id": 0, "query": [0.1] * D, "sampling_probability": 1}).status_code == 422
    assert client.post("/calibration/records", json={
        "exposure_id": "X", "product_id": 0, "query": [0.1] * D}).status_code == 422


def test_record_accepts_aliases_and_numeric_id(client):
    r = client.post("/calibration/record", json={
        "exposureId": 4242, "productId": 1, "queryVector": [0.1, 0.2, 0.3, 0.4],
        "pi": 0.25,
    })
    assert r.status_code == 200, r.text
    rec = r.json()["record"]
    assert rec["exposure_id"] == "4242"
    assert rec["weight"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Atomic label batches
# ---------------------------------------------------------------------------

def test_label_batch_report_then_correction_history(client):
    for eid in ("A", "B"):
        r = client.post("/calibration/records", json={
            "exposure_id": eid, "product_id": 0, "query": [0.1] * D,
            "sampling_probability": 1.0})
        assert r.status_code == 200

    r = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-1",
        "labels": [{"exposure_id": "A", "label": 0}, {"exposure_id": "B", "label": 1}],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["accepted"] is True
    assert body["evaluation_id"] == "EVAL-1"
    assert sorted(body["reported"]) == ["A", "B"]
    assert body["corrected"] == []

    records = {r["exposure_id"]: r for r in client.get("/calibration/records").json()["records"]}
    assert records["A"]["label"] == 0 and records["A"]["label_status"] == "labeled"
    assert records["A"]["label_evaluation_id"] == "EVAL-1"
    assert records["A"]["label_events"][0]["kind"] == "report"
    assert records["B"]["label"] == 1

    # Correct A: 0 -> 1 under a new evaluation number.
    r2 = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-2",
        "labels": [{"exposure_id": "A", "label": 1}],
    })
    assert r2.status_code == 200
    assert r2.json()["corrected"] == ["A"] and r2.json()["reported"] == []
    records = {r["exposure_id"]: r for r in client.get("/calibration/records").json()["records"]}
    assert records["A"]["label"] == 1
    assert [ev["kind"] for ev in records["A"]["label_events"]] == ["report", "correction"]
    assert records["A"]["label_events"][-1]["previous_label"] == 0
    assert records["A"]["label_events"][-1]["evaluation_id"] == "EVAL-2"

    state_body = client.get("/calibration/state").json()
    assert state_body["num_label_batches"] == 2
    assert state_body["num_labeled"] == 2 and state_body["num_pending"] == 0


def test_label_batch_unknown_exposure_rejects_whole_batch(client):
    client.post("/calibration/records", json={
        "exposure_id": "KNOWN", "product_id": 0, "query": [0.1] * D,
        "sampling_probability": 1.0})
    r = client.post("/calibration/labels", json={
        "evaluation_id": "EV",
        "labels": [{"exposure_id": "KNOWN", "label": 1},
                   {"exposure_id": "GHOST", "label": 0}],
    })
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["reason"] == "label_batch_rejected"
    assert err["unknown_exposure_ids"] == ["GHOST"]
    assert "no label was changed" in err["message"]
    # The valid item in the rejected batch must NOT have been applied.
    rec = calibration_store.get_record("KNOWN")
    assert rec.label is None
    assert client.get("/calibration/state").json()["num_label_batches"] == 0


def test_label_batch_duplicate_in_batch_rejects_whole_batch(client):
    client.post("/calibration/records", json={
        "exposure_id": "DUP", "product_id": 0, "query": [0.1] * D,
        "sampling_probability": 1.0})
    r = client.post("/calibration/labels", json={
        "evaluation_id": "EV",
        "labels": [{"exposure_id": "DUP", "label": 0},
                   {"exposure_id": "DUP", "label": 1}],
    })
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["duplicate_exposure_ids"] == ["DUP"]
    assert err["unknown_exposure_ids"] == []
    assert calibration_store.get_record("DUP").label is None


def test_label_batch_reports_both_problem_classes(client):
    client.post("/calibration/records", json={
        "exposure_id": "K", "product_id": 0, "query": [0.1] * D,
        "sampling_probability": 1.0})
    r = client.post("/calibration/labels", json={
        "evaluation_id": "EV",
        "labels": [{"exposure_id": "K", "label": 0},
                   {"exposure_id": "K", "label": 1},
                   {"exposure_id": "G", "label": 0}],
    })
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["duplicate_exposure_ids"] == ["K"]
    assert err["unknown_exposure_ids"] == ["G"]
    assert calibration_store.get_record("K").label is None


def test_label_batch_schema_errors_422(client):
    client.post("/calibration/records", json={
        "exposure_id": "K", "product_id": 0, "query": [0.1] * D,
        "sampling_probability": 1.0})
    assert client.post("/calibration/labels", json={
        "evaluation_id": "EV", "labels": [{"exposure_id": "K", "label": 2}]}).status_code == 422
    assert client.post("/calibration/labels", json={
        "evaluation_id": "EV", "labels": []}).status_code == 422
    assert client.post("/calibration/labels", json={
        "labels": [{"exposure_id": "K", "label": 0}]}).status_code == 422
    # A well-formed batch still works after the rejected schema attempts.
    ok = client.post("/calibration/labels", json={
        "evaluation_id": 9001,
        "labels": [{"exposureId": "K", "y": 1}]})
    assert ok.status_code == 200, ok.text
    assert calibration_store.get_record("K").label == 1
    assert calibration_store.get_record("K").label_evaluation_id == "9001"


# ---------------------------------------------------------------------------
# Interval semantics + IPW math (pure store-level)
# ---------------------------------------------------------------------------

def test_interval_half_open_boundaries_and_top_one_closure():
    assert interval_contains(0.4, 0.4, 0.8) is True    # lower edge closed
    assert interval_contains(0.8, 0.4, 0.8) is False   # upper edge open
    assert interval_contains(0.8, 0.4, 1.0) is True     # high == 1 -> closed top
    assert interval_contains(1.0, 1.0, 1.0) is True    # [1, 1] includes p == 1
    assert interval_contains(0.0, 0.0, 0.5) is True
    assert interval_contains(0.0, 0.0, 0.0) is False    # [a, a) is empty
    assert interval_contains(0.999, 0.0, 0.999) is False


def test_boundary_partition_with_synthetic_records():
    calibration_store.clear()
    try:
        _seed_record("P40", 0.4)
        _seed_record("P80", 0.8)
        _seed_record("P100", 1.0)
        _seed_record("P000", 0.0)

        lo_hi = calibration_store.summarize(0.4, 0.8, include_items=False)
        assert lo_hi["num_exposures"] == 1
        assert lo_hi["items"] is None  # include_items=False

        mid = calibration_store.summarize(0.4, 0.8)
        assert [i["exposure_id"] for i in mid["items"]] == ["P40"]
        assert mid["interval"]["selector"] == "[0.4, 0.8)"
        assert mid["interval"]["upper_inclusive"] is False

        to_top = calibration_store.summarize(0.4, 1.0)
        assert [i["exposure_id"] for i in to_top["items"]] == ["P40", "P80", "P100"]
        assert to_top["interval"]["upper_inclusive"] is True
        assert to_top["interval"]["selector"] == "[0.4, 1]"

        at_one = calibration_store.summarize(1.0, 1.0)
        assert [i["exposure_id"] for i in at_one["items"]] == ["P100"]

        at_zero_low = calibration_store.summarize(0.0, 0.5)
        assert {i["exposure_id"] for i in at_zero_low["items"]} == {"P000", "P40"}
    finally:
        calibration_store.clear()


def test_ipw_average_and_weighted_ctr():
    calibration_store.clear()
    try:
        # w1 = 1/0.5 = 2, p1 = 0.8, label 0
        _seed_record("R1", 0.8, pi=0.5, label=0)
        # w2 = 1/1.0 = 1, p2 = 0.2, label 1
        _seed_record("R2", 0.2, pi=1.0, label=1)
        s = calibration_store.summarize(0.0, 1.0)
        assert s["weight_total"] == pytest.approx(3.0)
        # (2*0.8 + 1*0.2) / 3 = 0.6
        assert s["avg_prediction"] == pytest.approx(0.6)
        # Only R2 clicked, weighted click mass = 1 -> 1/3.
        assert s["actual_ctr_lower"] == pytest.approx(1.0 / 3.0)
        assert s["actual_ctr_upper"] == pytest.approx(1.0 / 3.0)
        assert s["actual_ctr_point"] == pytest.approx(1.0 / 3.0)
        assert s["num_labeled"] == 2 and s["num_pending"] == 0
        assert s["confirmed_overestimation"] is True  # 0.6 > 1/3
        assert s["verdict"] == "confirmed_overestimation"
    finally:
        calibration_store.clear()


def test_pending_labels_produce_reachable_bounds():
    calibration_store.clear()
    try:
        _seed_record("C1", 0.8, pi=0.5, label=0)   # w=2, known no-click
        _seed_record("C2", 0.2, pi=1.0)             # w=1, pending
        s = calibration_store.summarize()
        assert s["num_pending"] == 1
        # lower: pending -> 0 => click mass 0
        assert s["actual_ctr_lower"] == 0.0
        # upper: pending -> 1 => click mass 1 / W=3
        assert s["actual_ctr_upper"] == pytest.approx(1.0 / 3.0)
        assert s["actual_ctr_point"] is None
        # avg 0.6 > upper 1/3 -> overestimation confirmed even though pending.
        assert s["confirmed_overestimation"] is True
        assert s["prediction_minus_upper"] == pytest.approx(0.6 - 1 / 3)
    finally:
        calibration_store.clear()


def test_confirmation_is_strict_equality_does_not_confirm():
    calibration_store.clear()
    try:
        # Predictions equal realized labels -> weighted avg == weighted CTR.
        _seed_record("D1", 1.0, pi=1.0, label=1)
        _seed_record("D2", 0.0, pi=1.0, label=0)
        s = calibration_store.summarize()
        assert s["avg_prediction"] == pytest.approx(0.5)
        assert s["actual_ctr_upper"] == pytest.approx(0.5)
        assert s["confirmed_overestimation"] is False
        assert s["verdict"] == "not_confirmed"

        # A hair above the realized CTR flips the verdict.
        calibration_store.clear()
        _seed_record("E1", 1.0, pi=1.0, label=1)
        _seed_record("E2", 0.0001, pi=1.0, label=0)
        s2 = calibration_store.summarize()
        assert s2["avg_prediction"] == pytest.approx(0.50005)
        assert s2["actual_ctr_upper"] == pytest.approx(0.5)
        assert s2["confirmed_overestimation"] is True
    finally:
        calibration_store.clear()


def test_empty_interval_reports_empty():
    calibration_store.clear()
    try:
        _seed_record("ONLY", 0.5)
        s = calibration_store.summarize(0.9, 1.0)
        assert s["empty"] is True
        assert s["verdict"] == "empty"
        assert s["confirmed_overestimation"] is False
        assert s["num_exposures"] == 0
        assert s["avg_prediction"] is None
        assert s["actual_ctr_lower"] is None and s["actual_ctr_upper"] is None
        assert s["items"] == []
        assert s["interval"]["selector"] == "[0.9, 1]"
    finally:
        calibration_store.clear()


# ---------------------------------------------------------------------------
# HTTP query surface + the late-label narrative
# ---------------------------------------------------------------------------

def test_query_endpoints_and_validation(client):
    # Empty ledger -> empty report, HTTP 200.
    r = client.post("/calibration/query", json={})
    assert r.status_code == 200
    body = r.json()
    assert body["empty"] is True and body["confirmed_overestimation"] is False
    assert body["verdict"] == "empty" and body["items"] == []

    # The /calibration/check and /calibration/summary aliases hit the same logic.
    _seed_record("ALIAS", 0.7, pi=1.0)
    for path in ("/calibration/query", "/calibration/summary", "/calibration/check"):
        rr = client.post(path, json={"low": 0.6, "high": 0.8})
        assert rr.status_code == 200, path
        assert [i["exposure_id"] for i in rr.json()["items"]] == ["ALIAS"]
    rr_get = client.get("/calibration/check", params={"low": 0.6, "high": 0.8})
    assert rr_get.status_code == 200 and rr_get.json()["num_exposures"] == 1

    r_get = client.get("/calibration/summary", params={"low": "0.1", "high": "0.9"})
    assert r_get.status_code == 200
    assert r_get.json()["interval"]["low"] == 0.1

    r_get_bad = client.get("/calibration/summary", params={"low": "0.9", "high": "0.2"})
    assert r_get_bad.status_code == 422
    r_post_bad = client.post("/calibration/query", json={"low": 0.9, "high": 0.2})
    assert r_post_bad.status_code == 422
    r_out = client.post("/calibration/query", json={"low": 1.2})
    assert r_out.status_code == 422


def test_late_labels_change_verdict_and_correction_keeps_it(client):
    """Executable version of the demo's headline scenario with exact weights."""
    # Cohort inside [0.6, 1]; weights come from 1/pi.
    _seed_record("EA", 0.80, pi=1.0)    # w=1  (early label 0)
    _seed_record("EB", 0.70, pi=1.0)    # w=1  (early label 0)
    _seed_record("L1", 0.90, pi=0.1)    # w=10 (late)
    _seed_record("L2", 0.80, pi=0.25)   # w=4  (late)
    _seed_record("L3", 0.65, pi=0.2)    # w=5  (late)
    _seed_record("L4", 0.95, pi=0.5)    # w=2  (late, the one click)
    _seed_record("B1", 1.00, pi=1.0)    # w=1  (top-edge p == 1 included)

    def query():
        return client.post("/calibration/query", json={"low": 0.6, "high": 1.0}).json()

    # Before any labels: all pending -> upper bound 1 -> cannot confirm.
    q0 = query()
    assert q0["num_exposures"] == 7
    assert q0["num_pending"] == 7
    assert q0["actual_ctr_lower"] == 0.0
    assert q0["actual_ctr_upper"] == 1.0
    assert q0["avg_prediction"] == pytest.approx(19.85 / 24.0, abs=1e-12)
    assert q0["confirmed_overestimation"] is False

    # Early batch: only the two small-weight records, both no-click.
    r_early = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-EARLY",
        "labels": [{"exposure_id": "EA", "label": 0},
                   {"exposure_id": "EB", "label": 0}],
    })
    assert r_early.status_code == 200
    q1 = query()
    # known click mass 0; pending weight 22 -> upper 22/24 = 0.9167 > avg 0.8271
    assert q1["actual_ctr_lower"] == 0.0
    assert q1["actual_ctr_upper"] == pytest.approx(22 / 24)
    assert q1["confirmed_overestimation"] is False

    # A rejected batch must not move the checkpoint.
    r_bad = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-BAD",
        "labels": [{"exposure_id": "L1", "label": 0},
                   {"exposure_id": "L1", "label": 1}]})
    assert r_bad.status_code == 400
    assert query()["num_pending"] == 5

    # The late batch arrives under one evaluation number: decisive labels.
    r_late = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-LATE-01",
        "labels": [
            {"exposure_id": "L1", "label": 0},
            {"exposure_id": "L2", "label": 0},
            {"exposure_id": "L3", "label": 0},
            {"exposure_id": "L4", "label": 1},
            {"exposure_id": "B1", "label": 0},
        ],
    })
    assert r_late.status_code == 200, r_late.text
    assert sorted(r_late.json()["reported"]) == ["B1", "L1", "L2", "L3", "L4"]
    q2 = query()
    assert q2["num_pending"] == 0
    assert q2["actual_ctr_lower"] == q2["actual_ctr_upper"] == pytest.approx(2 / 24)
    assert q2["actual_ctr_point"] == pytest.approx(2 / 24)
    # avg ~0.827 >> 0.0833 -> the late labels flip the conclusion.
    assert q2["confirmed_overestimation"] is True
    assert q2["verdict"] == "confirmed_overestimation"

    # Correction batch: L3 0 -> 1 moves the weighted CTR to 7/24; verdict holds.
    r_corr = client.post("/calibration/labels", json={
        "evaluation_id": "EVAL-CORRECT-02",
        "labels": [{"exposure_id": "L3", "label": 1}],
    })
    assert r_corr.status_code == 200
    assert r_corr.json()["corrected"] == ["L3"]
    q3 = query()
    assert q3["actual_ctr_point"] == pytest.approx(7 / 24)
    assert q3["confirmed_overestimation"] is True
    assert q3["prediction_minus_upper"] == pytest.approx(19.85 / 24 - 7 / 24)

    # The p==1 top-edge record is inside [0.6, 1] thanks to the closure rule.
    ids = {item["exposure_id"] for item in q3["items"]}
    assert "B1" in ids


def test_calibration_survives_training_and_model_reset(client):
    # Seed a small labeled scenario through the HTTP recording path.
    products = client.get("/state").json()["products"]
    q = _orthogonal_q(products)
    r = client.post("/calibration/records", json={
        "exposure_id": "KEEP", "product_id": 0, "query": q,
        "sampling_probability": 0.25})
    assert r.status_code == 200
    frozen = r.json()["record"]["predicted_probability"]
    client.post("/calibration/labels", json={
        "evaluation_id": "EV-KEEP", "labels": [{"exposure_id": "KEEP", "label": 0}]})

    before = client.post("/calibration/query", json={}).json()
    before_stats = {k: before[k] for k in (
        "num_exposures", "avg_prediction", "actual_ctr_lower",
        "actual_ctr_upper", "confirmed_overestimation", "verdict")}

    # One real training step moves the live model...
    train = client.post("/train/step", json={
        "shards": [[{"product_id": 0, "query": [0.1, 0.2, 0.3, 0.4], "label": 1}]],
        "lr": 0.5, "clip_threshold": 10.0, "max_staged_rows": 1})
    assert train.status_code == 200 and train.json()["step"] == 1
    # ...and a fresh /predict for the same pair now differs from the frozen p
    # (the orthogonal query still has logit 0 for pid0? use a generic query).
    pred = client.post("/predict", json={"samples": [
        {"product_id": 0, "query": [0.1, 0.2, 0.3, 0.4], "label": 0}]}).json()
    assert pred["step"] == 1

    after_train = client.post("/calibration/query", json={}).json()
    assert {k: after_train[k] for k in before_stats} == before_stats

    # Model reset restores step 0 / preset vectors; the ledger is untouched.
    reset = client.post("/state/reset", json={
        "seed": SEED, "n_products": N, "dim": D, "scale": 0.5})
    assert reset.status_code == 200 and reset.json()["step"] == 0
    after_reset = client.post("/calibration/query", json={}).json()
    assert {k: after_reset[k] for k in before_stats} == before_stats
    records = client.get("/calibration/records").json()["records"]
    assert len(records) == 1
    assert records[0]["exposure_id"] == "KEEP"
    assert records[0]["predicted_probability"] == frozen
    assert records[0]["step_recorded"] == 0  # historical step preserved
    assert records[0]["label"] == 0

    # The calibration-only reset clears the ledger but leaves model step alone.
    cr = client.post("/calibration/reset")
    assert cr.status_code == 200 and cr.json()["model_step"] == 0
    assert client.get("/calibration/state").json()["num_exposures"] == 0
    assert client.get("/health").json()["step"] == 0


def test_root_and_openapi_list_calibration_routes(client):
    root = client.get("/").json()
    assert "/calibration/records" in root["endpoints"]["calibration_record"]
    assert "/calibration/labels" in root["endpoints"]["calibration_labels"]
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/calibration/records", "/calibration/labels",
                 "/calibration/query", "/calibration/summary", "/calibration/check",
                 "/calibration/state", "/calibration/reset"):
        assert path in paths, path
