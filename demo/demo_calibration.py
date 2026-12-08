#!/usr/bin/env python3
"""End-to-end demonstration for the calibration-audit API.

Uses only the Python standard library, so it runs on the host with plain
``python3`` as well as inside the Compose ``calibration-demo`` service.

The scenario answers the search team's question *"is the model over-predicting
CTR while click reports are still missing?"* and exercises exactly the three
beats requested:

  1. **Interval boundaries** — records with frozen predictions at the edges of
     ``[low, high)`` prove the left-closed/right-open rule and the special
     ``high == 1`` closure (a recorded ``p == 1`` exposure is selected by
     ``[1, 1]``).
  2. **Late labels change the conclusion** — before labels arrive every bound
     is wide (upper = 1, verdict "not confirmed"); two rejected batches
     (in-batch duplicate / unknown exposure) prove whole-batch atomicity; a
     small early batch leaves the upper bound above the weighted mean
     prediction; the late evaluation batch reports the missing labels and the
     verdict flips to ``confirmed_overestimation``; a later correction moves
     the weighted CTR while the conclusion holds.
  3. **Re-check after training and reset** — one training step moves the live
     model (a fresh ``/predict`` for the same pair changes), and
     ``POST /state/reset`` restores step 0; the calibration summary for the
     same interval is byte-for-byte the same because bins use the predictions
     frozen at recording time and the ledger is independent of model reset.

Usage:
    python3 demo/demo_calibration.py [--base-url http://127.0.0.1:8000]
    BASE_URL=http://api:8000 python3 demo/demo_calibration.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

SEED = 20261208
N_PRODUCTS = 6
DIM = 4

# Headline interval and hand-computed reference numbers (target probabilities).
HEAD_LOW, HEAD_HIGH = 0.6, 1.0
# (eid, pid, target p or z, pi, cohort role)
SPEC: list[dict] = [
    {"eid": "CAL-EARLY-A", "pid": 0, "p": 0.80, "pi": 1.00, "role": "early", "label": 0},
    {"eid": "CAL-EARLY-B", "pid": 1, "p": 0.70, "pi": 1.00, "role": "early", "label": 0},
    {"eid": "CAL-LATE-1", "pid": 2, "p": 0.90, "pi": 0.10, "role": "late", "label": 0},
    {"eid": "CAL-LATE-2", "pid": 3, "p": 0.80, "pi": 0.25, "role": "late", "label": 0},
    {"eid": "CAL-LATE-3", "pid": 4, "p": 0.65, "pi": 0.20, "role": "late", "label": 0},
    {"eid": "CAL-LATE-4", "pid": 5, "p": 0.95, "pi": 0.50, "role": "late", "label": 1},
    {"eid": "CAL-EDGE-ONE", "pid": 0, "z": 100.0, "pi": 1.00, "role": "late", "label": 0},
    # Boundary specimens live BELOW the headline [0.6, 1] band so the two
    # demonstrations stay independent: [p_low, p_high) spans exactly these two.
    {"eid": "CAL-EDGE-LOW", "pid": 1, "p": 0.20, "pi": 1.00, "role": "edge", "label": None},
    {"eid": "CAL-EDGE-HIGH", "pid": 2, "p": 0.40, "pi": 1.00, "role": "edge", "label": None},
]
# Target weighted sums for the headline cohort (first seven records).
HEAD_W = 24.0
HEAD_PRED_NUM = 19.85          # sum w * p_target
EARLY_PENDING_W = 22.0         # weights of the five not-yet-early records
LATE_CLICK_W = 2.0             # CAL-LATE-4 (w=2) is the only late click
CORRECTED_CLICK_W = 7.0        # after correcting CAL-LATE-3 (w=5) 0 -> 1

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        check.failed = True  # type: ignore[attr-defined]


check.failed = False  # type: ignore[attr-defined]


def call(base_url: str, method: str, path: str, payload=None, raw: str | None = None):
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    data = None
    if raw is not None:
        data = raw.encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}
    except urllib.error.URLError as exc:
        print(f"  !! cannot reach {url}: {exc}")
        sys.exit(2)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def derive_query(products: list[list[float]], pid: int, z: float) -> list[float]:
    """q parallel to P[pid] with P[pid] . q == z (so sigma(z) is the target)."""
    pvec = products[pid]
    norm2 = sum(x * x for x in pvec)
    return [x * z / norm2 for x in pvec]


def ids(summary: dict) -> set[str]:
    return {item["exposure_id"] for item in (summary.get("items") or [])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.getenv("BASE_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    base = args.base_url

    print("=" * 80)
    print("Calibration-audit API demo — IPW CTR calibration with late labels")
    print(f"base_url = {base}")
    print("beats    = [1] interval boundaries  [2] late labels flip verdict  "
          "[3] re-check after reset")
    print("=" * 80)

    # 0) Health + clean ledgers + deterministic model preset -------------------
    status, health = call(base, "GET", "/health")
    print("\n[0] GET /health ->", status, {k: health.get(k) for k in
                                          ("status", "step", "dtype", "device")})
    check("health ok", status == 200 and health.get("status") == "ok")

    status, cal_reset = call(base, "POST", "/calibration/reset")
    check("calibration ledger reset for a re-runnable demo",
          status == 200 and cal_reset.get("reset") == "calibration_ledger",
          f"model_step={cal_reset.get('model_step')}")

    status, reset = call(base, "POST", "/state/reset",
                         {"seed": SEED, "n_products": N_PRODUCTS, "dim": DIM, "scale": 0.5})
    check("model reset to documented preset",
          status == 200 and reset.get("step") == 0 and len(reset.get("products", [])) == N_PRODUCTS)
    products = reset["products"]

    # 1) Record the nine exposures; the server freezes step + p ---------------
    print("\n[1] POST /calibration/records — 9 exposures, server freezes step & p")
    records: dict[str, dict] = {}
    for spec in SPEC:
        z = spec["z"] if "z" in spec else logit(spec["p"])
        q = derive_query(products, spec["pid"], z)
        payload = {"exposure_id": spec["eid"], "product_id": spec["pid"],
                   "query": q, "sampling_probability": spec["pi"]}
        status, body = call(base, "POST", "/calibration/records", payload)
        if status != 200:
            check(f"record {spec['eid']}", False, f"HTTP {status} {body}")
            continue
        rec = body["record"]
        records[spec["eid"]] = rec
        target_p = 1.0 if "z" in spec else spec["p"]
        err = abs(rec["predicted_probability"] - target_p)
        check(f"record {spec['eid']} frozen at step 0 / p~{target_p:.2f}",
              rec["step_recorded"] == 0 and err < 1e-9 and rec["weight"] == 1.0 / spec["pi"],
              f"p={rec['predicted_probability']:.12f} (|Δ|={err:.2e}), w={rec['weight']:.3f}")

    # Duplicate recording is rejected (the frozen prediction cannot be re-set).
    first = SPEC[0]
    z0 = logit(first["p"])
    dup_payload = {"exposure_id": first["eid"], "product_id": first["pid"],
                   "query": derive_query(products, first["pid"], z0),
                   "sampling_probability": first["pi"]}
    status, dup = call(base, "POST", "/calibration/records", dup_payload)
    check("duplicate exposure record -> 409 duplicate_exposure",
          status == 409 and dup.get("error", {}).get("reason") == "duplicate_exposure",
          f"HTTP {status}")

    # 2) Interval boundary semantics ----------------------------------------
    print("\n[2] Interval boundaries — [low, high) left-closed/right-open, high=1 closes top")
    p_low = records["CAL-EDGE-LOW"]["predicted_probability"]
    p_high = records["CAL-EDGE-HIGH"]["predicted_probability"]
    p_one = records["CAL-EDGE-ONE"]["predicted_probability"]
    print(f"    frozen edge probabilities: EDGE-LOW={p_low!r}  EDGE-HIGH={p_high!r}  "
          f"EDGE-ONE={p_one!r}")
    check("engine can produce a frozen prediction exactly 1.0", p_one == 1.0,
          f"p(EDGE-ONE)={p_one!r}")

    status, edge_half = call(base, "POST", "/calibration/query",
                             {"low": p_low, "high": p_high})
    eids_half = ids(edge_half)
    print(f"    query [{p_low!r}, {p_high!r}) -> {sorted(eids_half)}")
    check("half-open interval selects exactly the lower-edge specimen",
          eids_half == {"CAL-EDGE-LOW"},
          f"got {sorted(eids_half)}")
    check("lower edge p==low is included", "CAL-EDGE-LOW" in eids_half)
    check("upper edge p==high is excluded (half-open)", "CAL-EDGE-HIGH" not in eids_half)
    check("selector echoes half-open notation",
          edge_half["interval"]["selector"].startswith("[")
          and edge_half["interval"]["selector"].endswith(")"))

    status, edge_top = call(base, "POST", "/calibration/query", {"low": p_low, "high": 1.0})
    eids_top = ids(edge_top)
    print(f"    query [{p_low!r}, 1] -> {sorted(eids_top)}")
    check("high == 1 closes the top: EDGE-HIGH included", "CAL-EDGE-HIGH" in eids_top)
    check("high == 1 closes the top: EDGE-ONE (p==1) included", "CAL-EDGE-ONE" in eids_top)
    check("interval flags report upper_inclusive=true",
          edge_top["interval"]["upper_inclusive"] is True and
          edge_top["interval"]["endpoint_one_inclusive"] is True)

    status, at_one = call(base, "POST", "/calibration/query", {"low": 1.0, "high": 1.0})
    print(f"    query [1, 1] -> {sorted(ids(at_one))}  selector={at_one['interval']['selector']}")
    check("[1, 1] selects exactly the p==1 record via the endpoint-1 rule",
          ids(at_one) == {"CAL-EDGE-ONE"})

    status, literal = call(base, "POST", "/calibration/query", {"low": 0.4, "high": 0.8})
    print(f"    literal [0.4, 0.8) -> n={literal['num_exposures']}, "
          f"ids={sorted(ids(literal))} (edge floats use the exact stored doubles above)")
    check("literal interval uses the documented selector",
          literal["interval"]["selector"] == "[0.4, 0.8)")

    # 3) Headline interval, before labels: wide reachable bounds -------------
    print(f"\n[3] Headline interval [{HEAD_LOW}, {HEAD_HIGH}] — labels not yet reported")

    def headline_query():
        return call(base, "POST", "/calibration/query",
                    {"low": HEAD_LOW, "high": HEAD_HIGH})[1]

    q0 = headline_query()
    print(f"    n={q0['num_exposures']} labeled={q0['num_labeled']} pending={q0['num_pending']}")
    print(f"    weighted avg prediction = {q0['avg_prediction']:.12f} "
          f"(target {HEAD_PRED_NUM / HEAD_W:.12f})")
    print(f"    reachable CTR bounds    = [{q0['actual_ctr_lower']:.6f}, "
          f"{q0['actual_ctr_upper']:.6f}]  (pending -> 0 / 1)")
    print(f"    verdict                = {q0['verdict']} | {q0['verdict_text']}")
    check("headline cohort has 7 exposures", q0["num_exposures"] == 7)
    check("all 7 pending initially", q0["num_pending"] == 7 and q0["num_labeled"] == 0)
    check("pending-only bounds are [0, 1]",
          q0["actual_ctr_lower"] == 0.0 and q0["actual_ctr_upper"] == 1.0)
    check("IPW avg matches hand-computed 19.85/24",
          abs(q0["avg_prediction"] - HEAD_PRED_NUM / HEAD_W) < 1e-9,
          f"avg={q0['avg_prediction']:.10f}")
    check("no confirmation while upper bound is 1",
          q0["confirmed_overestimation"] is False and q0["verdict"] == "not_confirmed")

    # 4) Atomic rejection of bad batches ------------------------------------
    print("\n[4] Batch validation — unknown exposure / in-batch duplicate reject ALL")
    bad_dup = {"evaluation_id": "EVAL-BAD-DUP", "labels": [
        {"exposure_id": "CAL-LATE-1", "label": 0},
        {"exposure_id": "CAL-LATE-1", "label": 1}]}
    status, bdup = call(base, "POST", "/calibration/labels", bad_dup)
    print(f"    duplicate batch -> HTTP {status} reason={bdup.get('error', {}).get('reason')} "
          f"dups={bdup.get('error', {}).get('duplicate_exposure_ids')}")
    check("in-batch duplicate -> HTTP 400 whole-batch rejection",
          status == 400 and bdup["error"]["reason"] == "label_batch_rejected"
          and bdup["error"]["duplicate_exposure_ids"] == ["CAL-LATE-1"])

    bad_unknown = {"evaluation_id": "EVAL-BAD-UNKNOWN", "labels": [
        {"exposure_id": "CAL-GHOST-999", "label": 0},
        {"exposure_id": "CAL-LATE-2", "label": 0}]}
    status, bunk = call(base, "POST", "/calibration/labels", bad_unknown)
    print(f"    unknown batch  -> HTTP {status} unknown="
          f"{bunk.get('error', {}).get('unknown_exposure_ids')}")
    check("unknown exposure -> HTTP 400 whole-batch rejection",
          status == 400 and bunk["error"]["unknown_exposure_ids"] == ["CAL-GHOST-999"])

    q_after_bad = headline_query()
    check("rejected batches changed nothing (still 7 pending)",
          q_after_bad["num_pending"] == 7 and q_after_bad["actual_ctr_upper"] == 1.0)

    # 5) Early labels (small weight) -> upper bound still above the prediction
    print("\n[5] Early batch EVAL-EARLY-01 — the two small-weight labels arrive")
    early = {"evaluation_id": "EVAL-EARLY-01", "labels": [
        {"exposure_id": "CAL-EARLY-A", "label": 0},
        {"exposure_id": "CAL-EARLY-B", "label": 0}]}
    status, re_early = call(base, "POST", "/calibration/labels", early)
    print(f"    -> HTTP {status} reported={re_early.get('reported')} corrected={re_early.get('corrected')}")
    check("early batch accepted", status == 200 and re_early.get("accepted") is True
          and re_early.get("reported") == ["CAL-EARLY-A", "CAL-EARLY-B"])

    q1 = headline_query()
    print(f"    bounds = [{q1['actual_ctr_lower']:.6f}, {q1['actual_ctr_upper']:.6f}] "
          f"(upper target {EARLY_PENDING_W / HEAD_W:.6f})")
    print(f"    avg prediction = {q1['avg_prediction']:.6f}  confirmed="
          f"{q1['confirmed_overestimation']}")
    check("early labels tighten upper to 22/24",
          abs(q1["actual_ctr_upper"] - EARLY_PENDING_W / HEAD_W) < 1e-12
          and q1["actual_ctr_lower"] == 0.0 and q1["num_pending"] == 5)
    check("still not confirmed: avg 0.827 < upper 0.917",
          q1["confirmed_overestimation"] is False)

    # 6) The late evaluation batch arrives -> conclusion flips ---------------
    print("\n[6] Late batch EVAL-LATE-02 — the missing click reports arrive")
    late = {"evaluation_id": "EVAL-LATE-02", "labels": [
        {"exposure_id": "CAL-LATE-1", "label": 0},
        {"exposure_id": "CAL-LATE-2", "label": 0},
        {"exposure_id": "CAL-LATE-3", "label": 0},
        {"exposure_id": "CAL-LATE-4", "label": 1},
        {"exposure_id": "CAL-EDGE-ONE", "label": 0},
    ]}
    status, re_late = call(base, "POST", "/calibration/labels", late)
    print(f"    -> HTTP {status} reported={sorted(re_late.get('reported', []))}")
    check("late batch accepted for all five exposures",
          status == 200 and len(re_late.get("reported", [])) == 5)

    q2 = headline_query()
    print(f"    bounds = [{q2['actual_ctr_lower']:.6f}, {q2['actual_ctr_upper']:.6f}] "
          f"(collapsed; target {LATE_CLICK_W / HEAD_W:.6f})")
    print(f"    avg prediction = {q2['avg_prediction']:.6f}")
    print(f"    verdict        = {q2['verdict']}")
    print(f"    {q2['verdict_text']}")
    check("labels complete -> bounds collapse to weighted CTR 2/24",
          q2["num_pending"] == 0
          and abs(q2["actual_ctr_point"] - LATE_CLICK_W / HEAD_W) < 1e-12)
    check("LATE LABELS FLIP THE CONCLUSION -> confirmed overestimation",
          q2["confirmed_overestimation"] is True
          and q2["verdict"] == "confirmed_overestimation"
          and q2["prediction_minus_upper"] > 0.7)

    # 7) Correction batch changes a label and the point estimate --------------
    print("\n[7] Correction batch EVAL-CORRECT-03 — CAL-LATE-3: 0 -> 1")
    corr = {"evaluation_id": "EVAL-CORRECT-03",
            "labels": [{"exposure_id": "CAL-LATE-3", "label": 1}]}
    status, re_corr = call(base, "POST", "/calibration/labels", corr)
    print(f"    -> HTTP {status} reported={re_corr.get('reported')} "
          f"corrected={re_corr.get('corrected')}")
    check("correction accepted and classified",
          status == 200 and re_corr.get("corrected") == ["CAL-LATE-3"]
          and re_corr.get("reported") == [])

    q3 = headline_query()
    print(f"    weighted CTR after correction = {q3['actual_ctr_point']:.6f} "
          f"(target {CORRECTED_CLICK_W / HEAD_W:.6f})")
    print(f"    avg prediction = {q3['avg_prediction']:.6f}, margin = "
          f"{q3['prediction_minus_upper']:.6f}, confirmed={q3['confirmed_overestimation']}")
    check("correction moves weighted CTR to 7/24",
          abs(q3["actual_ctr_point"] - CORRECTED_CLICK_W / HEAD_W) < 1e-12)
    check("overestimation remains confirmed after correction",
          q3["confirmed_overestimation"] is True)

    recs = {r["exposure_id"]: r for r in call(base, "GET", "/calibration/records")[1]["records"]}
    l3_events = recs["CAL-LATE-3"]["label_events"]
    check("correction audit trail keeps report + correction events",
          [e["kind"] for e in l3_events] == ["report", "correction"]
          and l3_events[-1]["previous_label"] == 0
          and l3_events[-1]["evaluation_id"] == "EVAL-CORRECT-03",
          f"events={[(e['kind'], e['evaluation_id']) for e in l3_events]}")

    # 8) Training moves the live model; calibration bins stay frozen ---------
    print("\n[8] Train one step -> live predictions move, calibration summary does not")
    train_samples = [
        {"product_id": recs[eid]["product_id"], "query": recs[eid]["query"],
         "label": (recs[eid]["label"] if recs[eid]["label"] is not None else 0)}
        for eid in [s["eid"] for s in SPEC]
    ]
    status, step1 = call(base, "POST", "/train/step", {
        "shards": [train_samples], "lr": 0.5, "clip_threshold": 10.0,
        "max_staged_rows": 3})
    check("training step commits (step 0 -> 1)",
          status == 200 and step1.get("committed") is True and step1.get("step") == 1,
          f"step={step1.get('step')}")

    ea_rec = records["CAL-EARLY-A"]
    status, pred_now = call(base, "POST", "/predict", {"samples": [{
        "product_id": ea_rec["product_id"], "query": ea_rec["query"], "label": 0}]})
    p_live_after_train = pred_now["probabilities"][0]
    print(f"    CAL-EARLY-A frozen p = {ea_rec['predicted_probability']:.12f}; "
          f"current /predict at step {pred_now.get('step')} = {p_live_after_train:.12f}")
    check("live model probability moved after training",
          pred_now.get("step") == 1 and p_live_after_train != ea_rec["predicted_probability"])

    q_after_train = headline_query()
    check("calibration headline summary unchanged by training", q_after_train == q3,
          f"avg {q_after_train['avg_prediction']:.12f} vs {q3['avg_prediction']:.12f}")
    status, edge_after_train = call(base, "POST", "/calibration/query",
                                    {"low": p_low, "high": p_high})
    check("boundary membership unchanged by training",
          ids(edge_after_train) == eids_half)

    # 9) Model reset -> re-check; ledger and frozen bins survive ------------
    print("\n[9] POST /state/reset -> re-run the same calibration queries")
    status, reset2 = call(base, "POST", "/state/reset",
                          {"seed": SEED, "n_products": N_PRODUCTS, "dim": DIM, "scale": 0.5})
    check("model reset again to step 0", status == 200 and reset2.get("step") == 0)

    q_after_reset = headline_query()
    check("headline summary identical after model reset", q_after_reset == q3)
    status, edge_after_reset = call(base, "POST", "/calibration/query",
                                    {"low": p_low, "high": p_high})
    check("boundary membership identical after model reset",
          ids(edge_after_reset) == eids_half)

    status, records_after = call(base, "GET", "/calibration/records")
    recs_after = {r["exposure_id"]: r for r in records_after["records"]}
    check("all 9 calibration records survive model reset",
          records_after["count"] == 9 and set(recs_after) == {s["eid"] for s in SPEC})
    check("corrected label survives model reset",
          recs_after["CAL-LATE-3"]["label"] == 1
          and recs_after["CAL-LATE-3"]["label_evaluation_id"] == "EVAL-CORRECT-03")
    check("recorded step numbers remain historical (all 0)",
          all(r["step_recorded"] == 0 for r in recs_after.values()))

    status, pred_reset = call(base, "POST", "/predict", {"samples": [{
        "product_id": ea_rec["product_id"], "query": ea_rec["query"], "label": 0}]})
    p_live_after_reset = pred_reset["probabilities"][0]
    print(f"    after reset, current /predict for CAL-EARLY-A = {p_live_after_reset:.12f} "
          f"(frozen {ea_rec['predicted_probability']:.12f})")
    check("reset restores the record-time preset prediction",
          pred_reset.get("step") == 0
          and abs(p_live_after_reset - ea_rec["predicted_probability"]) < 1e-12)

    status, state_cal = call(base, "GET", "/calibration/state")
    print(f"    calibration ledger: {state_cal['num_exposures']} exposures, "
          f"{state_cal['num_labeled']} labeled, {state_cal['num_pending']} pending, "
          f"{state_cal['num_label_batches']} accepted label batches")

    # Summary ----------------------------------------------------------------
    print("\n" + "=" * 80)
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    total = len(CHECKS)
    print(f"Calibration demo checks: {passed}/{total} passed")
    if getattr(check, "failed", False):
        print("CALIBRATION DEMO RESULT: FAILURE")
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  - FAILED: {name} ({detail})")
        return 1
    print("CALIBRATION DEMO RESULT: ALL CHECKS PASSED")
    print("Key evidence:")
    print("  * [low, high) keeps the lower edge and drops the upper edge; high=1 closes top;")
    print("  * bad label batches (duplicate / unknown) are rejected with zero mutation;")
    print(f"  * before late labels: upper bound 1 -> not confirmed; after EVAL-LATE-02: "
          f"weighted CTR {LATE_CLICK_W / HEAD_W:.4f} vs avg prediction "
          f"{HEAD_PRED_NUM / HEAD_W:.4f} -> confirmed overestimation;")
    print(f"  * correction moves CTR to {CORRECTED_CLICK_W / HEAD_W:.4f}; verdict holds;")
    print("  * training changes live /predict but not calibration bins; /state/reset leaves")
    print("    the ledger, frozen probabilities, labels and summary identical.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
