#!/usr/bin/env bash
# Minimal curl walkthrough of the calibration-audit API against a running server.
# Demonstrates, in order:
#   1. recording exposures (server freezes step + click probability);
#   2. half-open interval boundaries [low, high) and the high == 1 closure;
#   3. atomic rejection of a label batch with an in-batch duplicate / unknown id;
#   4. late labels under an evaluation number flipping the verdict to
#      confirmed_overestimation (IPW w = 1/pi);
#   5. re-query after POST /state/reset: the recorded-prediction bins are unchanged.
#
# Usage: ./examples/calibration_walkthrough.sh [BASE_URL]
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"
PY=python3
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

pretty() { "$PY" -m json.tool; }

# Build a query vector q parallel to product row pid so that P[pid].q == z.
# Uses only the live /state matrix + stdlib math; no project deps required.
q_for_z() {  # $1=pid  $2=z (logit)
  curl -s "$BASE/state" | "$PY" -c '
import sys, json
pid = int(sys.argv[1]); z = float(sys.argv[2])
p = json.load(sys.stdin)["products"][pid]
n2 = sum(x * x for x in p)
print(json.dumps([x * z / n2 for x in p]))
' "$1" "$2"
}

post_json() {  # $1=path  $2=json body  -> prints response body, sets HTTP_CODE
  HTTP_CODE=$(curl -s -o "$TMP_DIR/body.json" -w '%{http_code}' \
    -X POST "$BASE$1" -H 'Content-Type: application/json' -d "$2")
  cat "$TMP_DIR/body.json"
}

echo "== health =="
curl -s "$BASE/health"; echo

echo; echo "== clear calibration ledger (demo hygiene) + reset model to seed 20261208 =="
post_json "/calibration/reset" '{}' | pretty
post_json "/state/reset" '{"seed":20261208,"n_products":6,"dim":4,"scale":0.5}' \
  | "$PY" -c 'import sys,json; b=json.load(sys.stdin); print("model reset: step =", b["step"], "products =", len(b["products"]))'

echo; echo "== record CURL-E1: pid0, target p=0.50 (z=0), pi=0.5 -> weight 2 =="
Q_E1=$(q_for_z 0 0)
RESP_E1=$(post_json "/calibration/records" \
  "{\"exposure_id\":\"CURL-E1\",\"product_id\":0,\"query\":$Q_E1,\"sampling_probability\":0.5}")
echo "$RESP_E1" | pretty
P_E1=$(echo "$RESP_E1" | "$PY" -c 'import sys,json; print(json.load(sys.stdin)["record"]["predicted_probability"])')

echo; echo "== record CURL-E2: pid1, target p=0.80 (z=logit(0.8)), pi=0.25 -> weight 4 =="
Q_E2=$(q_for_z 1 1.3862943611198906)
RESP_E2=$(post_json "/calibration/records" \
  "{\"exposure_id\":\"CURL-E2\",\"product_id\":1,\"query\":$Q_E2,\"sampling_probability\":0.25}")
echo "$RESP_E2" | pretty
P_E2=$(echo "$RESP_E2" | "$PY" -c 'import sys,json; print(json.load(sys.stdin)["record"]["predicted_probability"])')

echo; echo "== record CURL-E3: pid0, z=100 -> sigmoid rounds to p=1.0, pi=1 -> weight 1 =="
Q_E3=$(q_for_z 0 100)
post_json "/calibration/records" \
  "{\"exposure_id\":\"CURL-E3\",\"product_id\":0,\"query\":$Q_E3,\"sampling_probability\":1.0}" | pretty

echo; echo "== boundary query [$P_E1, $P_E2): lower edge included, upper edge excluded =="
post_json "/calibration/query" "{\"low\":$P_E1,\"high\":$P_E2}" \
  | "$PY" -c 'import sys,json; b=json.load(sys.stdin); print("selector:", b["interval"]["selector"]); print("members:", [i["exposure_id"] for i in b["items"]])'

echo; echo "== endpoint-1 rule: [1, 1] includes the p == 1 record CURL-E3 =="
post_json "/calibration/query" '{"low":1.0,"high":1.0}' \
  | "$PY" -c 'import sys,json; b=json.load(sys.stdin); print("selector:", b["interval"]["selector"], "upper_inclusive:", b["interval"]["upper_inclusive"]); print("members:", [i["exposure_id"] for i in b["items"]])'

echo; echo "== full range BEFORE labels: all pending -> CTR bounds [0, 1], not confirmed =="
post_json "/calibration/query" '{}' | tee "$TMP_DIR/q_before.json" \
  | "$PY" -c 'import sys,json; b=json.load(sys.stdin); print("n:",b["num_exposures"],"pending:",b["num_pending"]); print("avg_prediction:",b["avg_prediction"]); print("ctr bounds:",b["actual_ctr_lower"],b["actual_ctr_upper"]); print("confirmed:",b["confirmed_overestimation"],b["verdict"])'

echo; echo "== rejected batch #1: in-batch duplicate CURL-E1 -> HTTP 400, whole batch back =="
post_json "/calibration/labels" \
  '{"evaluation_id":"CURL-EVAL-BAD-DUP","labels":[{"exposure_id":"CURL-E1","label":0},{"exposure_id":"CURL-E1","label":1}]}' \
  > "$TMP_DIR/bad1.json"
echo "HTTP_STATUS=$HTTP_CODE"; pretty < "$TMP_DIR/bad1.json"

echo; echo "== rejected batch #2: unknown exposure -> HTTP 400, the valid sibling is not applied =="
post_json "/calibration/labels" \
  '{"evaluation_id":"CURL-EVAL-BAD-UNKNOWN","labels":[{"exposure_id":"CURL-GHOST","label":0},{"exposure_id":"CURL-E2","label":0}]}' \
  > "$TMP_DIR/bad2.json"
echo "HTTP_STATUS=$HTTP_CODE"; pretty < "$TMP_DIR/bad2.json"

echo; echo "== late label batch by evaluation number CURL-EVAL-001: all three clicks = 0 =="
post_json "/calibration/labels" \
  '{"evaluation_id":"CURL-EVAL-001","labels":[{"exposure_id":"CURL-E1","label":0},{"exposure_id":"CURL-E2","label":0},{"exposure_id":"CURL-E3","label":0}]}' | pretty

echo; echo "== full range AFTER late labels: weighted CTR 0 < avg prediction -> confirmed overestimation =="
post_json "/calibration/query" '{}' | tee "$TMP_DIR/q_after.json" | pretty
"$PY" -c 'import json; b=json.load(open("'$TMP_DIR'/q_after.json")); print("SUMMARY n:",b["num_exposures"],"labeled:",b["num_labeled"]); print("avg_prediction:",round(b["avg_prediction"],12)); print("ctr point:",b["actual_ctr_point"]); print("confirmed:",b["confirmed_overestimation"],b["verdict"])'

echo; echo "== model reset (training/reset must not move recorded bins) =="
post_json "/state/reset" '{"seed":20261208,"n_products":6,"dim":4,"scale":0.5}' \
  | "$PY" -c 'import sys,json; b=json.load(sys.stdin); print("model reset: step =", b["step"])'
post_json "/calibration/query" '{}' > "$TMP_DIR/q_reset.json"
"$PY" -c '
import json
before = json.load(open("'$TMP_DIR'/q_after.json"))
after = json.load(open("'$TMP_DIR'/q_reset.json"))
keys = ("num_exposures","avg_prediction","actual_ctr_lower","actual_ctr_upper","actual_ctr_point","confirmed_overestimation","verdict")
same = all(before.get(k) == after.get(k) for k in keys)
print("re-check after reset:", {k: after.get(k) for k in keys})
print("SUMMARY IDENTICAL ACROSS MODEL RESET:", same)
raise SystemExit(0 if same else 1)
'
echo; echo "== done =="
