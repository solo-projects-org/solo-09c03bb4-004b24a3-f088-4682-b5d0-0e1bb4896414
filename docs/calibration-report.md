# 校准核对 API 交付报告（CTR 模型高估核查）

日期：2026-12-08　分支：`main`（工作区交付，未自动提交）

## 1. 任务与结论

点击回报尚未到齐，搜索组需要先判断**模型是否高估点击率**。本次在既有
「商品搜索 CTR 分片梯度单步训练 API」（FastAPI + CPU PyTorch float64）上新增一套
独立的**校准核对（calibration audit）**能力，完整满足：

1. `POST /calibration/records` 接收 `曝光 ID / 商品 ID / 查询向量 / 入样概率 π`，
   服务端用**当前已提交模型**计算点击概率，并把**当时步号 `step` 与预测概率 `p` 冻结**在记录里；
2. `POST /calibration/labels` 凭**评估号 `evaluation_id`** 批量补报/更正 `0/1` 标签；
   批内出现**未知曝光**或**批内重号**时**整批退回**（HTTP 400，零改动）；
3. `POST /calibration/query`（另有 GET 与 `/calibration/check`、`/calibration/summary` 别名）
   可自选概率区间，语义为**左闭右开 `[low, high)`**；**末端 `high == 1` 时上端闭区间**（含 `p == 1`）；
4. 训练（`/train/step`）与模型重置（`/state/reset`）后，区间划分**始终使用记录时冻结的预测**，
   校准账本与模型状态完全解耦；
5. 全部汇总按**入样概率倒数 `w = 1/π` 加权**，返回区间加权平均预测 `p̄`，以及实际点击率在
   待回报标签「取 0 / 取 1」两种极端下的**可达上下限** `[ctr_lo, ctr_hi]`；
6. **仅当 `p̄ > ctr_hi`（严格大于上限）**才报 `confirmed_overestimation=true`；区间无曝光时返回
   `empty=true` 的空报告，不做判定；
7. Docker Compose 新增 `calibration-demo` 一次性演示服务；附 Python 断言演示与 curl 走查，
   覆盖**区间边界、迟到标签改变结论、重置后复查**三个指定桥段；
8. 交付前完成改动核对、全量测试与关键请求真机试跑（见第 5 节）。

**实测结论（演示场景）**：同一 `[0.6, 1]` 区间 7 条曝光、权重和 24，冻结加权平均预测
`p̄ = 0.8270833333`；标签全缺时上限为 1，不能确认；早到 2 条零标签后上限 `22/24 = 0.9167`
仍高于 `p̄`；迟到评估批次补齐标签（仅 1 条权重 2 的点击）后加权 CTR = `2/24 = 0.0833`，
结论翻转为**已确认高估**（余量 +0.7438）；随后一条更正把 CTR 移到 `7/24 = 0.2917`，结论保持。
训练一步后实时 `/predict` 对同一请求从 `0.8` 变为 `0.000488`，而校准汇总逐字段不变；
`/state/reset` 后汇总与重置前**深相等**。

---

## 2. 改动清单

| 文件 | 类型 | 说明 |
|------|------|------|
| `app/calibration.py` | 新增（535 行） | 校准领域层：`CalibrationRecord`/`LabelEvent` 数据类、`CalibrationStore` 线程安全账本、区间判定纯函数、IPW 上下限聚合、错误类型 |
| `app/models.py` | 修改 | 新增 `CalibrationRecordIn`、`LabelItemIn`、`LabelBatchIn`、`CalibrationQueryIn` 四个 Pydantic schema 与 snake/camel/短名/中文别名、ID 归一化、区间顺序校验 |
| `app/main.py` | 修改 | 新增 8 条校准路由（含别名/GET）、`_score_one()` float64 打分助手、错误→HTTP 状态映射、根端点清单与契约说明 |
| `tests/test_calibration.py` | 新增（589 行，24 个测试项） | 记录冻结/重复/校验、原子批处理、边界语义、IPW 手算值、严格判定、空区间、迟到标签翻转+更正全链路、训练/重置存活、OpenAPI 清单 |
| `demo/demo_calibration.py` | 新增（449 行） | 纯标准库端到端演示，**52 项断言**，可在宿主机或 Compose demo 容器运行 |
| `examples/calibration_walkthrough.sh` | 新增（可执行） | curl 走查脚本，动态取记录回传的精确边界值，末尾自动比对重置前后汇总 |
| `docker-compose.yml` | 修改 | 新增 `calibration-demo` profile 一次性服务（同镜像、`BASE_URL=http://api:8000`、等待 api healthcheck） |
| `docs/calibration-demo-output.txt` | 新增 | 对最终代码的真机演示完整输出（52/52） |
| `docs/calibration-curl-output.txt` | 新增 | curl 走查真机完整输出（退出码 0，重置比对 True） |
| `docs/pytest-output.txt` | 更新 | 全量 `pytest -q` 输出：**61 passed**（原 37 + 新 24） |
| `docs/calibration-report.md` | 新增 | 本报告 |

未改动 `app/engine.py`、`app/state.py`、既有训练/预测路由的行为；既有 37 项测试与
`demo/demo_api.py`（23/23）、`scripts/check_equivalence.py`（8/8）全部保持通过。

---

## 3. API 契约

所有请求/响应为 JSON；概率与权重为 double（预测本身来自服务端 float64 模型的 sigmoid）。
交互式文档：`http://localhost:8000/docs`（tag：`calibration`）。

### 3.1 记录曝光 `POST /calibration/records`（别名 `POST /calibration/record`）

请求：

```json
{
  "exposure_id": "EXP-001",          // 字符串/数字均可，归一化为字符串，全局唯一
  "product_id": 0,                   // 必须在当前模型 [0, n_products) 内
  "query": [0.5574, 0.2606, 0.4173, -0.1972],
  "sampling_probability": 0.5       // 入样概率 π ∈ (0,1]；权重 w=1/π=2
}
```

服务端在 `state.lock` 内一次性读取 `state.step` 与当前商品矩阵并打分
（`z = P[pid]·q`，`p = σ(z)`，float64），随后写入独立账本。响应关键字段：

```json
{
  "ok": true, "recorded": true,
  "record": {
    "exposure_id": "EXP-001", "product_id": 0,
    "sampling_probability": 0.5, "weight": 2.0,
    "step_recorded": 0, "logit_recorded": 0.0, "predicted_probability": 0.5,
    "label": null, "label_status": "pending", "label_evaluation_id": null,
    "label_events": [], "query": [ ... ]
  }
}
```

错误：重复 `exposure_id` → **409** `reason=duplicate_exposure`；商品越界/维度不符/非有限查询
→ **400** `{ok:false,error:{type,message}}`；`π∉(0,1]`、缺字段、`label` 非法等 schema 问题
→ **422**（不触碰账本）。别名兼容 `exposureId/productId/queryVector/pi/入样概率/曝光ID/商品ID/查询向量` 等。

### 3.2 批量补报/更正标签 `POST /calibration/labels`

```json
{
  "evaluation_id": "EVAL-20261208-LATE-01",   // 评估号（字符串/数字均可；兼容 eval_id/评估号…）
  "labels": [
    {"exposure_id": "EXP-001", "label": 0},
    {"exposure_id": "EXP-002", "label": 1}
  ]
}
```

**原子性**：在账本锁内先完成全部校验——批内归一化后重号收集为 `duplicate_exposure_ids`，
不存在的曝光收集为 `unknown_exposure_ids`；任一非空即抛 `LabelBatchRejected` → **HTTP 400**，
错误体含 `reason=label_batch_rejected`、两类 ID 清单与 `evaluation_id`，且**不写入任何标签**
（有测试证明同批中合法条目也保持 pending、批次审计不增加）。校验通过后才逐条提交：
首次标签记 `kind=report`；与旧值不同记 `kind=correction`（并保留 `previous_label` 与评估号事件链）；
重复同值记 `repeat_same`。成功响应：

```json
{"ok": true, "accepted": true, "evaluation_id": "EVAL-...", "batch_size": 2,
 "reported": ["EXP-001", "EXP-002"], "corrected": [], "unchanged": [], "event_seq_total": 2}
```

`label` 仅接受 `0/1`（否则 422）；空批次/缺评估号 → 422。同一曝光可被多个评估号反复更正，
`GET /calibration/records` 与每条记录的 `label_events` 保留完整审计链。

### 3.3 区间校准核对 `POST /calibration/query`
（别名 `POST /calibration/summary`、`POST /calibration/check`；
GET 同款：`GET /calibration/summary|query|check?low=&high=&include_records=`）

```json
{ "low": 0.4, "high": 0.8, "include_records": true }
```

- 省略 `low/high` 默认 `0/1`；约束 `0 ≤ low ≤ high ≤ 1`（违反 → 422）。
- 区间成员判定（对**冻结的** `predicted_probability` 做精确 double 比较）：

  ```
  p ∈ [low, high)  当且仅当  p >= low  且 ( p < high  或  high == 1.0 )
  ```

  即下界恒闭；上界通常开，**仅当用户给的末端恰好是 `1` 时上界闭**（`[low,1]`，含 `p==1`）。
  因此 `[1,1]` 能选中 `p` 恰好为 1 的记录，而 `[0,0]` 按 `[a,a)` 为空。

- 加权公式（`w_i = 1/π_i`，`W = Σ_{i∈区间} w_i`，求和用 `math.fsum`）：

  ```
  p̄        = Σ w_i · p_i / W                         # 区间平均预测（IPW）
  ctr_lo   = Σ_{label_i=1} w_i / W                    # 待回报标签一律按 0
  ctr_hi   = (Σ_{label_i=1} w_i + Σ_{pending} w_i)/W   # 待回报标签一律按 1
  ctr_point= ctr_lo  当区间内无 pending（标签到齐时上下限重合），否则 null
  confirmed_overestimation = (n>0) 且 (p̄ > ctr_hi)     # 严格大于；相等不确认
  ```

- 非空响应（节选）：

  ```json
  {
    "ok": true, "empty": false,
    "verdict": "confirmed_overestimation",
    "verdict_text": "加权平均预测 0.827083 严格高于实际点击率可达上界 0.083333 …",
    "confirmed_overestimation": true,
    "interval": {"low": 0.6, "high": 1.0, "lower_inclusive": true,
                 "upper_inclusive": true, "endpoint_one_inclusive": true,
                 "selector": "[0.6, 1]",
                 "convention": "left-closed right-open; when high == 1 the upper end is inclusive"},
    "weighting": "inverse_sampling_probability w=1/sampling_probability",
    "num_exposures": 7, "num_labeled": 5, "num_pending": 2,
    "weight_total": 24.0,
    "avg_prediction": 0.8270833333333333,
    "actual_ctr_lower": 0.08333333333333333,
    "actual_ctr_upper": 0.2916666666666667,
    "actual_ctr_point": null,
    "prediction_minus_upper": 0.5354166666666666,
    "items": [ {"exposure_id": "...", "predicted_probability": 0.8, "weight": 1.0,
                "label": 0, "label_status": "labeled",
                "weighted_prediction": 0.8, "weighted_click": 0.0} ]
  }
  ```

  `verdict` 取值：`empty`（区间无曝光）、`confirmed_overestimation`、`not_confirmed`；
  `verdict_text` 为中文可读结论。

- **无曝光报空**：HTTP 200，`empty=true, verdict="empty", confirmed_overestimation=false`，
  计数为 0，`avg_prediction/actual_ctr_lower/actual_ctr_upper/...` 均为 `null`，`items=[]`。

### 3.4 辅助端点

- `GET /calibration/records?include_query=true`：全部冻结记录及标签事件链；
- `GET /calibration/state`：曝光/已标/待标计数与已接受标签批次审计；
- `POST /calibration/reset`：**仅清空校准账本**（演示/测试隔离用），响应回带 `model_step`
  证明模型未受影响。注意它与 `POST /state/reset`（重置模型矩阵与步号）是两个独立操作。

---

## 4. 关键设计与语义核对

- **预测在记录时冻结**：记录路由在 `state.lock` 内取 `(state.step, state.products)` 完成打分，
  释放锁后才写校准账本；之后训练提交替换 `state.products`、模型重置重建矩阵，都不会回写记录。
  校准查询只读取记录里的 `predicted_probability`。演示第 8/9 节与
  `test_calibration_survives_training_and_model_reset` 对此做了深相等断言。
- **账本与模型状态分属两个单例、两把锁**：`CalibrationStore`（`app/calibration.py`）不 import
  `state`，模型重置路由也不感知校准账本，因此「重置后仍按记录预测分区」是结构性保证而非约定。
- **整批原子**：校验全部通过前不触碰任何记录；重复判定按归一化 ID；错误体同时回带两类问题 ID，
  便于调用方定位。
- **边界用精确 double 比较**，不做容差：区间端点就是用户传入的 double；演示中边界标本的端点
  直接取自记录响应回传的同一 double（JSON 往返逐位一致），从而精确验证 `p==low` 入、`p==high` 出；
  单测另用构造记录确定性覆盖 `0.4/0.8/1.0/0.0` 各边缘。
- **IPW 与可达界**：入样概率倒数加权同时用于平均预测与 CTR；待回报标签的不确定性只体现在
  `ctr_lo/ctr_hi` 两个端点，不臆造点估计；只要 `p̄` 连「所有待回报都点击」的最有利上界都超过，
  即使标签未齐也能确认高估（单测 `test_pending_labels_produce_reachable_bounds` 覆盖）。
- **严格判定**：`p̄ == ctr_hi` 时不确认（单测构造 `p_i=y_i` 的完全校准场景断言
  `confirmed=false`），符合「仅当平均预测高于上限」。
- **别名与中文契约**延续项目既有风格：字段级 `AliasChoices` 覆盖 camelCase/短名/中文；
  路由级提供 `/record`、`/check`、`/summary` 与 GET 变体；`exposure_id/evaluation_id`
  接受数字或字符串并归一化。
- **并发**：路由为同步函数（FastAPI 线程池执行），账本与模型各有 `RLock`；记录路由不嵌套两把锁
  （模型打分在 `state.lock` 内完成、写账本在锁外），无死锁路径。

---

## 5. 实测结果（2026-12-08，本沙箱真实试跑）

### 5.1 环境与依赖

沙箱无 `docker`/`docker compose` CLI、无 daemon、当前用户非 root（与上一交付说明一致），
系统 Python 3.11.2 无 pip。已用 `get-pip.py --user --break-system-packages` 引导 pip，
并按 `Dockerfile`/`requirements*.txt` 的**完全相同版本**把依赖装进独立目录 `/tmp/calib-pylibs`：
`torch 2.5.1+cpu`（来自 `download.pytorch.org/whl/cpu`）、`fastapi 0.115.6`、
`uvicorn[standard] 0.34.0`、`pydantic 2.10.4`、`httpx 0.28.1`、`pytest 8.3.4`、`PyYAML 6.0.2`。
随后以与镜像 `CMD` 相同的命令
`python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1` 启动真机服务完成 HTTP 试跑。

### 5.2 自动化测试

- `PYTHONPATH=/tmp/calib-pylibs python3 -m pytest -q` → **61 passed**（原 37 项全部保留 +
  新增校准 24 个测试项，含 1 组 3 参数化），记录：`docs/pytest-output.txt`。
- `python3 -m compileall -q app demo tests scripts` → 通过。
- 回归：`python3 demo/demo_api.py` 对修改后的服务 → **23/23 PASS，退出码 0**；
  `PYTHONPATH=... python3 scripts/check_equivalence.py` → **8/8 场景全部 PASS**
  （`|Δnorm| ≤ 2.78e-17`、`max|ΔP| ≤ 2.78e-17`）。

### 5.3 校准端到端演示（`demo/demo_calibration.py`，对运行中的 uvicorn）

**52/52 项检查全部通过，退出码 0**，完整记录：`docs/calibration-demo-output.txt`。关键实测：

| 环节 | 实测 |
|------|------|
| 9 条记录冻结 | 步号均 `0`；目标 p 与服务端冻结值误差 ≤ `1.11e-16`；`CAL-EDGE-ONE`（z=100）冻结 `p=1.0` |
| 重复记录 | 第二次 `POST /calibration/records` → HTTP 409 `duplicate_exposure` |
| 边界 `[p_low=0.20000000000000004, p_high=0.4)` | 恰好选中 `CAL-EDGE-LOW`；上缘 `CAL-EDGE-HIGH(p=0.4)` 被排除 |
| 上端为 1 | `[0.2…, 1]` 含 `CAL-EDGE-HIGH` 与 `CAL-EDGE-ONE`，`upper_inclusive=true`；`[1,1]` 仅选中 `CAL-EDGE-ONE`，selector `[1, 1]` |
| 头条区间 `[0.6,1]` 初始 | 7 条全 pending；`p̄=0.827083333333`（=19.85/24）；界 `[0,1]`；`confirmed=false` |
| 坏批（批内重号） | HTTP 400，`duplicate_exposure_ids=['CAL-LATE-1']` |
| 坏批（未知曝光） | HTTP 400，`unknown_exposure_ids=['CAL-GHOST-999']`；两次拒绝后仍 7 pending |
| 早到批 `EVAL-EARLY-01`（EA/EB=0，w 各 1） | 接受；上界 `22/24=0.916667` > `0.827083`，仍不确认 |
| 迟到批 `EVAL-LATE-02`（5 条，L4=1） | 接受 5 条 report；标签到齐 CTR=`2/24=0.083333`；**结论翻转为 confirmed**，余量 `+0.743750` |
| 更正批 `EVAL-CORRECT-03`（L3 0→1，w=5） | `corrected=['CAL-LATE-3']`，事件链 `report(EVAL-LATE-02)→correction(EVAL-CORRECT-03)`；CTR=`7/24=0.291667`，余量 `0.535417`，仍确认 |
| 训练一步（9 样本，lr=0.5，clip=10，K=3） | step `0→1`；`CAL-EARLY-A` 实时 `/predict` 由冻结 `0.8` 变为 `0.000488395505` |
| 训练后复查 | 头条汇总与更正后响应**整包深相等**；边界成员不变 |
| `/state/reset` 后复查 | step 回 0；头条汇总再次与重置前深相等；9 条记录与更正标签均在；历史 `step_recorded` 仍为 0；EA 实时预测回到 `0.8`（与冻结值逐位一致） |
| 账本终态 | 9 曝光 / 7 已标 / 2 待标 / 3 个已接受标签批次 |

### 5.4 curl 走查（`examples/calibration_walkthrough.sh`）

退出码 0，完整记录：`docs/calibration-curl-output.txt`（234 行）。3 条 CURL 记录
（`CURL-E1 p=0.5 π=0.5 w=2`、`CURL-E2 p=0.8 π=0.25 w=4`、`CURL-E3 p=1.0 π=1 w=1`）：

- 动态边界 `[0.5, 0.8)` → `members: ['CURL-E1']`；`[1,1]` → `['CURL-E3']`；
- 标签前全区间 `p̄=0.7428571428571429`（=5.2/7），界 `[0,1]`，`confirmed=False`；
- 两个坏批均 `HTTP_STATUS=400` 且错误体含原因/ID 清单；
- 评估号 `CURL-EVAL-001` 补报三条全 0 标签后，加权 CTR=`0`，`confirmed=True`，余量 `0.742857`；
- 模型重置后比对脚本输出 `SUMMARY IDENTICAL ACROSS MODEL RESET: True`（脚本内对 7 个关键字段逐一相等校验，不等则退出 1）。

### 5.5 服务端健康

终版服务日志（`/tmp/calib-uvicorn-final.log` 及试跑日志）无 500、无 traceback；
累计请求状态码仅 `200` 与**有意触发**的 `400`（校准坏批/旧演示回滚）、`409`（重复记录）。
`/openapi.json` 列出全部 8 个校准路径条目（含三种查询别名与 GET/POST 双方法）。
`docker-compose.yml` 通过 PyYAML 解析，`api / demo / calibration-demo` 三服务、profile、
端口、healthcheck、`depends_on: service_healthy` 结构核对无误。

---

## 6. 复现方式

### 方式 A：Docker Compose（题目要求的交付启动方式；需在有 Docker 的环境执行）

```bash
docker compose up -d --build
curl -s http://localhost:8000/health

# 校准 API 端到端演示（容器内经服务名访问 api，自动等待 healthcheck）
docker compose --profile calibration-demo run --rm calibration-demo

# 原训练 API 演示（回归）
docker compose --profile demo run --rm demo

# curl 走查（宿主机）
bash examples/calibration_walkthrough.sh http://localhost:8000

docker compose down
```

镜像 `Dockerfile` 已 `COPY demo /app/demo`（新脚本随目录进入镜像），无需改 Dockerfile；
`calibration-demo` 与 `api` 共用 `ctr-sharded-training:1.0.0` 镜像。

### 方式 B：本机直接运行（本沙箱即用此方式完成全部实测）

```bash
python3 -m pip install --target /tmp/calib-pylibs \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.5.1+cpu
python3 -m pip install --target /tmp/calib-pylibs \
  fastapi==0.115.6 "uvicorn[standard]==0.34.0" pydantic==2.10.4 \
  httpx==0.28.1 pytest==8.3.4 pyyaml==6.0.2
PYTHONPATH=/tmp/calib-pylibs python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开终端：
python3 demo/demo_calibration.py
bash examples/calibration_walkthrough.sh
PYTHONPATH=/tmp/calib-pylibs python3 -m pytest -q
```

---

## 7. 余项与限制（如实说明）

1. **Docker Compose 未在本构建沙箱实际执行**：环境无 `docker`/`docker compose`、无 daemon、
   无 root/sudo，无法在此构建镜像或 `compose up`。已用与 `Dockerfile` 相同的固定版本/索引在
   独立目录装好依赖，并以镜像 `CMD` 同款 uvicorn 命令完成全部 HTTP 试跑；`docker-compose.yml`
   通过 YAML 解析与结构核对，Dockerfile 的两条 pip 安装命令所指版本均已在本机成功安装。
   建议交付环境执行第 6 节方式 A 的两条命令，预期校准演示 `52/52`、curl 脚本退出 0。
2. **校准账本为单进程内存态**（与既有模型状态「单 worker + 进程内锁」定位一致，Compose 只起一个
   api 副本）：进程重启会丢失记录与标签。`CalibrationStore` 已把数据结构与聚合逻辑隔离在
   `app/calibration.py`，未来多副本/持久化只需把该类的 dict/列表换成 SQLite/数据库并保持锁与
   原子批处理语义，路由无需改。
3. 服务未加鉴权、限流与 HTTPS，面向本机/内网评测；生产化需补网关与认证（与既有服务相同限制）。
4. 演示中为构造精确概率而用 `q ∥ P[pid]` 反解查询向量（纯标准库按 `/state` 回传矩阵计算）；
   边界的**精确等值**断言使用记录响应回传的同一 double 作为端点，语义本身的确定性由
   `tests/test_calibration.py` 中构造记录的边界用例保证。默认预置矩阵数值由固定 seed +
   torch CPU Generator 决定，跨大版本 torch 若 RNG 变化数值会不同；复现请先 `GET /state` 取矩阵。
5. 按协作约定未自动创建 git commit；本次全部新增/修改均在工作区（`git status` 可见）。
   另：本工作区在任务开始时即存在「索引中原始文件为 staged-deletion、工作区文件为未跟踪」的
   归档状态（`cd4684c initial: platform archive`），本次改动直接落在工作区文件中，未改变该索引状态。
6. 字段别名按题目中文措辞与项目惯例补齐（`曝光ID/商品ID/查询向量/入样概率/评估号/标签` 等）；
   若验收契约使用其他字段名或路径，在 `app/models.py` 的 `AliasChoices` 与 `app/main.py`
   路由装饰器中增补即可，核心聚合与原子逻辑不受影响。
