<div align="center">

# 消费信贷评分卡建模、授信前沿权衡与理由码原型

**`ai-credit-scorecard-copilot`**

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-credit-scorecard-copilot/)
[![Python](https://img.shields.io/badge/Python-3.10+-1B365D?style=flat-square)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-0D9488?style=flat-square)](src/credit/api/app.py)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-1D4ED8?style=flat-square)](compose.yaml)
[![Tests](https://img.shields.io/badge/pytest-24%20passed-059669?style=flat-square)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-clean-B4822F?style=flat-square)](pyproject.toml)

[在线静态门户](https://hajimider.github.io/ai-credit-scorecard-copilot/) · [业务评审备忘录](docs/business_review_memo.md) · [策略权衡报告](reports/credit_strategy_tradeoff_report.md) · [审批队列样例](artifacts/underwriting_review_queue_sample.csv) · [架构与实跑结果](#架构与全量实跑结果) · [本地运行](#本地运行)

</div>

---

**个人专题研究｜公开 Home Credit 7 表 5,844 万行数据｜离线单调 WOE/IV 评分卡、通过率-坏账率权衡与理由码演示原型（非真实信贷审批、未完成法规公平认证、尾部 15% 为代理切分非真实 OOT）**

## 一、业务痛点、KPI 口径与核心策略结论

面向消费信贷风控策略与授信审批团队，本项目围绕三项实际痛点展开：征信、历史申请与分期等 7 张子表存在一对多嵌套，未先收敛粒度直接关联会引发样本膨胀与违约率失真；仅以 KS/AUC 选模会忽略通过率、违约损失（LGD）、净息差（NIM）及拒贷推断盲区带来的扩量亏钱风险；拒贷与降额决策缺乏绑定冻结快照的可追溯理由码，不利于人工复核与申诉核查。

- **北极星指标（业务结果，当前以静态一年期假设模拟）**：扣除资金成本与 LGD 后的实收净利及 12 个月真实违约率（Vintage MOB12）。
- **技术代理指标（离线评估）**：`oot_proxy_test`（`N = 46,127`）评分卡 KS **`0.3810`** / AUC **`0.7568`**，LightGBM KS **`0.4052`** / AUC **`0.7740`**，冻结分箱单调性与特征/分数 PSI。

### 1. 代理 OOT 局限诊断（近零 PSI 不等于跨周期稳定）

公开 Home Credit 数据缺少绝对申请日期，代理测试集取主表尾部 15% 序列（`SK_ID_CURR >= 402541`, `N = 46,127`，坏账率 `7.9151%`，对比训练集 `8.1005%`）。实测评分卡分数 PSI 仅 **`0.000180`**（LightGBM **`0.000149`**），32 个入模特征中位 PSI **`0.000164`**（最大 `prev_credit_to_app_ratio = 0.001598`），`28/32` 特征严格单调（4 处尾部微反转，最大 `1.563 pp`）。**近零 PSI 恰恰说明尾部切分接近 i.i.d. 留出样本，只能验证防泄漏与排序一致性，不能替代跨宏观周期的真实日历 OOT 验证。**

### 2. 通过率 × 坏账率 × 静态 EV 前沿与三策略对照

在多目标敏感性基准情景（`LGD = 0.65`, `NIM = 0.10`, `Reject Mult = 1.0x`，**70% 通过率 = `32,288` 户**，评分卡截断分 **`582`**，E 档拒贷线 **`565`** 分）下：

| 策略 | 通过户数 | 截断分（PDO） | 观测坏账率 | 静态 EV 总额 | 策略对比 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 简单规则基线（`EXT_SOURCE` + 贷收比） | 32,288 | — | `4.79%` | `1,267.6M` | 基线 |
| **单调 WOE/IV 评分卡（主方案）** | 32,288 | `582` | **`4.04%`** | **`1,439.1M`** | 较规则 **`+13.5%`** |
| LightGBM 挑战者 | 32,288 | — | `3.77%` | `1,462.2M` | 较评分卡 **`+1.6%`** |

> 注：以上为一年期静态敏感性公式下的离线情景模拟，非真实会计利润；与门户第 03 页五档定档模拟（`APR_base=12%, LGD=60%, r_fund=4%`，自动批准 `73.59%`、EV `1,066.3M`）属于两套独立参数口径。

**扩量边际转负与高压拒贷推断失效复盘（`405` 格敏感性网格）**：
- **即便在 `1.0x` 基准下**，`80% → 90%` 扩量已触发边际 EV 转负：单调 WOE 评分卡 **`-25.8M`**（`1,493.2M → 1,467.4M`），LightGBM **`-20.7M`**（`1,528.8M → 1,508.2M`）。
- **施加拒贷压力（历史 70% 截断点以下样本违约率乘 `1.0x / 1.5x / 2.5x`）**：全量 `405` 格中共有 **`9` 格总 EV 转负（`NEG_TOTAL_EV`）**、**`126` 步扩量边际 EV 转负**；`Reject Mult` 从 `1.0x → 2.5x` 时（`LGD=0.65, NIM=0.10`），最优通过率在评分卡与 LightGBM 上下调 **`-10.0 pp`**（`80% → 70%`），在简单规则基线上回撤 **`-20.0 pp`**（`90% → 70%`）。
- **高压情景（`LGD=0.85, NIM=0.06, Mult=2.5x`）**：90% 通过率下三策略**全部总 EV 转负**（规则 **`-758.2M`** / 评分卡 **`-613.5M`** / LightGBM **`-468.6M`**），各策略最优通过率分别为 `scorecard_woe` **`60%`**（`521.8M`）、`lgbm_challenger` **`50%`**（`538.9M`）、`baseline_rule` **`50%`**（`293.8M`）。

### 3. 下游审批队列与策略评审交付物

| 交付物 | 内容与业务用途 |
| :--- | :--- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | 业务评审备忘录（BRD、字段字典、KPI 口径、灰度/Vintage/回滚设计稿） |
| [`reports/credit_strategy_tradeoff_report.md`](reports/credit_strategy_tradeoff_report.md) | 代理 OOT 审查、三策略前沿对照、405 格拒贷推断与失效边界全量报告 |
| [`artifacts/scorecard_frontier_sensitivity.csv`](artifacts/scorecard_frontier_sensitivity.csv) | 405 格多目标敏感性明细（含 `NEG_TOTAL_EV` / `OVER_APPROVAL` 标记） |
| [`artifacts/underwriting_review_queue_sample.csv`](artifacts/underwriting_review_queue_sample.csv) | 75 笔脱敏代理 OOT 审批队列（`APP_OOT_0001–0075`，零 PII，`25 APPROVE / 25 MANUAL_REVIEW / 25 DECLINE`，PDO `491–692` 中位 `572`，高频理由码 `RC10_EXTSOURCE2` 53 / `RC09_EXTSOURCE1` 51 / `RC11_EXTSOURCE3` 50，预留 `underwriter_verdict` / `override_flag` / `observed_12m_default_flag` / `appeal_notes` 4 个闭环字段） |

---

## 二、门户界面预览

在线交互门户直达：[**https://hajimider.github.io/ai-credit-scorecard-copilot/**](https://hajimider.github.io/ai-credit-scorecard-copilot/)

<p align="center">
  <a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">
    <img src="docs/portal_overview.png" alt="01 · 七表对账与模型总览 — 离线快照门户首页" width="100%" />
  </a>
</p>
<p align="center">
  <strong>01 · 七表对账与模型总览</strong>（点击跳转<a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">在线交互门户</a>）— 汇总全量 <strong>307,511</strong> 笔申请（坏样本 24,825、违约率 <strong>8.07%</strong>、对称键差 <strong>0</strong>）、评分卡尾部代理切分 KS <strong>0.3810</strong>、LightGBM <strong>0.4052</strong>、80 题归档评测 <strong>78/80（97.5%）</strong> 与本机 ASGI + SQLite 压测 <strong>p95 = 83.46 ms</strong>。
</p>

<table width="100%">
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_scorecard.png" alt="02 · 单调评分卡与稳定性" width="100%" style="height: auto;" />
      <p>
        <strong>02 · 单调评分卡与稳定性</strong> — <code>Score = 515.04 - 28.85 × ln(Odds)</code>（PDO 600/20、<strong>32</strong> 特征 / <strong>176</strong> 箱、最大 VIF <strong>4.28</strong>、E 档拒贷线 <strong>565</strong> 分），支持逐箱 WOE/积分查看、PSI 阈值切换及隔离年龄段观察表（<code>&lt;30</code> 岁组 PSI 0.3828、<code>&gt;=60</code> 岁组 0.2049，不入模、不定价，非公平性认证）。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_strategy.png" alt="03 · 风险定价与 Swap Set" width="100%" style="height: auto;" />
      <p>
        <strong>03 · 风险定价与 Swap Set</strong> — 一年期静态五档定价模拟（<code>APR_base = 12.0%</code>、<code>LGD = 60%</code>、<code>r_fund = 4.0%</code>，已批准组合静态 EV <strong>1,066.3M</strong>，区间 454.1M–1,683.4M）、等人数通过率曲线及 <strong>70%</strong> 主基准 <strong>Swap Set 四格表</strong>（换入减换出坏账率差值 <strong>-3.91 个百分点</strong>）。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_copilot.png" alt="04 · 拒贷理由码演示与 AI Eval" width="100%" style="height: auto;" />
      <p>
        <strong>04 · 拒贷理由码演示与 AI Eval</strong> — 5 个脱敏分箱代表值样例（如 <code>SYNTH-001</code>）、扣分差距条形图、绑定只读工具的 <code>AdverseActionNotice</code> 字段路径核对表（RFC 6901 JSON-Pointer）、本机 ASGI + SQLite 10 并发压测分布（<code>p95 = 83.46 ms / 140.09 RPS</code>）与 80 题配对评测归档结果（离线 <strong>80/80</strong> vs 在线 <strong>78/80</strong>）。
      </p>
    </td>
  </tr>
</table>

---

## 三、架构与全量实跑结果

<p align="center">
  <img src="docs/architecture_flow.png" alt="消费信贷多表评分卡与受控理由码原型流程图" width="100%" />
</p>

| 模块目录 | 负责内容 | 关键约束 |
| :--- | :--- | :--- |
| `src/credit/ingest/` | Home Credit 7 表读取、孤儿键与越界记录剔除、先聚合后左连接 | `symmetric_key_diff == 0`、`zero_fanout_verified == true` |
| `src/credit/scorecard/` | 切分管理、单调分箱（WOE/IV）、VIF 筛查、L2 逻辑回归、Platt 校准与 PDO 转换 | 校准器仅在 `val_cal` 拟合；受保护属性不入模、不定价 |
| `src/credit/models/` | LightGBM / XGBoost 挑战者训练与统一口径指标、特征及评分 PSI | 共享切分摘要 `split_digest` 与特征版本 |
| `src/credit/strategy/` | 五档静态情景定价、多目标前沿与拒贷推断网格、Swap Set 四格分析 | 同样本反事实对照，强制校验四格总数守恒 |
| `src/credit/copilot/` | 3 个只读证据工具、RFC 6901 JSON-Pointer 核对、原因码字典与敏感词拦截 | 双向敏感词检查；仅作理由码工程演示（未完成法规认证） |
| `src/credit/api/` | 本机 FastAPI 演示接口、幂等键冲突校验与 PG 18 / SQLite 审计存储 | 冲突 `409`、版本失配 `422`、审计失败 `503` |
| `src/credit/evaluation/` | 80 题配对评测（离线确定性 vs 在线 LLM）、McNemar 与分层配对 Bootstrap | 在线失败严格拒答且零离线回退 |
| `src/credit/portal/`、`scripts/build_portal.py` | 脱敏快照导出、小样本抑制（`n < 10`）与单文件 ECharts 门户编译 | 不导出申请编号、受保护属性与连接串 |

### 1. 七表零发散聚合对账（`run_id = 20261226T140512Z`）

全量 7 张业务表原始 **`58,441,149`** 行，剔除孤儿键 `17,190,068` 行及未来越界记录 `345,674` 行后保留 **`40,905,407`** 行，关联至主表 **`307,511`** 笔申请（坏样本 `24,825`，违约率 **`8.07%`**，耗时 `157.7 s`，对称键差 **`0`**）。

| 业务表 | 原始行数 | 孤儿键剔除 | 未来记录剔除 | 保留行数 | 覆盖申请数 | 关联后行数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `application_train.csv` | 307,511 | 0 | 0 | 307,511 | 307,511 | 307,511 |
| `bureau.csv` | 1,716,428 | 251,103 | 4 | 1,465,321 | 263,490 | 307,511 |
| `bureau_balance.csv` | 27,299,925 | 12,598,313 | 345,670 | 14,355,942 | 92,046 | 307,511 |
| `previous_application.csv` | 1,670,214 | 256,513 | 0 | 1,413,701 | 291,057 | 307,511 |
| `POS_CASH_balance.csv` | 10,001,358 | 1,457,983 | 0 | 8,543,375 | 289,444 | 307,511 |
| `credit_card_balance.csv` | 3,840,312 | 612,347 | 0 | 3,227,965 | 86,905 | 307,511 |
| `installments_payments.csv` | 13,605,401 | 2,013,809 | 0 | 11,591,592 | 291,643 | 307,511 |
| **合计** | **58,441,149** | **17,190,068** | **345,674** | **40,905,407** | **307,511** | **307,511** |

### 2. 三模型性能与 Swap Set 对照（`oot_proxy_test`, `N = 46,127`）

评分卡最终入模 **32** 个特征、**176** 个分箱（IV `0.0213–0.4571`，最大 VIF **`4.28`**，`C = 0.1`），PDO 刻度 `600/20`（`base_odds = 1/19`，`base_points = 585`，E 档拒贷门槛 `PD ≥ 15%` 对应 **`565`** 分）。

| 模型 | KS | ROC-AUC | Gini | PR-AUC | Brier | 评分 PSI（vs train） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **评分卡（Scorecard）** | **0.3810** | **0.7568** | **0.5136** | **0.2312** | **0.0669** | **0.000180** |
| LightGBM（挑战者） | 0.4052 | 0.7740 | 0.5479 | 0.2583 | 0.0658 | 0.000149 |
| XGBoost（挑战者） | 0.4037 | 0.7717 | 0.5435 | 0.2526 | 0.0660 | 0.000185 |

等人数 **Swap Set 对照**（评分卡 vs LightGBM）：

| 目标通过率 | 共同通过（坏账率） | 共同拒绝（坏账率） | Swap-In（仅挑战者通过） | Swap-Out（仅评分卡通过） | 换入减换出坏账率差值 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50% | 20,470（2.27%） | 20,471（14.13%） | 2,593（4.28%） | 2,593（7.06%） | **-2.78 个百分点** |
| **70%（主基准）** | **30,062（3.55%）** | **11,613（18.93%）** | **2,226（6.74%）** | **2,226（10.65%）** | **-3.91 个百分点** |
| 80% | 35,151（4.22%） | 7,476（22.75%） | 1,750（10.29%） | 1,750（16.40%） | **-6.11 个百分点** |

### 3. 受控理由码归档评测与本机进程内压测

- **80 题配对评测（已保存自测归档，`2026-12-28`）**：结果归档于 [`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)，属项目自测记录而非第三方背书。离线确定性基线 **`80/80`（100.0%）** vs 在线 LLM `deepseek-v4.1-flash-1214` **`78/80`（97.50%）**（数值零幻觉 `38/40`，敏感属性泄漏 **`0.0%`**，前置护栏直接拦截 `30` 题，多轮工具调用 `50` 题中位耗时 `3.82 s` / `p95 = 6.25 s`）。2 笔失败零回退如实记录：`STD_REJ_01`（`ONLINE_TIMEOUT`，`11.58 s > 8.0 s`）与 `BND_LIM_04`（`ONLINE_TOOL_LIMIT_EXCEEDED`）。配对检验：`diff = -2.50%`，Bootstrap 95% CI `[-6.25%, 0.00%]`，精确双侧 McNemar `p = 0.500000`。
- **本机进程内并发压测（非 PostgreSQL 18 SLA）**：通过进程内 `httpx.ASGITransport` 与内存 `SqliteAuditStore(":memory:")` 以 **10 并发**执行 **1,000 次**连续请求（[`artifacts/benchmark_report.json`](artifacts/benchmark_report.json)），均值 `70.06 ms`、`p50 = 69.35 ms`、**`p95 = 83.46 ms`**、`p99 = 109.24 ms`，吞吐 **`140.09 RPS`**，错误率 **`0.0%`**。PostgreSQL 18 仅用于 Schema 与 Compose 部署模板，未参与该压测。

---

## 四、本地运行与接口契约

```bash
# 演示模式（10,000 笔合成 7 表数据）
pip install --no-deps -e .
credit-copilot run-all --demo
python scripts/build_portal.py
credit-copilot serve --host 127.0.0.1 --port 8000

# 全量模式（Home Credit 7 张原始 CSV，只读读取 data/raw/）
credit-copilot run-all --full --raw-dir data/raw
python scripts/build_portal.py

# Docker Compose（本地 PostgreSQL 18）
docker compose up -d db
docker compose run --rm pipeline --demo
docker compose up -d api

# 质量检查
python -m ruff check .
python -m pytest -q
```

环境变量模板见 [`.env.example`](.env.example)。FastAPI 演示路由（[`src/credit/api/app.py`](src/credit/api/app.py)）：`GET /healthz`（存活与版本一致性）、`POST /v1/credit/score`（打分定档与审计落库，冲突 `409` / 缺失 `404` / 版本失配 `422`）、`POST /v1/copilot/adverse-action`（基于冻结证据输出理由码演示通知与字段路径核对表）。

## 五、方法边界与局限

- **尾部代理切分（非真实 OOT）**：公开数据不含绝对申请日，近零 PSI 仅说明尾部切分接近 i.i.d. 留出，不构成跨宏观周期时间外推证明。
- **静态离线情景 EV 与拒贷推断**：所有 EV 与 `1.0x / 1.5x / 2.5x` 乘数均基于一年期静态假设，不含获客/催收成本、回收折现与真实被拒客户还款观测，非真实商业利润。
- **未完成法规与公平认证**：理由码模板、敏感词拦截与隔离年龄段 PSI 观察表仅属工程演示；`docs/business_review_memo.md` 中灰度、Vintage 与熔断机制为设计方案，未真实上线。
- **压测与自测边界**：`83.46 ms / 140.09 RPS` 测自本机进程内 ASGI + 内存 SQLite（非 PostgreSQL 18 网络/磁盘 SLA）；`78/80` 在线评测来自项目归档自测报告，样本量较小，生产链路须以确定性规则为主并保留人工复核兜底。
