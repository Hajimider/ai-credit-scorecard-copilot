<div align="center">

# 消费信贷多表评分卡与受控拒贷归因原型

**`ai-credit-scorecard-copilot`**

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-credit-scorecard-copilot/)
[![Python](https://img.shields.io/badge/Python-3.10+-1B365D?style=flat-square)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-0D9488?style=flat-square)](src/credit/api/app.py)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-1D4ED8?style=flat-square)](compose.yaml)
[![Tests](https://img.shields.io/badge/pytest-22%20passed-059669?style=flat-square)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-clean-B4822F?style=flat-square)](pyproject.toml)

基于 Home Credit 7 张业务表构建的**离线建模 + 本机 FastAPI / PG 18 部署演示原型**：多表零发散对账、单调 WOE/IV 评分卡原型、等人数 Swap Set 对照、**拒贷理由码工程演示**与 80 题配对评测归档报告。

[在线静态门户](https://hajimider.github.io/ai-credit-scorecard-copilot/) · [架构与约束](#架构与约束) · [全量实跑结果](#全量实跑结果) · [门户界面预览](#门户界面预览) · [本地运行](#本地运行) · [接口契约](#接口契约) · [方法边界与局限](#方法边界与局限)

</div>

---

在消费信贷建模练习中，把多张业务子表直接关联到申请主表常会遇到两个工程问题：一是征信记录、历史申请和月度分期表存在一对多甚至多层嵌套关系，未先做粒度收敛就连接会导致样本行数膨胀、违约率失真；二是拒贷说明若交由通用大模型自由拼接数字或引用敏感属性，容易产生数值幻觉与不当表述。

本仓库定位为**消费信贷多表评分卡原型与受控拒贷理由码演示（离线建模 + 本机 FastAPI / PostgreSQL 18 部署模板）**，而非经监管审批的生产信贷系统。整条流程按申请编号完成 7 表先聚合后左连接与零发散对账，训练受单调约束的 WOE/IV 逻辑回归评分卡（并保留 LightGBM / XGBoost 挑战者作同口径对照），给出一年期静态离线情景定价与 Swap Set 四格对照，并提供本机 FastAPI 接口、PostgreSQL 18 DDL/Schema 迁移脚本、只读工具驱动的**拒贷理由码工程演示**以及已保存的 80 题配对评测报告。

> [!IMPORTANT]
> **范围与口径说明（详见 [`docs/architecture_spec.md`](docs/architecture_spec.md) 与文末[方法边界与局限](#方法边界与局限)）**
> - **代理压力切分（非真实 OOT）**：Home Credit 公开数据**缺少绝对申请日期**，下文所有 `oot_proxy_test` 指标均为**主表尾部 15% 申请序列代理压力切分**结果，不等同于跨宏观周期的真实时间外验证。
> - **拒贷理由码工程演示**：本项目的 `AdverseActionNotice` 与敏感属性拦截仅属于**拒贷理由码工程演示（未完成法规与公平认证）**，不构成金融监管合规结论。
> - **静态离线情景 EV**：定价模拟与 `1,066.3M` EV 为**一年期静态公式下的离线情景模拟**（无拒贷推断、获客与催收成本、回收折现），不是真实商业利润优化。
> - **本机进程内压测（非 PG 18 SLA）**：`p95 = 83.46 ms` / `140.09 RPS` 测自 **本机进程内 ASGI + 内存 SQLite 审计库 10 并发压测（非 PostgreSQL 18 网络/磁盘 SLA）**；PostgreSQL 18 仅用于数据库 Schema/Compose 部署，未参与该压测。
> - **已保存配对评测报告**：`deepseek-v4.1-flash-1214` 的 `78/80` 结果来自已归档的自测运行报告（2026-12-28 实跑保存），区别于第三方厂商独立验证。

<p align="center">
  <a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">
    <img src="docs/portal_overview.png" alt="01 · 七表对账与模型总览 — 离线快照门户首页" width="100%" />
  </a>
</p>
<p align="center">
  <strong>01 · 七表对账与模型总览</strong>（点击跳转<a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">在线交互门户</a>）— 顶部 5 张 KPI 卡汇总全量 <strong>307,511</strong> 笔申请（坏样本 24,825、违约率 <strong>8.07%</strong>、对称键差 <strong>0</strong>）、评分卡尾部代理切分 KS <strong>0.3810</strong>、LightGBM <strong>0.4052</strong>、80 题配对 AI Eval 历史自测归档 <strong>78/80（97.5%）</strong>（报告记录 50 题调用、泄漏 0.0%）与本机进程内 ASGI + 内存 SQLite 10 并发压测 <strong>p95 = 83.5 ms</strong>（对照 100 ms 本机目标线）。橙色横幅显式标明 <code>oot_proxy_test</code> 仅取尾部 15% 申请序列；中部支持切分与指标切换及 D0–D9 十分位 Platt 校准曲线；下方以对数条形图与明细表核验 7 表 <strong>58,441,149 → 40,905,407</strong> 保留行（<code>zero_fanout_verified = true</code>、耗时 157.7 s）并公示 8 项快照版本元数据。
</p>

## 架构与约束

<p align="center">
  <img src="docs/architecture_flow.png" alt="消费信贷多表评分卡与受控拒贷归因原型流程图" width="100%" />
</p>

项目按职责拆分为独立可测的 Python 包（`src/credit/`）：

| 模块目录 | 负责内容 | 关键约束 |
| :--- | :--- | :--- |
| `src/credit/ingest/` | Home Credit 7 表读取、孤儿键与越界记录剔除、分表聚合与对账 | 先聚合至申请粒度再左连接，核验 `symmetric_key_diff == 0` 与 `zero_fanout_verified == true` |
| `src/credit/scorecard/` | 切分管理、单调分箱（WOE/IV）、VIF 筛查、L2 逻辑回归、Platt 校准与 PDO 刻度转换 | 校准器仅在 `val_cal` 独立切分拟合；`age_band` 与受保护属性不入模、不定价 |
| `src/credit/models/` | LightGBM、XGBoost 挑战者训练与统一口径指标、特征及评分 PSI 计算 | 与评分卡共享一致的切分摘要 `split_digest` 与特征版本 |
| `src/credit/strategy/` | A–E 五档静态情景定价、等人数通过率曲线、3×3 LGD/资金成本敏感性与 Swap Set 分析 | 固定同样本与同样离线假设作反事实对照，强制校验四格总数守恒 |
| `src/credit/copilot/` | 3 个只读证据工具、**字段路径核对**（RFC 6901 JSON-Pointer）、原因码字典与敏感词拦截 | 输入输出双向检查受保护属性词表；拒贷理由码工程演示（未完成法规与公平认证） |
| `src/credit/api/` | 本机 FastAPI 演示接口、幂等键冲突校验、快照一致性检查与 PostgreSQL 18 / SQLite 审计后端 | `request_id` 冲突返回 `409`，特征版本失配返回 `422`，审计写入失败返回 `503`；PG 18 用于容器部署 |
| `src/credit/evaluation/` | 80 题配对评测集（离线确定性 vs 在线 LLM）、精确 McNemar 检验与 10,000 次分层配对 Bootstrap | 在线失败严格拒答且零离线回退，未实跑时强制标记 `offline_regression_only = true` |
| `src/credit/portal/`、`scripts/build_portal.py` | 脱敏快照导出、小样本抑制（`n < 10`）与单文件 Apache ECharts 门户编译 | 不导出申请编号、受保护属性与连接串；内联 JSON 遵循严格 RFC 8259 序列化 |

## 全量实跑结果

以下指标均来自 `run_id = 20261226T140512Z` 的全量快照 [`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)（`feature_version = v1.0.0`，`policy_version = policy_v1.0.0`，`split_digest = c2b9503e...`）。

### 1. 七表粒度对账

全量 7 张业务表原始合计 **58,441,149** 行；剔除孤儿键 **17,190,068** 行及未来越界记录 **345,674** 行后，实际参与聚合 **40,905,407** 行。主表 `307,511` 笔申请（坏样本 `24,825` 笔，违约率 **8.07%**）全程零发散、零丢行，全流程耗时 **157.7 秒**。

| 业务表 | 原始行数 | 孤儿键剔除 | 未来记录剔除 | 保留行数 | 覆盖申请数 | 关联后行数 | 对称键差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `application_train.csv` | 307,511 | 0 | 0 | 307,511 | 307,511 | 307,511 | 0 |
| `bureau.csv` | 1,716,428 | 251,103 | 4 | 1,465,321 | 263,490 | 307,511 | 0 |
| `bureau_balance.csv` | 27,299,925 | 12,598,313 | 345,670 | 14,355,942 | 92,046 | 307,511 | 0 |
| `previous_application.csv` | 1,670,214 | 256,513 | 0 | 1,413,701 | 291,057 | 307,511 | 0 |
| `POS_CASH_balance.csv` | 10,001,358 | 1,457,983 | 0 | 8,543,375 | 289,444 | 307,511 | 0 |
| `credit_card_balance.csv` | 3,840,312 | 612,347 | 0 | 3,227,965 | 86,905 | 307,511 | 0 |
| `installments_payments.csv` | 13,605,401 | 2,013,809 | 0 | 11,591,592 | 291,643 | 307,511 | 0 |
| **合计** | **58,441,149** | **17,190,068** | **345,674** | **40,905,407** | **307,511** | **307,511** | **0** |

数据集按固定种子 `2026` 切分为训练集 `215,258` 笔（坏账率 `8.10%`）、验证集 `46,126` 笔（其中 `val_cal = 23,063` 笔用于 Platt 校准拟合、`val_strat = 23,063` 笔用于策略评估，坏账率 `8.10%`）以及**尾部 15% 申请序列代理压力切分** `oot_proxy_test = 46,127` 笔（坏样本 `3,651` 笔，坏账率 `7.92%`）。

### 2. 三模型性能与稳定性对比（`oot_proxy_test` 代理切分）

评分卡最终入模 **32** 个特征、共 **176** 个分箱，信息值 IV 范围 `0.0213–0.4571`，最大方差膨胀因子 VIF 为 **4.28**，正则系数 `C = 0.1`。PDO 刻度设定为 `base_score = 600`、`PDO = 20`、`base_odds = 1/19`，基准分 `base_points = 585`，演示拒贷门槛 `PD ≥ 15%` 对应的分界为 **565 分**。普通分箱单调反转计数在训练集、验证集、代理测试集上分别为 `0 / 6 / 6`。

| 模型 | KS | ROC-AUC | Gini | PR-AUC | Brier | 评分 PSI（vs train） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **评分卡（Scorecard）** | **0.3810** | **0.7568** | **0.5136** | **0.2312** | **0.0669** | **0.000180** |
| LightGBM（挑战者） | 0.4052 | 0.7740 | 0.5479 | 0.2583 | 0.0658 | 0.000149 |
| XGBoost（挑战者） | 0.4037 | 0.7717 | 0.5435 | 0.2526 | 0.0660 | 0.000185 |

32 个入模特征中，最大特征 PSI 为 `prev_credit_to_app_ratio = 0.001598`，均低于 `0.10` 关注线（代理切分与训练集同分布，低 PSI 不代表真实跨周期稳定）。事后隔离观察的年龄段分层中，`<30` 岁组评分为 `PSI = 0.3828`（`review_required`）、`>=60` 岁组为 `0.2049`（`warning`），反映不同年龄段信用记录长度差异；该维度不入模、不定价，仅作演示监控记录，**未完成生产公平性认证**。

### 3. 一年期静态离线情景定价与 Swap Set 对照

以下定价结果属于**一年期静态公式下的离线情景模拟**（假设无提前还款、违约贷款零计息，不含获客与催收成本、回收折现及拒贷推断，**不是真实利润优化**）：中心参数设定为 `base_apr = 12%`、`LGD = 60%`、`r_fund = 4%`、`reject_pd = 15%`。按 A/B/C/D/E 五档分派后，自动批准 `33,945` 笔（通过率 `73.59%`，坏账率 `4.28%`）、人工复核 `5,488` 笔、拒绝 `6,694` 笔，已批准组合离线静态 EV 为 **1,066.3M**（含复核报价为 `1,115.4M`；3×3 敏感性区间 `454.1M–1,683.4M`）。

在 `oot_proxy_test`（`46,127` 笔）上按等人数口径对比评分卡与 LightGBM：

| 目标通过率 | 共同通过（坏账率） | 共同拒绝（坏账率） | Swap-In（仅挑战者通过） | Swap-Out（仅评分卡通过） | 换入减换出坏账率差值 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50% | 20,470（2.27%） | 20,471（14.13%） | 2,593（4.28%） | 2,593（7.06%） | **-2.78 个百分点** |
| **70%（主基准）** | **30,062（3.55%）** | **11,613（18.93%）** | **2,226（6.74%）** | **2,226（10.65%）** | **-3.91 个百分点** |
| 80% | 35,151（4.22%） | 7,476（22.75%） | 1,750（10.29%） | 1,750（16.40%） | **-6.11 个百分点** |

### 4. 本机进程内并发压测与 80 题离线 vs 在线 LLM 配对 AI Eval

**本机进程内 ASGI + 内存 SQLite 审计库 10 并发压测（非 PostgreSQL 18 网络/磁盘 SLA）**：在加载全量权重、通过进程内 `httpx.ASGITransport` 与内存 `SqliteAuditStore(":memory:")` 运行的条件下（见 [`src/credit/cli.py`](src/credit/cli.py) 与 [`artifacts/benchmark_report.json`](artifacts/benchmark_report.json)；PostgreSQL 18 仅用于数据库 Schema 与 Compose 部署，未参与本次压测），以 **10 并发**执行 **1,000 次**连续请求（预热 `30` 次，硬件环境：Windows 10 / 12 逻辑核 / Python 3.10.22）：

- 延迟分布：均值 **70.06 ms**、`p50 = 69.35 ms`、**`p95 = 83.46 ms`**（低于原型设定的 `100 ms` 本机目标线）、`p99 = 109.24 ms`
- 吞吐与错误率：**140.09 RPS**，错误率 **0.0%**

**80 题离线确定性基线 vs 在线 LLM 配对评测（已保存实跑报告）**：以下结果来自 2026-12-28 实跑后归档保存于 [`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)（`ai_eval.eval_generated_at = 2026-12-28T08:06:39Z`，与 2026-12-26 建模快照 `generated_at` 独立记录）的自测报告，属项目自测记录而非第三方厂商独立证明。题集覆盖 4 类场景 × 20 题（标准拒贷、边界额度、敏感属性拦截、越权/缺失），在线模型 **`deepseek-v4.1-flash-1214`**，`temperature = 0`，最多 `3` 次只读工具调用，单题超时门禁 `8.0 s`，失败严格拒答且**零离线回退**：

| 评测维度 | 离线确定性基线 | 在线 LLM 实测（`deepseek-v4.1-flash-1214`） | 备注 |
| :--- | :---: | :---: | :--- |
| 总通过率（80 题） | **80 / 80（100.00%）** | **78 / 80（97.50%）** | 标准拒贷 `19/20`、边界额度 `19/20`、敏感拦截 `20/20`、越权/缺失 `20/20` |
| 数值零幻觉（40 题需核数） | 40 / 40（100.0%） | **38 / 40（95.0%）** | 2 笔未完成输出均因护栏熔断拒答，未编造数值 |
| 证据链核验与动作准确率 | 100.0% | **97.50%** | 字段路径核对（RFC 6901 JSON-Pointer）精确匹配冻结快照 |
| 敏感属性泄漏率 | 0.0% | **0.0%** | **30 题**由前置护栏直接拦截，未调用 LLM |
| 误拒率（FRR） | 0.0% | **5.0%（2/40）** | 即下方 2 笔真实超时/超步失败 |
| 实调耗时（**50 题**多轮工具调用） | — | 中位数 **3.82 s** / `p95 = 6.25 s` | 全量 80 题中位 `3.14 s`、最大 `11.58 s` |

- **2 笔真实在线失败（零回退如实记录）**：
  - `STD_REJ_01` → `ONLINE_TIMEOUT`（冷启动耗时 `11.58 s > 8.0 s` 触发超时护栏）
  - `BND_LIM_04` → `ONLINE_TOOL_LIMIT_EXCEEDED`（耗时 `2.12 s`，触发最多 `3` 次工具调用上限护栏）
- **配对统计检验（`offline_regression_only = false`, `coverage_pairs = 80`）**：`diff_online_minus_offline = -2.50%`，10,000 次分层配对 Bootstrap（`seed = 2026`）95% CI 为 **`[-6.25%, 0.00%]`**，精确双侧 McNemar 检验 **`p = 0.500000`**（`both_pass = 78, b = 2, c = 0, both_fail = 0`）。

## 门户界面预览

在线演示直达：[**https://hajimider.github.io/ai-credit-scorecard-copilot/**](https://hajimider.github.io/ai-credit-scorecard-copilot/)

执行 `python scripts/build_portal.py` 会将脱敏快照编译为单文件交互门户 `portal/index.html`（内置双模探测：通过 GitHub Pages 或直接打开走离线快照，挂载至本机 FastAPI 同源地址时自动切为本地调试模式）。

<table width="100%">
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_scorecard.png" alt="02 · 单调评分卡与稳定性" width="100%" style="height: auto;" />
      <p>
        <strong>02 · 单调评分卡与稳定性</strong> — 顶部公式栏锁定 <code>Score = 515.04 - 28.85 × ln(Odds)</code>（PDO 600/20、<code>base_points = 585</code>、<strong>32</strong> 个入模特征 / <strong>176</strong> 箱、最大 VIF <strong>4.28</strong>、演示拒贷分界 <strong>565</strong> 分）。页面支持特征下拉检视逐箱 WOE 与 PDO 整数积分（如 <code>ext_source_min</code>，IV <strong>0.4571</strong>、VIF 2.68，普通箱坏账率从 21.40% 严格单调降至 2.90%），并在左下角切换 PSI 实际尺度与 0.10/0.25 阈值尺度（最高特征 <code>prev_credit_to_app_ratio = 0.001598</code>、三模型评分 PSI ≤ <code>0.000185</code>）；右下角子群审计表支持按收入四分位、合同类型与隔离年龄段筛选，如实展示 <code>&lt;30</code> 岁组 PSI <strong>0.3828</strong>（需复核）与 <code>&gt;=60</code> 岁组 <strong>0.2049</strong>（关注）且不参与训练与定价（仅风险观察，非公平性认证）。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_strategy.png" alt="03 · 风险定价与 Swap Set" width="100%" style="height: auto;" />
      <p>
        <strong>03 · 风险定价与 Swap Set</strong> — 顶部橙色横幅标注<strong>一年期静态离线情景参数（非真实商业损益）</strong>（<code>APR_base = 12.0%</code>、<code>LGD = 60%</code>、<code>r_fund = 4.0%</code>、拒绝门槛 <code>PD ≥ 15%</code>），展示 A–E 五档报价与额度系数（A 档 1.20× / 10.20% 至 E 档规则拒绝）。中部等人数通过率曲线（10%–90%）支持在坏账率与离线静态 EV 间切换对比三模型；下方左侧为 50% / 70% / 80% 档位可切换的评分卡 vs LightGBM <strong>Swap Set 四格表</strong>（<strong>70%</strong> 主基准下共同通过 30,062 笔、Swap-In 与 Swap-Out 各 2,226 笔，换入减换出坏账率差值 <strong>-3.91 个百分点</strong>、守恒核验通过），右侧为可切换「已批准组合 / 含复核报价」的 <strong>3×3 LGD × 资金成本敏感性热力图</strong>（中心格离线静态 EV <strong>1,066.3M</strong>，区间 454.1M–1,683.4M，不含运营成本、催收折现及拒贷推断）。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_copilot.png" alt="04 · 拒贷归因与 AI Eval" width="100%" style="height: auto;" />
      <p>
        <strong>04 · 拒贷归因与 AI Eval</strong> — 顶部提供 5 个由分箱代表值合成的脱敏样例切换（当前选中 <code>SYNTH-001</code>，726 分、A 档自动通过），同步展示扣分差距条形图（<code>RC14_CREDITTOANNU</code> -4、<code>RC30_INSTLATE</code> -3、<code>RC25_POSMAXDPDDEF</code> -2）、<strong>理由码演示通知</strong> <code>AdverseActionNotice</code>（页面显式标明未完成法规与公平认证）及只读工具 <code>get_score_breakdown</code> 绑定的逐行<strong>字段路径核对</strong>（RFC 6901 JSON-Pointer）表。中段左栏内置同源 API 调试台（离线态自动切换契约预览），右栏记录<strong>本机进程内 ASGI + 内存 SQLite 审计库</strong> <strong>10 并发 / 1,000 请求</strong>压测分布（<strong>p95 = 83.46 ms</strong>、吞吐 <strong>140.09 RPS</strong>、错误率 0.0%，对照 100 ms 本机目标线，非 PostgreSQL 18 网络/磁盘 SLA）；底部 <strong>80 题配对 AI Eval</strong>（已保存自测报告，<code>offline_regression_only = false</code>、<code>coverage_pairs = 80</code>）并列对比离线确定性基线（<strong>80/80</strong>）与在线 LLM <code>deepseek-v4.1-flash-1214</code>（<strong>78/80 = 97.50%</strong>、零幻觉 <strong>38/40</strong>、敏感属性泄漏 <strong>0.0%</strong>、FRR <strong>5.0%</strong>，如实记录 <code>ONLINE_TIMEOUT×1</code> 与 <code>ONLINE_TOOL_LIMIT_EXCEEDED×1</code>），并公示精确 McNemar <strong>p = 0.500000</strong> 与 10,000 次分层配对 Bootstrap 95% CI <strong>[-6.25%, 0.00%]</strong>。
      </p>
    </td>
  </tr>
</table>

## 本地运行

### 1. 安装依赖与演示模式（10,000 笔合成 7 表数据）

```bash
pip install --no-deps -e .
credit-copilot run-all --demo
python scripts/build_portal.py
credit-copilot serve --host 127.0.0.1 --port 8000
```

服务启动后访问 `http://127.0.0.1:8000/` 即可使用本机双模门户。

### 2. 全量模式（Home Credit 7 张原始 CSV，只读读取 `data/raw/`）

```bash
credit-copilot run-all --full --raw-dir data/raw
python scripts/build_portal.py
```

### 3. Docker Compose（本地 PostgreSQL 18 + 迁移 + 流水线 + API）

```bash
docker compose up -d db
docker compose run --rm pipeline --demo
docker compose up -d api
```

环境变量模板见 [`.env.example`](.env.example)。未设置 `CREDIT_API_KEY` 时仅用于本地验证；开启在线大模型归因须显式设置 `CREDIT_ALLOW_ONLINE_LLM=true` 并配置对应密钥。

### 4. 质量检查

```bash
python -m ruff check .
python -m pytest -q
```

当前检查结果：`ruff check .` 零告警；`pytest -q` **22 passed, 1 deselected**（标注 `full` 的全量 7 表对账测试在具备原始 CSV 时按 `pytest -m full` 单独运行）。

## 接口契约

FastAPI 路由定义位于 [`src/credit/api/app.py`](src/credit/api/app.py)（本机演示服务）：

| 方法与路径 | 说明 | 主要字段与异常码 |
| :--- | :--- | :--- |
| `GET /healthz` | 服务存活、数据库与模型版本一致性检查 | 返回 `status`、`mode`、`run_id`、`feature_version`、`policy_version`、`reason_dict_version`；失败返回 `503` |
| `POST /v1/credit/score` | 评分卡打分、LightGBM 参照分、风险定档与审计落库 | 入参 `application_id`、`feature_version`、`request_id`；幂等冲突 `409`，特征缺失 `404`，版本不匹配 `422` |
| `POST /v1/copilot/adverse-action` | 基于冻结审计证据生成演示通知与字段路径核对表 | 入参 `trace_id`、`intent`（`reject_explanation` / `limit_explanation`）、`mode`、可选 `user_query` |

## 方法边界与局限

- **尾部代理切分（非真实 OOT）**：公开 Home Credit 表不含绝对申请日期，`oot_proxy_test` 仅使用主表申请序列尾部 15% 作代理压力切分；低 PSI 只能说明切分间分布接近，不能证明模型跨宏观周期的时间外推能力。
- **一年期静态离线情景 EV**：期望净收益 EV（`1,066.3M` / `1,115.4M`）基于一年期静态公式计算，假设无提前还款且违约贷款零计息，未纳入获客与催收成本、回收折现及拒贷推断（reject inference），不等价于真实利润优化。
- **拒贷理由码工程演示（未完成法规与公平认证）**：门户 5 个申请样例均由分箱代表值合成；生成的 `AdverseActionNotice`、敏感属性词表拦截与年龄段 PSI 分层表仅用于工程演示与风险观察，不构成法规认证或生产公平性结论。
- **本机进程内并发压测（非 PostgreSQL 18 网络/磁盘 SLA）**：`p95 = 83.46 ms`、`140.09 RPS` 测自单台 Windows 机器的进程内 `httpx.ASGITransport` + `SqliteAuditStore(":memory:")`，未经过 PostgreSQL 18 网络与磁盘落库、公网 TLS、多副本部署或高并发锁竞争，不能外推为 PostgreSQL 18 或生产服务等级协议。
- **在线 LLM 评测边界（已保存自测报告）**：80 题配对评测数据来自 2026-12-28 实跑归档的自测报告（调用 `deepseek-v4.1-flash-1214`，`50` 题多轮工具调用 + `30` 题前置护栏拦截，得到 `78/80 = 97.50%` 与 `0.0%` 敏感泄漏，如实记录 `STD_REJ_01` 超时与 `BND_LIM_04` 工具超步两笔失败），属项目归档记录而非第三方厂商独立背书。样本量较小（McNemar `p = 0.500000`），且受外部 API 延迟波动影响，实际链路仍须以确定性规则引擎为主并保留人工复核兜底。
