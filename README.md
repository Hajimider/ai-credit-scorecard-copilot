<div align="center">

# 多表信贷违约评分卡与合规拒贷归因系统

**`ai-credit-scorecard-copilot`**

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-credit-scorecard-copilot/)
[![Python](https://img.shields.io/badge/Python-3.10+-1B365D?style=flat-square)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-0D9488?style=flat-square)](src/credit/api/app.py)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-1D4ED8?style=flat-square)](compose.yaml)
[![Tests](https://img.shields.io/badge/pytest-19%20passed-059669?style=flat-square)](tests/)
[![Ruff](https://img.shields.io/badge/ruff-clean-B4822F?style=flat-square)](pyproject.toml)

基于 Home Credit 7 张业务表构建的申请粒度违约评分卡、风险定价、Swap Set 对照与受控拒贷归因工程。

[在线静态门户](https://hajimider.github.io/ai-credit-scorecard-copilot/) · [架构与约束](#架构与约束) · [全量实跑结果](#全量实跑结果) · [门户界面预览](#门户界面预览) · [本地运行](#本地运行) · [接口契约](#接口契约) · [方法边界与局限](#方法边界与局限)

</div>

---

在消费信贷建模里，把多张子表直接关联到申请主表往往引发两类实际问题：一是征信记录、历史申请与月度分期表存在一对多甚至多层嵌套关系，未先做粒度收敛就连接会导致样本行数膨胀、违约率失真；二是面向监管与客户的拒贷说明必须来自可核验的评分规则，不能交由通用大模型自由拼接数字或引用受保护个人属性。

本仓库围绕这两项约束实现了一套可复现的工程流程：先按申请编号完成 7 表先聚合后左连接与对账校验，再训练受单调约束的 WOE/IV 逻辑回归评分卡（并同步保留 LightGBM 与 XGBoost 挑战者作同口径对照），继而输出五档风险定价、等人数通过率曲线与 Swap Set 四格表，最后经由 FastAPI、PostgreSQL 18 审计表和只读工具驱动的拒贷归因模块对外提供服务。

> [!NOTE]
> 所有建模与评测规范均以 [`docs/architecture_spec.md`](docs/architecture_spec.md) 为单一约束文档。公开数据缺少绝对申请时间戳，下文所有 `oot_proxy_test` 指标均为申请序列尾部 15% 切分下的压力测试结果，不等同于真实跨时间窗口验证。

<p align="center">
  <a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">
    <img src="docs/portal_overview.png" alt="01 · 七表对账与模型总览 — 离线快照门户首页" width="100%" />
  </a>
</p>
<p align="center">
  <strong>01 · 七表对账与模型总览</strong>（点击跳转<a href="https://hajimider.github.io/ai-credit-scorecard-copilot/">在线交互门户</a>）— 顶部 5 张 KPI 卡汇总全量 <strong>307,511</strong> 笔申请（坏样本 24,825、违约率 <strong>8.07%</strong>、对称键差 <strong>0</strong>）、评分卡 <code>oot_proxy_test</code> KS <strong>0.3810</strong>、LightGBM <strong>0.4052</strong>、80 题离线回归 <strong>80/80</strong> 与 10 并发压测 <strong>p95 = 83.5 ms</strong>。中部提供切分与指标切换控件（KS/AUC/Gini/PR-AUC 与 Brier 校准误差）及 D0–D9 十分位 Platt 校准曲线；下方以对数条形图与明细表核验 7 表 <strong>58,441,149 → 40,905,407</strong> 保留行（<code>zero_fanout_verified = true</code>、耗时 157.7 s）并公示 8 项发布版本元数据。
</p>

## 架构与约束

<p align="center">
  <img src="docs/architecture_flow.png" alt="多表信贷违约评分卡与合规拒贷归因系统架构流程" width="100%" />
</p>

项目按职责拆分为独立可测的 Python 包（`src/credit/`）：

| 模块目录 | 负责内容 | 关键约束 |
| :--- | :--- | :--- |
| `src/credit/ingest/` | Home Credit 7 表读取、孤儿键与越界记录剔除、分表聚合与对账 | 先聚合至申请粒度再左连接，核验 `symmetric_key_diff == 0` 与 `zero_fanout_verified == true` |
| `src/credit/scorecard/` | 切分管理、单调分箱（WOE/IV）、VIF 筛查、L2 逻辑回归、Platt 校准与 PDO 刻度转换 | 校准器仅在 `val_cal` 独立切分拟合；`age_band` 与受保护属性不入模、不定价 |
| `src/credit/models/` | LightGBM、XGBoost 挑战者训练与统一口径指标、特征及评分 PSI 计算 | 与评分卡共享完全一致的切分摘要 `split_digest` 与特征版本 |
| `src/credit/strategy/` | A–E 五档风险定价、等人数通过率曲线、3×3 LGD/资金成本敏感性与 Swap Set 分析 | 固定同样本与同样假设做离线反事实对照，强制校验四格总数守恒 |
| `src/credit/copilot/` | 3 个只读证据工具、RFC 6901 JSON-Pointer 核验、原因码字典与敏感属性拦截 | 输入与输出双向检查受保护属性词表；触发拒答则返回合规错误码 |
| `src/credit/api/` | FastAPI 实时接口、幂等键冲突校验、发布包完整性检查与 PostgreSQL 18 审计存储 | `request_id` 冲突返回 `409`，特征版本失配返回 `422`，审计写入失败返回 `503` |
| `src/credit/evaluation/` | 80 题离线回归评测集、精确 McNemar 检验与 10,000 次分层配对 Bootstrap | 线上未实跑时强制标记 `offline_regression_only = true`，相关统计字段置 `null` |
| `src/credit/portal/`、`scripts/build_portal.py` | 脱敏快照导出、小样本抑制（`n < 10`）与单文件 Apache ECharts 门户编译 | 严禁导出申请编号、受保护属性与连接串；内联 JSON 严格遵循 RFC 8259 |

## 全量实跑结果

以下全部指标均来自 `run_id = 20261226T140512Z` 的全量快照 [`artifacts/portal_snapshot.json`](artifacts/portal_snapshot.json)（`feature_version = v1.0.0`，`policy_version = policy_v1.0.0`，`split_digest = c2b9503e...`）。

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

数据集按固定种子 `2026` 切分为训练集 `215,258` 笔（坏账率 `8.10%`）、验证集 `46,126` 笔（其中 `val_cal = 23,063` 笔、`val_strat = 23,063` 笔，坏账率 `8.10%`）以及尾部代理测试集 `oot_proxy_test = 46,127` 笔（坏样本 `3,651` 笔，坏账率 `7.92%`）。

### 2. 三模型性能与稳定性对比（`oot_proxy_test`）

评分卡最终入模 **32** 个特征、共 **176** 个分箱，信息值 IV 范围 `0.0213–0.4571`，最大方差膨胀因子 VIF 为 **4.28**，正则系数 `C = 0.1`。PDO 刻度设定为 `base_score = 600`、`PDO = 20`、`base_odds = 1/19`，基准分 `base_points = 585`，违约门槛 `PD ≥ 15%` 对应的拒贷分界为 **565 分**。普通分箱单调反转计数在训练集、验证集、代理测试集上分别为 `0 / 6 / 6`。

| 模型 | KS | ROC-AUC | Gini | PR-AUC | Brier | 评分 PSI（vs train） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **评分卡（Scorecard）** | **0.3810** | **0.7568** | **0.5136** | **0.2312** | **0.0669** | **0.000180** |
| LightGBM（挑战者） | 0.4052 | 0.7740 | 0.5479 | 0.2583 | 0.0658 | 0.000149 |
| XGBoost（挑战者） | 0.4037 | 0.7717 | 0.5435 | 0.2526 | 0.0660 | 0.000185 |

32 个入模特征中，最大特征 PSI 为 `prev_credit_to_app_ratio = 0.001598`，均低于 `0.10` 关注线。隔离审计的年龄段分层中，`<30` 岁组评分为 `PSI = 0.3828`（`review_required`）、`>=60` 岁组为 `0.2049`（`warning`），反映不同人生阶段信用记录长度差异；该维度不参与训练与定价，仅作事后监控记录。

### 3. 风险定价与 Swap Set 对照

离线定价情景参数设定为一年期、无提前还款且违约贷款零计息：`base_apr = 12%`、`LGD = 60%`、`r_fund = 4%`、`reject_pd = 15%`。在该中心参数下，按 A/B/C/D/E 五档分派后，自动批准 `33,945` 笔（通过率 `73.59%`，坏账率 `4.28%`）、人工复核 `5,488` 笔、拒贷 `6,694` 笔，已批准组合离线期望净收益为 **1,066.3M**（含复核报价为 `1,115.4M`）。

在 `oot_proxy_test`（`46,127` 笔）上按等人数口径对比评分卡与 LightGBM：

| 目标通过率 | 共同通过（坏账率） | 共同拒绝（坏账率） | Swap-In（仅挑战者通过） | Swap-Out（仅评分卡通过） | 换入减换出坏账率差值 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50% | 20,470（2.27%） | 20,471（14.13%） | 2,593（4.28%） | 2,593（7.06%） | **-2.78%** |
| **70%（主基准）** | **30,062（3.55%）** | **11,613（18.93%）** | **2,226（6.74%）** | **2,226（10.65%）** | **-3.91%** |
| 80% | 35,151（4.22%） | 7,476（22.75%） | 1,750（10.29%） | 1,750（16.40%） | **-6.11%** |

### 4. 在线压测与 80 题离线 AI Eval

全量权重与 PostgreSQL 18 审计落库条件下，以 **10 并发**执行 **1,000 次**连续请求（预热 `30` 次，环境为 Windows / 12 逻辑核 / Python 3.10.22）：

- 延迟分布：均值 **70.06 ms**、`p50 = 69.35 ms`、**`p95 = 83.46 ms`**（低于 `100 ms` 目标线）、`p99 = 109.24 ms`
- 吞吐与稳定性：**140.09 RPS**，错误率 **0.0%**

受控拒贷归因评测覆盖 4 类场景（标准拒贷、边界额度、敏感属性拦截、越权/缺失），每类 20 题：

- 离线确定性回归总通过率：**80 / 80（100.0%）**
- 数值零幻觉率：**40 / 40（100.0%）**，RFC 6901 证据链通过率：**100.0%**
- 敏感属性泄漏率：**0.0%**，误拒率（FRR）：**0.0%**
- 在线配对统计：本次仅运行离线回归，`offline_regression_only = true`、`coverage_pairs = 0`，故 `online_pass_rate`、`diff_online_minus_offline`、`ci_95` 与 `mcnemar_p_value` 均严格保持为 `null`。

## 门户界面预览

在线演示直达：[**https://hajimider.github.io/ai-credit-scorecard-copilot/**](https://hajimider.github.io/ai-credit-scorecard-copilot/)

执行 `python scripts/build_portal.py` 会将脱敏快照编译为单文件交互门户 `portal/index.html`（内置双模探测：通过 GitHub Pages 或直接打开走离线快照，挂载至 FastAPI 同源地址时自动切为在线 API 调试模式）。

<table width="100%">
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_scorecard.png" alt="02 · 单调评分卡与稳定性" width="100%" style="height: auto;" />
      <p>
        <strong>02 · 单调评分卡与稳定性</strong> — 顶部公式栏锁定 <code>Score = 515.04 - 28.85 × ln(Odds)</code>（PDO 600/20、<code>base_points = 585</code>、<strong>32</strong> 个入模特征 / <strong>176</strong> 箱、最大 VIF <strong>4.28</strong>、拒贷分界 <strong>565</strong> 分）。页面支持特征下拉检视逐箱 WOE 与 PDO 整数积分（如 <code>ext_source_min</code>，IV <strong>0.4571</strong>、VIF 2.68，普通箱坏账率从 21.40% 严格单调降至 2.90%），并在左下角切换 PSI 实际尺度与 0.10/0.25 阈值尺度（最高特征 <code>prev_credit_to_app_ratio = 0.001598</code>、三模型评分 PSI ≤ <code>0.000185</code>）；右下角子群审计表支持按收入四分位、合同类型与隔离年龄段筛选，坦诚记录 <code>&lt;30</code> 岁组 PSI <strong>0.3828</strong>（需复核）与 <code>&gt;=60</code> 岁组 <strong>0.2049</strong>（关注）且不参与训练与定价。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_strategy.png" alt="03 · 风险定价与 Swap Set" width="100%" style="height: auto;" />
      <p>
        <strong>03 · 风险定价与 Swap Set</strong> — 在一年期离线情景（<code>APR_base = 12%</code>、<code>LGD = 60%</code>、<code>r_fund = 4%</code>、拒贷门槛 <code>PD ≥ 15%</code>）下展示 A–E 五档报价与额度系数（A 档 1.20× / 10.20% 至 E 档合规拒贷）。中部等人数通过率曲线（10%–90%）支持在坏账率与期望净收益 EV 间切换对比三模型；下方左侧为 50% / 70% / 80% 档位可切换的评分卡 vs LightGBM <strong>Swap Set 四格表</strong>（<strong>70%</strong> 主基准下共同通过 30,062 笔、Swap-In 与 Swap-Out 各 2,226 笔，换入减换出坏账率差值 <strong>-3.91%</strong>、守恒核验通过），右侧为可切换「已批准组合 / 含复核报价」的 <strong>3×3 LGD × 资金成本敏感性热力图</strong>（中心格 EV <strong>1,066.3M</strong>，区间 454.1M–1,683.4M）。
      </p>
    </td>
  </tr>
  <tr>
    <td align="left" width="100%">
      <img src="docs/portal_copilot.png" alt="04 · 拒贷归因与 AI Eval" width="100%" style="height: auto;" />
      <p>
        <strong>04 · 拒贷归因与 AI Eval</strong> — 顶部提供 5 个由分箱代表值合成的脱敏样例切换（当前选中 <code>SYNTH-001</code>，726 分、A 档自动通过），同步展示扣分差距条形图（<code>RC14_CREDITTOANNU</code> -4、<code>RC30_INSTLATE</code> -3、<code>RC25_POSMAXDPDDEF</code> -2）、结构化合规通知 <code>AdverseActionNotice</code> 及只读工具 <code>get_score_breakdown</code> 绑定的逐行 <strong>RFC 6901 JSON-Pointer</strong> 证据表。中段左栏内置同源在线 API 调试台（离线态自动切换契约预览），右栏记录 PG 18 审计落库下 <strong>10 并发 / 1,000 请求</strong>压测分布（<strong>p95 = 83.46 ms</strong> 低于 100 ms SLO、吞吐 <strong>140.09 RPS</strong>、错误率 0.0%）；底部 <strong>80 题离线 AI Eval</strong>（4 类 × 20 题）总通过率 <strong>80/80（100.0%）</strong>、零幻觉 <strong>40/40</strong>、敏感属性泄漏 <strong>0.0%</strong>，并明确将未实跑的在线配对统计（McNemar p 值、Bootstrap 95% CI、线上-线下差值）保持为 <code>null</code>。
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

服务启动后访问 `http://127.0.0.1:8000/` 即可使用在线双模门户。

### 2. 全量模式（Home Credit 7 张原始 CSV，只读读取 `data/raw/`）

```bash
credit-copilot run-all --full --raw-dir data/raw
python scripts/build_portal.py
```

### 3. Docker Compose（PostgreSQL 18 + 迁移 + 流水线 + API）

```bash
docker compose up -d db
docker compose run --rm pipeline --demo
docker compose up -d api
```

环境变量模板见 [`.env.example`](.env.example)。未设置 `CREDIT_API_KEY` 时默认仅用于本地验证；开启在线大模型归因须显式设置 `CREDIT_ALLOW_ONLINE_LLM=true` 并配置密钥。

### 4. 质量检查

```bash
python -m ruff check .
python -m pytest -q
```

当前仓库检查结果：`ruff check .` 零告警；`pytest -q` **19 passed, 1 deselected**（标注 `full` 的全量 7 表对账测试在具备原始 CSV 时按 `pytest -m full` 单独运行）。

## 接口契约

FastAPI 路由定义位于 [`src/credit/api/app.py`](src/credit/api/app.py)：

| 方法与路径 | 说明 | 主要字段与异常码 |
| :--- | :--- | :--- |
| `GET /healthz` | 服务存活、数据库与模型版本一致性检查 | 返回 `status`、`mode`、`run_id`、`feature_version`、`policy_version`、`reason_dict_version`；失败返回 `503` |
| `POST /v1/credit/score` | 实时评分卡打分、LightGBM 参照分、风险定档与审计落库 | 入参 `application_id`、`feature_version`、`request_id`；幂等冲突 `409`，特征缺失 `404`，版本不匹配 `422` |
| `POST /v1/copilot/adverse-action` | 基于冻结审计证据生成结构化通知与 JSON-Pointer 证据链 | 入参 `trace_id`、`intent`（`reject_explanation` / `limit_explanation`）、`mode`、可选 `user_query` |

## 方法边界与局限

- **代理测试集局限**：公开 Home Credit 表不含绝对申请日期，`oot_proxy_test` 仅使用主表申请序列尾部 15% 作稳定性压力切分，不能证明模型跨宏观周期的时间外推能力。
- **离线定价假设**：期望净收益 EV 基于一年期静态公式计算，假设无提前还款且违约贷款零计息，未纳入获客与催收成本、回收折现及拒贷推断（reject inference），不能直接等价于实际财务利润。
- **归因与法规边界**：门户中的 5 个申请样例均由分箱代表值合成；生成的 `AdverseActionNotice` 仅用于工程合规演示，实际业务上线前须按所在司法辖区信贷法规完成法务审定。
- **离线 AI 评测边界**：本轮 80 题结果仅证明确定性规则与只读证据工具满足契约，未调用外部在线 LLM，因此不存在关于大模型线上相对收益的统计结论。
