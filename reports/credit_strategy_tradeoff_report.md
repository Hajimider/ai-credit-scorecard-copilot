# Credit Strategy Trade-Off, Proxy-OOT Audit & Reject-Inference Sensitivity Report

> **Artifact Run**: `full/20261226T140512Z` | **Policy Anchor**: Scorecard PDO 600/20 (cutoff `565` at PD >= 15%) | **Scope**: Offline sensitivity & underwriting decision-support analysis (NOT realized profit, NOT regulatory/fairness certification, NOT true calendar OOT).

## 1. Proxy-OOT Split Suitability & Binning / Score PSI Audit

| Dimension | Metric / Finding | Status / Interpretation |
| --- | ---: | --- |
| Total Universe / Train / Proxy-OOT | `307,511` / `215,258` / `46,127` | Tail 15% `SK_ID_CURR >= 402541` |
| Observed Bad Rate (Train vs Proxy-OOT) | `8.1005%` vs `7.9151%` | Delta `-0.19 pp` |
| Scorecard PDO Score PSI (Train vs Proxy-OOT) | `0.000180` | `ok` (`< 0.10` threshold) |
| LightGBM Calibrated PD PSI (Train vs Proxy-OOT) | `0.000149` | `ok` (`< 0.10` threshold) |
| Frozen-Bin Feature PSI (32 features) | Median `0.000164` / Max `0.001598` (`prev_credit_to_app_ratio`) | `0` warning (`>=0.10`), `0` review (`>=0.25`) |
| Proxy-OOT Bin Monotonicity | `28/32` strictly monotonic | `4` features with minor tail reversals |

### Top Feature PSI on Frozen Scorecard Bins (Train vs `oot_proxy_test`)

| Rank | Feature | Feature PSI | Status |
| ---: | --- | ---: | --- |
| 1 | `prev_credit_to_app_ratio` | `0.001598` | `ok` |
| 2 | `prev_approved_ratio` | `0.001412` | `ok` |
| 3 | `inst_late_ratio` | `0.001351` | `ok` |
| 4 | `prev_refused_ratio` | `0.001312` | `ok` |
| 5 | `pos_max_dpd_def` | `0.001249` | `ok` |
| 6 | `pos_dpd_contract_ratio` | `0.001085` | `ok` |
| 7 | `pos_contract_count` | `0.000520` | `ok` |
| 8 | `bureau_credit_sum_total` | `0.000517` | `ok` |

**Proxy-OOT Suitability Caveat**:
- Public Home Credit CSVs lack absolute application calendar timestamps; tail-15% SK_ID_CURR is strictly a proxy-OOT stress split.
- Near-zero score PSI and feature PSI between train and oot_proxy_test indicate near-i.i.d. covariate distribution rather than macroeconomic or vintage drift.
- Consequently, oot_proxy_test validates anti-leakage ranking and calibration consistency, NOT true calendar out-of-time stability or post-launch drift resilience.

**Minor Proxy-OOT Monotonicity Reversals Observed**:

| Feature | Direction | Reversal Count | Max Magnitude (pp) |
| --- | --- | ---: | ---: |
| `region_population_relative` | `non_increasing` | 2 | 1.563 pp |
| `bureau_credit_sum_total` | `non_increasing` | 2 | 0.995 pp |
| `pos_contract_count` | `non_increasing` | 1 | 0.510 pp |
| `days_id_publish` | `non_decreasing` | 1 | 0.002 pp |

## 2. Multi-Objective Approval x Bad Rate x Static EV Frontier

Base offline sensitivity slice: **`LGD = 0.65`**, **`Net Interest Margin = 0.10`**, **`Reject-Inference Multiplier = 1.0x`** (unadjusted proxy-OOT labels; **offline sensitivity assumption, not observed accounting profit**).

| Strategy | Approval Target | Approved N | Score Cutoff (PDO) | Observed Bad Rate | Rejected-Tail Share | Static EV Total | Static EV / Approved | EV Yield on EAD | Marginal EV vs Prev Tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strategy A: Simple Rule (EXT_SOURCE + Credit/Income) | 50% | 23,063 | — | 3.58% | 6.29% | 978,495,550 | 42,427 | 7.54% | — |
| Strategy A: Simple Rule (EXT_SOURCE + Credit/Income) | 60% | 27,676 | — | 4.14% | 9.28% | 1,144,023,297 | 41,336 | 7.20% | +165,527,748 |
| Strategy A: Simple Rule (EXT_SOURCE + Credit/Income) | 70% | 32,288 | — | 4.79% | 13.16% | 1,267,573,977 | 39,258 | 6.74% | +123,550,680 |
| Strategy A: Simple Rule (EXT_SOURCE + Credit/Income) | 80% | 36,901 | — | 5.57% | 17.93% | 1,344,063,148 | 36,423 | 6.17% | +76,489,171 |
| Strategy A: Simple Rule (EXT_SOURCE + Credit/Income) | 90% *(opt)* | 41,514 | — | 6.46% | 23.56% | 1,378,070,700 | 33,195 | 5.57% | +34,007,551 |
| Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard | 50% | 23,063 | 598 | 2.81% | 0.00% | 1,189,293,485 | 51,567 | 7.78% | — |
| Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard | 60% | 27,676 | 590 | 3.34% | 0.00% | 1,339,546,243 | 48,401 | 7.45% | +150,252,758 |
| Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard | 70% | 32,288 | 582 | 4.04% | 0.00% | 1,439,138,492 | 44,572 | 6.97% | +99,592,249 |
| Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard | 80% *(opt)* | 36,901 | 572 | 4.80% | 12.50% | 1,493,192,302 | 40,465 | 6.45% | +54,053,810 |
| Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard | 90% | 41,514 | 559 | 5.87% | 22.22% | 1,467,383,686 | 35,347 | 5.76% | -25,808,615 |
| Strategy C: LightGBM Challenger | 50% | 23,063 | — | 2.49% | 0.77% | 1,191,822,397 | 51,677 | 8.08% | — |
| Strategy C: LightGBM Challenger | 60% | 27,676 | — | 3.09% | 2.59% | 1,346,874,192 | 48,666 | 7.67% | +155,051,795 |
| Strategy C: LightGBM Challenger | 70% | 32,288 | — | 3.77% | 6.89% | 1,462,151,619 | 45,285 | 7.23% | +115,277,427 |
| Strategy C: LightGBM Challenger | 80% *(opt)* | 36,901 | — | 4.51% | 13.86% | 1,528,834,723 | 41,431 | 6.69% | +66,683,104 |
| Strategy C: LightGBM Challenger | 90% | 41,514 | — | 5.65% | 22.33% | 1,508,176,262 | 36,329 | 5.95% | -20,658,460 |

## 3. Reject-Inference Sensitivity & Negative-EV / Over-Approval Failure Regimes

In production lending, outcomes below the historical approval cutoff (here anchored at **Scorecard 70% approval**) are unobserved. Applying offline reject-inference stress multipliers (**`1.0x` / `1.5x` / `2.5x`**) strictly to the rejected-tail slice (`A_tail`) reveals how sensitive optimal cutoffs and marginal economics are to adverse selection:

- **Grid Size**: `405` evaluated strategy-regime cells (`3 strategies x 5 approval targets x 3 LGD x 3 NIM x 3 reject multipliers`).
- **Negative Total-EV Regimes**: `9` cells (`2.2%`) turn net value-destroying (`Static EV < 0`).
- **Negative Marginal-EV (Over-Approval) Regimes**: `126` expansion steps (`60% -> 90%`) destroy incremental value (`Marginal EV < 0`).

### Optimal Approval Target Shift Under Reject-Inference Stress (`1.0x -> 1.5x -> 2.5x`)

| Strategy | LGD | NIM | Opt Approval (`1.0x`) | Opt Approval (`1.5x`) | Opt Approval (`2.5x`) | Cutoff Shift (`1.0x -> 2.5x`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_rule` | 0.45 | 0.06 | 80% | 70% | 60% | -20.0 pp |
| `baseline_rule` | 0.45 | 0.10 | 90% | 90% | 70% | -20.0 pp |
| `baseline_rule` | 0.45 | 0.15 | 90% | 90% | 80% | -10.0 pp |
| `baseline_rule` | 0.65 | 0.06 | 70% | 60% | 60% | -10.0 pp |
| `baseline_rule` | 0.65 | 0.10 | 90% | 80% | 70% | -20.0 pp |
| `baseline_rule` | 0.65 | 0.15 | 90% | 90% | 70% | -20.0 pp |
| `baseline_rule` | 0.85 | 0.06 | 60% | 50% | 50% | -10.0 pp |
| `baseline_rule` | 0.85 | 0.10 | 80% | 70% | 60% | -20.0 pp |
| `baseline_rule` | 0.85 | 0.15 | 90% | 80% | 70% | -20.0 pp |
| `scorecard_woe` | 0.45 | 0.06 | 80% | 70% | 70% | -10.0 pp |
| `scorecard_woe` | 0.45 | 0.10 | 90% | 80% | 70% | -20.0 pp |
| `scorecard_woe` | 0.45 | 0.15 | 90% | 90% | 70% | -20.0 pp |
| `scorecard_woe` | 0.65 | 0.06 | 70% | 70% | 70% | +0.0 pp |
| `scorecard_woe` | 0.65 | 0.10 | 80% | 70% | 70% | -10.0 pp |
| `scorecard_woe` | 0.65 | 0.15 | 90% | 80% | 70% | -20.0 pp |
| `scorecard_woe` | 0.85 | 0.06 | 60% | 60% | 60% | +0.0 pp |
| `scorecard_woe` | 0.85 | 0.10 | 80% | 70% | 70% | -10.0 pp |
| `scorecard_woe` | 0.85 | 0.15 | 90% | 70% | 70% | -20.0 pp |
| `lgbm_challenger` | 0.45 | 0.06 | 80% | 70% | 70% | -10.0 pp |
| `lgbm_challenger` | 0.45 | 0.10 | 90% | 80% | 70% | -20.0 pp |
| `lgbm_challenger` | 0.45 | 0.15 | 90% | 90% | 80% | -10.0 pp |
| `lgbm_challenger` | 0.65 | 0.06 | 70% | 60% | 60% | -10.0 pp |
| `lgbm_challenger` | 0.65 | 0.10 | 80% | 80% | 70% | -10.0 pp |
| `lgbm_challenger` | 0.65 | 0.15 | 90% | 80% | 70% | -20.0 pp |
| `lgbm_challenger` | 0.85 | 0.06 | 60% | 60% | 50% | -10.0 pp |
| `lgbm_challenger` | 0.85 | 0.10 | 80% | 70% | 70% | -10.0 pp |
| `lgbm_challenger` | 0.85 | 0.15 | 90% | 80% | 70% | -20.0 pp |

### Harsh Failure-Regime Spotlight (`LGD = 0.85`, `NIM = 0.06`, `Reject Multiplier = 2.5x`)

| Strategy | Approval Target | Stress-Adj Bad Rate | Rejected-Tail Share | Static EV Total | Marginal EV vs Prev Tier | Failure Flag |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_rule` | 50% | 4.73% | 6.29% | 293,810,505 | — | `OK` |
| `baseline_rule` | 60% | 5.80% | 9.28% | 246,850,706 | -46,959,800 | `OVER_APPROVAL` |
| `baseline_rule` | 70% | 7.20% | 13.16% | 86,301,226 | -160,549,479 | `OVER_APPROVAL` |
| `baseline_rule` | 80% | 9.20% | 17.93% | -253,000,176 | -339,301,403 | `NEG_TOTAL_EV, OVER_APPROVAL` |
| `baseline_rule` | 90% | 11.58% | 23.56% | -758,218,069 | -505,217,893 | `NEG_TOTAL_EV, OVER_APPROVAL` |
| `scorecard_woe` | 50% | 2.81% | 0.00% | 505,714,431 | — | `OK` |
| `scorecard_woe` | 60% | 3.34% | 0.00% | 521,796,536 | +16,082,105 | `OK` |
| `scorecard_woe` | 70% | 4.04% | 0.00% | 479,910,787 | -41,885,749 | `OVER_APPROVAL` |
| `scorecard_woe` | 80% | 6.69% | 12.50% | 35,985,313 | -443,925,474 | `OVER_APPROVAL` |
| `scorecard_woe` | 90% | 9.96% | 22.22% | -613,519,581 | -649,504,894 | `NEG_TOTAL_EV, OVER_APPROVAL` |
| `lgbm_challenger` | 50% | 2.53% | 0.77% | 538,855,950 | — | `OK` |
| `lgbm_challenger` | 60% | 3.29% | 2.59% | 536,246,291 | -2,609,659 | `OVER_APPROVAL` |
| `lgbm_challenger` | 70% | 4.46% | 6.89% | 444,838,044 | -91,408,247 | `OVER_APPROVAL` |
| `lgbm_challenger` | 80% | 6.30% | 13.86% | 144,622,348 | -300,215,696 | `OVER_APPROVAL` |
| `lgbm_challenger` | 90% | 9.47% | 22.33% | -468,582,716 | -613,205,064 | `NEG_TOTAL_EV, OVER_APPROVAL` |

## 4. Underwriting Review Queue & Reason-Code Sample Audit

- **Deliverable**: `artifacts/underwriting_review_queue_sample.csv` (`75` anonymized proxy-OOT applications, zero PII / zero protected attributes).
- **Decision Bucket Mix**: `APPROVE = 25`, `MANUAL_REVIEW = 25`, `DECLINE = 25`.
- **PDO Score Range in Sample**: min `491`, median `572`, max `692`.
- **Human-in-the-Loop Feedback Columns (Blank for Underwriter Closure)**: `underwriter_verdict`, `override_flag`, `observed_12m_default_flag`, `appeal_notes`.

### Top Reason Codes Triggered in Underwriting Sample

| Rank | Reason Code | Trigger Count | Approved Chinese Reason Label (Demo Template) |
| ---: | --- | ---: | --- |
| 1 | `RC10_EXTSOURCE2` | 53 | 外部综合信用评分因子（来源2）偏低或缺失 |
| 2 | `RC09_EXTSOURCE1` | 51 | 外部综合信用评分因子（来源1）偏低或缺失 |
| 3 | `RC11_EXTSOURCE3` | 50 | 外部综合信用评分因子（来源3）偏低或缺失 |
| 4 | `RC14_CREDITTOANNU` | 21 | 授信金额与分期月供比例结构偏高 |
| 5 | `RC12_EXTSOURCEMIN` | 17 | 外部信用评估最低分项偏弱 |
| 6 | `RC30_INSTLATE` | 15 | 历史分期逾期实付期数占比偏高 |
| 7 | `RC15_CREDITTOGOOD` | 7 | 融资金额与商品价值比偏高 |
| 8 | `RC04_EMPLOYEDYEAR` | 3 | 当前工作年限较短或稳定性信息不足 |
| 9 | `RC32_NAMEEDUCATIO` | 3 | 申报背景与历史履约统计分组风险偏高 |
| 10 | `RC07_OWNCARAGE` | 2 | 自有车辆使用年限或资产折旧指标偏弱 |

---
*Methodological Note: All EV figures, LGD/NIM grids, and reject-inference multipliers (`1.0x / 1.5x / 2.5x`) are offline sensitivity assumptions computed on `oot_proxy_test`, not realized accounting profit or observed reject repayment. Reason codes are engineering demonstration templates and do not constitute regulatory or fairness certification.*
