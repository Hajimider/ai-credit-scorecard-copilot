"""Approved Chinese adverse-action reason dictionary and server-side demo template renderer."""

from __future__ import annotations

from typing import Any

from credit.config import REASON_DICT_VERSION
from credit.copilot.schemas import ApprovedReasonItem

FEATURE_LABEL_ZH: dict[str, str] = {
    "ext_source_1": "外部综合信用评分因子（来源1）偏低或缺失",
    "ext_source_2": "外部综合信用评分因子（来源2）偏低或缺失",
    "ext_source_3": "外部综合信用评分因子（来源3）偏低或缺失",
    "ext_source_mean": "综合外部信用评估均值偏弱",
    "ext_source_min": "外部信用评估最低分项偏弱",
    "ext_source_count": "可用外部信用评估覆盖度不足",
    "credit_to_income_ratio": "申请授信额度与年收入比偏高",
    "annuity_to_income_ratio": "每期应还金额与收入比（偿债压力）偏高",
    "credit_to_annuity_ratio": "授信金额与分期月供比例结构偏高",
    "credit_to_goods_ratio": "融资金额与商品价值比偏高",
    "amt_income_total": "申报收入水平对拟申请额度支撑有限",
    "amt_credit": "拟申请授信总额相对风险承受区间偏高",
    "amt_annuity": "期供还款负担偏高",
    "amt_goods_price": "对应标的资产价值水平偏低",
    "employed_years": "当前工作年限较短或稳定性信息不足",
    "days_employed_clean": "当前就业持续时长偏短",
    "days_employed_anomaly_flag": "就业时长记录存在特殊标识或待核实项",
    "days_registration": "历史登记时长较短",
    "days_id_publish": "证件更新或历史存续时长较短",
    "days_last_phone_change": "近期联系方式变更较频繁",
    "own_car_age": "自有车辆使用年限或资产折旧指标偏弱",
    "region_rating_client": "所在区域综合信用风险评级偏高",
    "region_rating_client_w_city": "所在城市区域综合信用评级偏高",
    "region_population_relative": "所在区域经济活跃度指标偏弱",
    "obs_30_cnt_social_circle": "关联样本历史观察逾期记录较多",
    "def_30_cnt_social_circle": "关联样本历史违约记录偏高",
    "amt_req_credit_bureau_mon": "近一个月征信查询次数偏多",
    "amt_req_credit_bureau_qrt": "近一季度征信查询次数偏多",
    "amt_req_credit_bureau_year": "近一年征信查询次数偏多",
    "has_bureau_history": "外部征信历史记录覆盖度不足",
    "bureau_loan_count": "历史征信借贷笔数结构偏高",
    "bureau_days_credit_max": "近期新增外部征信借款间隔过短",
    "bureau_days_credit_min": "征信信用历史长度较短",
    "bureau_days_credit_mean": "外部征信记录平均账龄较短",
    "bureau_overdue_loan_count": "历史外部征信存在逾期借贷记录",
    "bureau_max_day_overdue": "历史外部征信最高逾期天数偏高",
    "bureau_credit_sum_total": "外部征信历史授信总额结构偏高",
    "bureau_debt_sum_total": "外部征信未结清负债总额偏高",
    "bureau_debt_to_credit_ratio": "外部征信负债授信使用率偏高",
    "bureau_overdue_to_credit_ratio": "外部征信逾期金额占比偏高",
    "bureau_prolong_sum": "外部征信历史展期次数偏多",
    "has_bureau_balance_history": "征信月度还款表现记录覆盖不足",
    "bb_bureau_count": "征信月度跟踪账户结构偏弱",
    "bb_valid_month_sum": "征信有效正常还款观察月数偏少",
    "bb_overdue_month_sum": "征信月度历史逾期月数偏多",
    "bb_cx_month_sum": "征信结清或无状态月份结构偏弱",
    "bb_overdue_month_ratio": "征信月度历史逾期月份占比偏高",
    "bb_ever_overdue_bureau_ratio": "历史曾逾期征信账户占比偏高",
    "has_prev_app_history": "本机构历史信贷申请记录较少",
    "prev_app_count": "历史重复申请频次偏高",
    "prev_refused_count": "历史信贷申请被拒次数偏多",
    "prev_refused_ratio": "历史信贷申请拒绝比例偏高",
    "prev_approved_ratio": "历史信贷申请获批比例偏低",
    "prev_amt_application_mean": "历史申请金额水平结构偏弱",
    "prev_credit_to_app_ratio": "历史实际授信与申请金额比例偏弱",
    "prev_days_decision_max": "距离最近一次历史信贷审批间隔过短",
    "has_pos_history": "消费分期历史履约记录覆盖不足",
    "pos_contract_count": "历史消费分期合同结构偏弱",
    "pos_max_dpd": "历史消费分期最高逾期天数偏高",
    "pos_max_dpd_def": "历史消费分期容差后最高逾期天数偏高",
    "pos_dpd_contract_ratio": "历史消费分期曾逾期合同占比偏高",
    "pos_months_count": "历史消费分期履约观察月数偏少",
    "has_cc_history": "信用卡循环额度履约记录覆盖不足",
    "cc_month_count": "信用卡历史履约观察月数偏少",
    "cc_utilization_ratio": "信用卡额度使用率偏高",
    "cc_max_dpd": "信用卡历史最高逾期天数偏高",
    "cc_dpd_month_ratio": "信用卡历史逾期月份占比偏高",
    "cc_drawings_mean": "信用卡月均支用水平偏高",
    "has_inst_history": "历史分期还款履约记录覆盖不足",
    "inst_due_count": "历史到期分期履约期数较少",
    "inst_underpaid_count": "历史分期未足额还款期数偏多",
    "inst_underpaid_ratio": "历史分期到期欠付率偏高",
    "inst_paid_to_due_ratio": "历史分期实付金额与应付金额比偏低",
    "inst_late_ratio": "历史分期逾期实付期数占比偏高",
    "inst_due_amt_sum": "历史分期累计应付金额结构偏弱",
    "inst_paid_amt_sum": "历史分期累计实付金额结构偏弱",
    "name_contract_type": "所申请信贷产品类型对应历史违约风险较高",
    "flag_own_car": "自有资产佐证信息（车辆）相对较弱",
    "flag_own_realty": "自有资产佐证信息（房产）相对较弱",
    "name_income_type": "申报收入来源类型对应历史稳定性偏弱",
    "name_education_type": "申报背景与历史履约统计分组风险偏高",
    "name_housing_type": "居住稳定性类型对应历史履约风险偏高",
    "cnt_children": "家庭抚养负担相关财务支出压力偏高",
}


def build_approved_reason_dict(reason_code_map: dict[str, str]) -> dict[str, dict[str, str]]:
    """Build versioned approved reason dictionary keyed by reason code."""
    out: dict[str, dict[str, str]] = {}
    for feat, code in reason_code_map.items():
        label = FEATURE_LABEL_ZH.get(feat, f"评分卡风控评估因子（{code}）表现弱于基准最优分箱")
        out[code] = {
            "code": code,
            "feature": feat,
            "label_zh": label,
            "reason_dict_version": REASON_DICT_VERSION,
        }
    return out


def render_chinese_notice(
    intent: str,
    decision: str,
    score_data: dict[str, Any],
    policy_data: dict[str, Any],
    reasons: list[ApprovedReasonItem],
) -> tuple[str, str]:
    """Server-side deterministic Chinese notice renderer & next_step generator."""
    pts = score_data["scorecard_points"]
    pd_val = score_data["pd_scorecard"]
    grade = score_data["risk_grade"]
    lim_mult = score_data["credit_limit_multiplier"]
    prc_mult = score_data["pricing_multiplier"]
    apr = score_data.get("apr")
    rej_pd = policy_data["reject_pd"]
    rej_cut = policy_data.get("reject_score_cutoff")

    if intent == "reject_explanation":
        reason_lines = "；".join(
            f"{i + 1}. [{r.code}] {r.label_zh}（当前分箱得分 {r.points} 分，较最优支持分箱 {r.reference_points} 分低 {r.points_lost} 分）"
            for i, r in enumerate(reasons)
        )
        cut_str = f"（对应可达拒贷分界 {rej_cut} 分）" if rej_cut is not None else ""
        notice = (
            f"【信贷审批结果说明（拒贷理由码演示模板）】本次申请综合评分卡得分 {pts} 分，"
            f"校准违约概率 {pd_val:.2%}，风险等级 {grade} 档，达到策略风险门槛 {rej_pd:.2%}{cut_str}，"
            f"系统给出拒贷（REJECT）结论且未提供报价。"
            f"主要评分差距因素（按相对最优支持分箱扣分排序，均为综合评估组成，不代表单一因素必然导致拒贷）：{reason_lines}。"
            f"注：本说明仅用于拒贷理由码工程演示（未完成法规与公平认证），不含任何受保护个人属性归因。"
        )
        next_step = "如您认为信用信息存在更新或补充材料，可在 30 日内通过人工复核渠道申请复议，或在改善履约记录后重新提交申请。"
        return notice, next_step

    # limit_explanation (APPROVE or REVIEW)
    apr_str = f"{apr:.2%}" if apr is not None else "待人工复核确认"
    if decision == "REVIEW":
        action_desc = (
            f"进入人工复核（REVIEW），参考授信额度系数为 {lim_mult:.2f}、参考定价系数为 {prc_mult:.2f}（参考年利率 {apr_str}，仅作待审建议，不自动放款）"
        )
        next_step = "请等待人工复核团队核验收入及负债证明，复核期间不自动放款；可补充材料以支持授信评估。"
    else:
        action_desc = (
            f"通过审批（APPROVE），核定授信额度系数为 {lim_mult:.2f}、定价系数为 {prc_mult:.2f}（年利率 {apr_str}）"
        )
        next_step = "您可在核定额度系数与利率方案下确认签约，或通过人工复核渠道咨询额度评估细则。"

    reason_suffix = ""
    if reasons:
        reason_lines = "；".join(
            f"{i + 1}. [{r.code}] {r.label_zh}（当前得分 {r.points} 分，较最优分箱差距 {r.points_lost} 分）"
            for i, r in enumerate(reasons)
        )
        reason_suffix = f"影响额度与定价档位的主要评分差距项：{reason_lines}。"

    notice = (
        f"【额度与定价评估说明（拒贷理由码演示模板）】本次申请综合评分卡得分 {pts} 分，"
        f"校准违约概率 {pd_val:.2%}，评定为 {grade} 档，当前决策状态为{action_desc}。"
        f"{reason_suffix}"
        f"注：上述结论完全依据策略版本 {policy_data['policy_version']} 与评分卡规则生成（未完成法规与公平认证），不含受保护属性归因。"
    )
    return notice, next_step
