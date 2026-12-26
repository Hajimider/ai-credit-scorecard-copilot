-- Atomic build of credit.fact_application_features and isolated credit.application_labels
-- with strict zero-fanout and 100% main-table key preservation checks.

TRUNCATE TABLE credit.application_labels, credit.fact_application_features;

INSERT INTO credit.fact_application_features (
    sk_id_curr, feature_version,
    name_contract_type, flag_own_car, flag_own_realty, cnt_children,
    amt_income_total, amt_credit, amt_annuity, amt_goods_price,
    name_income_type, name_education_type, name_housing_type,
    region_population_relative, days_employed_clean, days_employed_anomaly_flag, employed_years,
    days_registration, days_id_publish, own_car_age,
    region_rating_client, region_rating_client_w_city,
    ext_source_1, ext_source_2, ext_source_3, ext_source_mean, ext_source_min, ext_source_count,
    obs_30_cnt_social_circle, def_30_cnt_social_circle, days_last_phone_change,
    amt_req_credit_bureau_mon, amt_req_credit_bureau_qrt, amt_req_credit_bureau_year,
    credit_to_income_ratio, annuity_to_income_ratio, credit_to_annuity_ratio, credit_to_goods_ratio,
    has_bureau_history, bureau_loan_count, bureau_days_credit_max, bureau_days_credit_min,
    bureau_days_credit_mean, bureau_overdue_loan_count, bureau_max_day_overdue,
    bureau_credit_sum_total, bureau_debt_sum_total, bureau_debt_to_credit_ratio,
    bureau_overdue_to_credit_ratio, bureau_prolong_sum,
    has_bureau_balance_history, bb_bureau_count, bb_valid_month_sum, bb_overdue_month_sum,
    bb_cx_month_sum, bb_overdue_month_ratio, bb_ever_overdue_bureau_ratio,
    has_prev_app_history, prev_app_count, prev_refused_count, prev_refused_ratio,
    prev_approved_ratio, prev_amt_application_mean, prev_credit_to_app_ratio, prev_days_decision_max,
    has_pos_history, pos_contract_count, pos_max_dpd, pos_max_dpd_def, pos_dpd_contract_ratio, pos_months_count,
    has_cc_history, cc_month_count, cc_utilization_ratio, cc_max_dpd, cc_dpd_month_ratio, cc_drawings_mean,
    has_inst_history, inst_due_count, inst_underpaid_count, inst_underpaid_ratio,
    inst_paid_to_due_ratio, inst_late_ratio, inst_due_amt_sum, inst_paid_amt_sum
)
SELECT
    a.sk_id_curr,
    'v1.0.0' AS feature_version,
    a.name_contract_type, a.flag_own_car, a.flag_own_realty, a.cnt_children,
    a.amt_income_total, a.amt_credit, a.amt_annuity, a.amt_goods_price,
    a.name_income_type, a.name_education_type, a.name_housing_type,
    a.region_population_relative, a.days_employed_clean, a.days_employed_anomaly_flag, a.employed_years,
    a.days_registration, a.days_id_publish, a.own_car_age,
    a.region_rating_client, a.region_rating_client_w_city,
    a.ext_source_1, a.ext_source_2, a.ext_source_3, a.ext_source_mean, a.ext_source_min, a.ext_source_count,
    a.obs_30_cnt_social_circle, a.def_30_cnt_social_circle, a.days_last_phone_change,
    a.amt_req_credit_bureau_mon, a.amt_req_credit_bureau_qrt, a.amt_req_credit_bureau_year,
    a.credit_to_income_ratio, a.annuity_to_income_ratio, a.credit_to_annuity_ratio, a.credit_to_goods_ratio,
    COALESCE(b.has_bureau_history, 0),
    COALESCE(b.bureau_loan_count, 0),
    b.bureau_days_credit_max,
    b.bureau_days_credit_min,
    b.bureau_days_credit_mean,
    COALESCE(b.bureau_overdue_loan_count, 0),
    b.bureau_max_day_overdue,
    COALESCE(b.bureau_credit_sum_total, 0.0),
    COALESCE(b.bureau_debt_sum_total, 0.0),
    b.bureau_debt_to_credit_ratio,
    b.bureau_overdue_to_credit_ratio,
    COALESCE(b.bureau_prolong_sum, 0),
    COALESCE(bb.has_bureau_balance_history, 0),
    COALESCE(bb.bb_bureau_count, 0),
    COALESCE(bb.bb_valid_month_sum, 0),
    COALESCE(bb.bb_overdue_month_sum, 0),
    COALESCE(bb.bb_cx_month_sum, 0),
    bb.bb_overdue_month_ratio,
    bb.bb_ever_overdue_bureau_ratio,
    COALESCE(p.has_prev_app_history, 0),
    COALESCE(p.prev_app_count, 0),
    COALESCE(p.prev_refused_count, 0),
    p.prev_refused_ratio,
    p.prev_approved_ratio,
    p.prev_amt_application_mean,
    p.prev_credit_to_app_ratio,
    p.prev_days_decision_max,
    COALESCE(pos.has_pos_history, 0),
    COALESCE(pos.pos_contract_count, 0),
    pos.pos_max_dpd,
    pos.pos_max_dpd_def,
    pos.pos_dpd_contract_ratio,
    COALESCE(pos.pos_months_count, 0),
    COALESCE(cc.has_cc_history, 0),
    COALESCE(cc.cc_month_count, 0),
    cc.cc_utilization_ratio,
    cc.cc_max_dpd,
    cc.cc_dpd_month_ratio,
    cc.cc_drawings_mean,
    COALESCE(ip.has_inst_history, 0),
    COALESCE(ip.inst_due_count, 0),
    COALESCE(ip.inst_underpaid_count, 0),
    ip.inst_underpaid_ratio,
    ip.inst_paid_to_due_ratio,
    ip.inst_late_ratio,
    COALESCE(ip.inst_due_amt_sum, 0.0),
    COALESCE(ip.inst_paid_amt_sum, 0.0)
FROM staging.application_base a
LEFT JOIN staging.agg_bureau b ON a.sk_id_curr = b.sk_id_curr
LEFT JOIN staging.agg_bureau_balance bb ON a.sk_id_curr = bb.sk_id_curr
LEFT JOIN staging.agg_previous_application p ON a.sk_id_curr = p.sk_id_curr
LEFT JOIN staging.agg_pos_cash pos ON a.sk_id_curr = pos.sk_id_curr
LEFT JOIN staging.agg_credit_card cc ON a.sk_id_curr = cc.sk_id_curr
LEFT JOIN staging.agg_installments ip ON a.sk_id_curr = ip.sk_id_curr;

-- Zero-fanout & 100% key preservation gate
DO $$
DECLARE
    n_univ BIGINT;
    n_fact BIGINT;
    n_distinct BIGINT;
    n_diff BIGINT;
BEGIN
    SELECT COUNT(*) INTO n_univ FROM staging.application_universe;
    SELECT COUNT(*), COUNT(DISTINCT sk_id_curr) INTO n_fact, n_distinct FROM credit.fact_application_features;
    SELECT COUNT(*) INTO n_diff FROM (
        SELECT sk_id_curr FROM staging.application_universe
        EXCEPT
        SELECT sk_id_curr FROM credit.fact_application_features
        UNION ALL
        SELECT sk_id_curr FROM credit.fact_application_features
        EXCEPT
        SELECT sk_id_curr FROM staging.application_universe
    ) d;

    IF n_fact <> n_distinct OR n_fact <> n_univ OR n_diff <> 0 THEN
        RAISE EXCEPTION 'Fact table reconciliation failed: univ=%, fact=%, distinct=%, diff=%',
            n_univ, n_fact, n_distinct, n_diff;
    END IF;
END $$;

INSERT INTO credit.application_labels (sk_id_curr, target, age_band, contract_type)
SELECT sk_id_curr, target, age_band, contract_type
FROM staging.application_universe;
