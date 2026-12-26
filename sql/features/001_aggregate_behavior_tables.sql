-- Feature aggregation layer: 6 behavior tables aggregated independently to UNIQUE(sk_id_curr)
-- with strict point-in-time filtering and two-stage anti-fanout aggregation.
-- Raw one-to-many detail tables are NEVER joined directly to each other.

-- 1. bureau.csv (DAYS_CREDIT < 0)
DROP TABLE IF EXISTS staging.agg_bureau CASCADE;
CREATE TABLE staging.agg_bureau AS
SELECT
    b.sk_id_curr,
    1::SMALLINT AS has_bureau_history,
    COUNT(*)::INTEGER AS bureau_loan_count,
    MAX(b.days_credit)::DOUBLE PRECISION AS bureau_days_credit_max,
    MIN(b.days_credit)::DOUBLE PRECISION AS bureau_days_credit_min,
    AVG(b.days_credit)::DOUBLE PRECISION AS bureau_days_credit_mean,
    SUM(CASE WHEN COALESCE(b.credit_day_overdue, 0) > 0 THEN 1 ELSE 0 END)::INTEGER AS bureau_overdue_loan_count,
    MAX(COALESCE(b.credit_day_overdue, 0))::DOUBLE PRECISION AS bureau_max_day_overdue,
    SUM(COALESCE(b.amt_credit_sum, 0.0))::DOUBLE PRECISION AS bureau_credit_sum_total,
    SUM(COALESCE(b.amt_credit_sum_debt, 0.0))::DOUBLE PRECISION AS bureau_debt_sum_total,
    CASE
        WHEN SUM(COALESCE(b.amt_credit_sum, 0.0)) > 0
        THEN SUM(COALESCE(b.amt_credit_sum_debt, 0.0)) / SUM(COALESCE(b.amt_credit_sum, 0.0))
        ELSE NULL
    END AS bureau_debt_to_credit_ratio,
    CASE
        WHEN SUM(COALESCE(b.amt_credit_sum, 0.0)) > 0
        THEN SUM(COALESCE(b.amt_credit_sum_overdue, 0.0)) / SUM(COALESCE(b.amt_credit_sum, 0.0))
        ELSE NULL
    END AS bureau_overdue_to_credit_ratio,
    SUM(COALESCE(b.cnt_credit_prolong, 0))::INTEGER AS bureau_prolong_sum
FROM raw.bureau b
INNER JOIN staging.application_universe u ON b.sk_id_curr = u.sk_id_curr
WHERE b.days_credit < 0
GROUP BY b.sk_id_curr;

ALTER TABLE staging.agg_bureau ADD CONSTRAINT uq_agg_bureau_curr UNIQUE (sk_id_curr);

-- 2. bureau_balance.csv (MONTHS_BALANCE < 0, two-stage: SK_ID_BUREAU -> SK_ID_CURR)
DROP TABLE IF EXISTS staging.agg_bureau_balance CASCADE;
CREATE TABLE staging.agg_bureau_balance AS
WITH stage1_bureau AS (
    SELECT
        bb.sk_id_bureau,
        SUM(CASE WHEN bb.status IN ('1', '2', '3', '4', '5') THEN 1 ELSE 0 END)::INTEGER AS overdue_months,
        SUM(CASE WHEN bb.status = '0' THEN 1 ELSE 0 END)::INTEGER AS normal_months,
        SUM(CASE WHEN bb.status IN ('0', '1', '2', '3', '4', '5') THEN 1 ELSE 0 END)::INTEGER AS valid_months,
        SUM(CASE WHEN bb.status IN ('C', 'X') THEN 1 ELSE 0 END)::INTEGER AS cx_months
    FROM raw.bureau_balance bb
    INNER JOIN staging.bureau_key_map m ON bb.sk_id_bureau = m.sk_id_bureau
    WHERE bb.months_balance < 0
    GROUP BY bb.sk_id_bureau
)
SELECT
    m.sk_id_curr,
    1::SMALLINT AS has_bureau_balance_history,
    COUNT(*)::INTEGER AS bb_bureau_count,
    SUM(s1.valid_months)::INTEGER AS bb_valid_month_sum,
    SUM(s1.overdue_months)::INTEGER AS bb_overdue_month_sum,
    SUM(s1.cx_months)::INTEGER AS bb_cx_month_sum,
    CASE
        WHEN SUM(s1.valid_months) > 0
        THEN SUM(s1.overdue_months)::DOUBLE PRECISION / SUM(s1.valid_months)::DOUBLE PRECISION
        ELSE NULL
    END AS bb_overdue_month_ratio,
    CASE
        WHEN COUNT(*) > 0
        THEN SUM(CASE WHEN s1.overdue_months > 0 THEN 1 ELSE 0 END)::DOUBLE PRECISION / COUNT(*)::DOUBLE PRECISION
        ELSE NULL
    END AS bb_ever_overdue_bureau_ratio
FROM stage1_bureau s1
INNER JOIN staging.bureau_key_map m ON s1.sk_id_bureau = m.sk_id_bureau
GROUP BY m.sk_id_curr;

ALTER TABLE staging.agg_bureau_balance ADD CONSTRAINT uq_agg_bb_curr UNIQUE (sk_id_curr);

-- 3. previous_application.csv (DAYS_DECISION < 0)
DROP TABLE IF EXISTS staging.agg_previous_application CASCADE;
CREATE TABLE staging.agg_previous_application AS
SELECT
    p.sk_id_curr,
    1::SMALLINT AS has_prev_app_history,
    COUNT(*)::INTEGER AS prev_app_count,
    SUM(CASE WHEN p.name_contract_status = 'Refused' THEN 1 ELSE 0 END)::INTEGER AS prev_refused_count,
    SUM(CASE WHEN p.name_contract_status = 'Refused' THEN 1 ELSE 0 END)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS prev_refused_ratio,
    SUM(CASE WHEN p.name_contract_status = 'Approved' THEN 1 ELSE 0 END)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS prev_approved_ratio,
    AVG(p.amt_application)::DOUBLE PRECISION AS prev_amt_application_mean,
    CASE
        WHEN SUM(COALESCE(p.amt_application, 0.0)) > 0
        THEN SUM(COALESCE(p.amt_credit, 0.0)) / SUM(COALESCE(p.amt_application, 0.0))
        ELSE NULL
    END AS prev_credit_to_app_ratio,
    MAX(p.days_decision)::DOUBLE PRECISION AS prev_days_decision_max
FROM raw.previous_application p
INNER JOIN staging.application_universe u ON p.sk_id_curr = u.sk_id_curr
WHERE p.days_decision < 0
GROUP BY p.sk_id_curr;

ALTER TABLE staging.agg_previous_application ADD CONSTRAINT uq_agg_prev_curr UNIQUE (sk_id_curr);

-- 4. POS_CASH_balance.csv (MONTHS_BALANCE < 0, two-stage: contract -> applicant)
DROP TABLE IF EXISTS staging.agg_pos_cash CASCADE;
CREATE TABLE staging.agg_pos_cash AS
WITH stage1_contract AS (
    SELECT
        pos.sk_id_curr,
        pos.sk_id_prev,
        MAX(COALESCE(pos.sk_dpd, 0)) AS contract_max_dpd,
        MAX(COALESCE(pos.sk_dpd_def, 0)) AS contract_max_dpd_def,
        COUNT(*) AS contract_months
    FROM raw.pos_cash_balance pos
    INNER JOIN staging.application_universe u ON pos.sk_id_curr = u.sk_id_curr
    WHERE pos.months_balance < 0
    GROUP BY pos.sk_id_curr, pos.sk_id_prev
)
SELECT
    sk_id_curr,
    1::SMALLINT AS has_pos_history,
    COUNT(*)::INTEGER AS pos_contract_count,
    MAX(contract_max_dpd)::DOUBLE PRECISION AS pos_max_dpd,
    MAX(contract_max_dpd_def)::DOUBLE PRECISION AS pos_max_dpd_def,
    SUM(CASE WHEN contract_max_dpd > 0 THEN 1 ELSE 0 END)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS pos_dpd_contract_ratio,
    SUM(contract_months)::INTEGER AS pos_months_count
FROM stage1_contract
GROUP BY sk_id_curr;

ALTER TABLE staging.agg_pos_cash ADD CONSTRAINT uq_agg_pos_curr UNIQUE (sk_id_curr);

-- 5. credit_card_balance.csv (MONTHS_BALANCE < 0; utilization strictly on limit>0 & non-null balance)
DROP TABLE IF EXISTS staging.agg_credit_card CASCADE;
CREATE TABLE staging.agg_credit_card AS
SELECT
    cc.sk_id_curr,
    1::SMALLINT AS has_cc_history,
    COUNT(*)::INTEGER AS cc_month_count,
    CASE
        WHEN SUM(CASE WHEN cc.amt_credit_limit_actual > 0 AND cc.amt_balance IS NOT NULL THEN cc.amt_credit_limit_actual ELSE 0.0 END) > 0
        THEN SUM(CASE WHEN cc.amt_credit_limit_actual > 0 AND cc.amt_balance IS NOT NULL THEN cc.amt_balance ELSE 0.0 END)
             / SUM(CASE WHEN cc.amt_credit_limit_actual > 0 AND cc.amt_balance IS NOT NULL THEN cc.amt_credit_limit_actual ELSE 0.0 END)
        ELSE NULL
    END AS cc_utilization_ratio,
    MAX(COALESCE(cc.sk_dpd, 0))::DOUBLE PRECISION AS cc_max_dpd,
    SUM(CASE WHEN COALESCE(cc.sk_dpd, 0) > 0 THEN 1 ELSE 0 END)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS cc_dpd_month_ratio,
    AVG(cc.amt_drawings_current)::DOUBLE PRECISION AS cc_drawings_mean
FROM raw.credit_card_balance cc
INNER JOIN staging.application_universe u ON cc.sk_id_curr = u.sk_id_curr
WHERE cc.months_balance < 0
GROUP BY cc.sk_id_curr;

ALTER TABLE staging.agg_credit_card ADD CONSTRAINT uq_agg_cc_curr UNIQUE (sk_id_curr);

-- 6. installments_payments.csv (DAYS_INSTALMENT < 0; merge split payments by instalment key;
--    ONLY accumulate payments with DAYS_ENTRY_PAYMENT < 0; count AMT_INSTALMENT once per instalment)
DROP TABLE IF EXISTS staging.agg_installments CASCADE;
CREATE TABLE staging.agg_installments AS
WITH stage1_instalment AS (
    SELECT
        ip.sk_id_curr,
        ip.sk_id_prev,
        COALESCE(ip.num_instalment_version, -1) AS num_instalment_version,
        ip.num_instalment_number,
        MAX(COALESCE(ip.amt_instalment, 0.0)) AS due_amt,
        SUM(
            CASE
                WHEN ip.days_entry_payment IS NOT NULL AND ip.days_entry_payment < 0
                THEN COALESCE(ip.amt_payment, 0.0)
                ELSE 0.0
            END
        ) AS paid_amt,
        MAX(
            CASE
                WHEN ip.days_entry_payment IS NOT NULL
                 AND ip.days_entry_payment < 0
                 AND ip.days_entry_payment > ip.days_instalment
                THEN 1 ELSE 0
            END
        ) AS is_late_paid
    FROM raw.installments_payments ip
    INNER JOIN staging.application_universe u ON ip.sk_id_curr = u.sk_id_curr
    WHERE ip.days_instalment < 0
    GROUP BY
        ip.sk_id_curr,
        ip.sk_id_prev,
        COALESCE(ip.num_instalment_version, -1),
        ip.num_instalment_number
)
SELECT
    sk_id_curr,
    1::SMALLINT AS has_inst_history,
    COUNT(*)::INTEGER AS inst_due_count,
    SUM(CASE WHEN due_amt > 0 AND paid_amt < due_amt - 1e-4 THEN 1 ELSE 0 END)::INTEGER AS inst_underpaid_count,
    SUM(CASE WHEN due_amt > 0 AND paid_amt < due_amt - 1e-4 THEN 1 ELSE 0 END)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS inst_underpaid_ratio,
    CASE
        WHEN SUM(due_amt) > 0 THEN SUM(paid_amt) / SUM(due_amt)
        ELSE NULL
    END AS inst_paid_to_due_ratio,
    SUM(is_late_paid)::DOUBLE PRECISION / NULLIF(COUNT(*), 0) AS inst_late_ratio,
    SUM(due_amt)::DOUBLE PRECISION AS inst_due_amt_sum,
    SUM(paid_amt)::DOUBLE PRECISION AS inst_paid_amt_sum
FROM stage1_instalment
GROUP BY sk_id_curr;

ALTER TABLE staging.agg_installments ADD CONSTRAINT uq_agg_inst_curr UNIQUE (sk_id_curr);
