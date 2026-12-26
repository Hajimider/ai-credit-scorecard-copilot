-- PostgreSQL 18 schema initialization: raw lineage, staging, credit feature store,
-- isolated label/audit tables, model release registry, and transactional decision audit log.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS credit;

-- Raw ingestion tables (preserve source row number and file digest; never blindly deduplicate)
CREATE TABLE IF NOT EXISTS raw.application_train (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_curr BIGINT NOT NULL,
    target SMALLINT NOT NULL CHECK (target IN (0, 1)),
    name_contract_type TEXT,
    code_gender TEXT,
    flag_own_car TEXT,
    flag_own_realty TEXT,
    cnt_children INTEGER,
    amt_income_total DOUBLE PRECISION,
    amt_credit DOUBLE PRECISION,
    amt_annuity DOUBLE PRECISION,
    amt_goods_price DOUBLE PRECISION,
    name_income_type TEXT,
    name_education_type TEXT,
    name_family_status TEXT,
    name_housing_type TEXT,
    region_population_relative DOUBLE PRECISION,
    days_birth INTEGER,
    days_employed INTEGER,
    days_registration DOUBLE PRECISION,
    days_id_publish INTEGER,
    own_car_age DOUBLE PRECISION,
    region_rating_client INTEGER,
    region_rating_client_w_city INTEGER,
    ext_source_1 DOUBLE PRECISION,
    ext_source_2 DOUBLE PRECISION,
    ext_source_3 DOUBLE PRECISION,
    obs_30_cnt_social_circle DOUBLE PRECISION,
    def_30_cnt_social_circle DOUBLE PRECISION,
    days_last_phone_change DOUBLE PRECISION,
    amt_req_credit_bureau_mon DOUBLE PRECISION,
    amt_req_credit_bureau_qrt DOUBLE PRECISION,
    amt_req_credit_bureau_year DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS raw.bureau (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_curr BIGINT,
    sk_id_bureau BIGINT,
    days_credit INTEGER,
    credit_day_overdue INTEGER,
    amt_credit_sum DOUBLE PRECISION,
    amt_credit_sum_debt DOUBLE PRECISION,
    amt_credit_sum_overdue DOUBLE PRECISION,
    cnt_credit_prolong INTEGER
);

CREATE TABLE IF NOT EXISTS raw.bureau_balance (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_bureau BIGINT,
    months_balance INTEGER,
    status TEXT
);

CREATE TABLE IF NOT EXISTS raw.previous_application (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_prev BIGINT,
    sk_id_curr BIGINT,
    days_decision INTEGER,
    name_contract_status TEXT,
    amt_application DOUBLE PRECISION,
    amt_credit DOUBLE PRECISION,
    amt_annuity DOUBLE PRECISION,
    cnt_payment DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS raw.pos_cash_balance (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_prev BIGINT,
    sk_id_curr BIGINT,
    months_balance INTEGER,
    sk_dpd INTEGER,
    sk_dpd_def INTEGER,
    cnt_instalment_future DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS raw.credit_card_balance (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_prev BIGINT,
    sk_id_curr BIGINT,
    months_balance INTEGER,
    amt_balance DOUBLE PRECISION,
    amt_credit_limit_actual DOUBLE PRECISION,
    sk_dpd INTEGER,
    sk_dpd_def INTEGER,
    amt_drawings_current DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS raw.installments_payments (
    _source_row_num BIGINT NOT NULL,
    _source_digest TEXT NOT NULL,
    sk_id_prev BIGINT,
    sk_id_curr BIGINT,
    num_instalment_version DOUBLE PRECISION,
    num_instalment_number INTEGER,
    days_instalment DOUBLE PRECISION,
    days_entry_payment DOUBLE PRECISION,
    amt_instalment DOUBLE PRECISION,
    amt_payment DOUBLE PRECISION
);

-- Feature dictionary & lineage metadata
CREATE TABLE IF NOT EXISTS credit.feature_registry (
    feature_name TEXT PRIMARY KEY,
    source_table TEXT NOT NULL,
    cutoff_rule TEXT NOT NULL,
    unit TEXT NOT NULL,
    missing_semantics TEXT NOT NULL,
    sql_version TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Application-level serving feature table: STRICTLY NO TARGET AND NO PROTECTED ATTRIBUTES
CREATE TABLE IF NOT EXISTS credit.fact_application_features (
    sk_id_curr BIGINT PRIMARY KEY,
    feature_version TEXT NOT NULL,
    name_contract_type TEXT,
    flag_own_car TEXT,
    flag_own_realty TEXT,
    cnt_children DOUBLE PRECISION,
    amt_income_total DOUBLE PRECISION,
    amt_credit DOUBLE PRECISION,
    amt_annuity DOUBLE PRECISION,
    amt_goods_price DOUBLE PRECISION,
    name_income_type TEXT,
    name_education_type TEXT,
    name_housing_type TEXT,
    region_population_relative DOUBLE PRECISION,
    days_employed_clean DOUBLE PRECISION,
    days_employed_anomaly_flag SMALLINT NOT NULL DEFAULT 0,
    employed_years DOUBLE PRECISION,
    days_registration DOUBLE PRECISION,
    days_id_publish DOUBLE PRECISION,
    own_car_age DOUBLE PRECISION,
    region_rating_client DOUBLE PRECISION,
    region_rating_client_w_city DOUBLE PRECISION,
    ext_source_1 DOUBLE PRECISION,
    ext_source_2 DOUBLE PRECISION,
    ext_source_3 DOUBLE PRECISION,
    ext_source_mean DOUBLE PRECISION,
    ext_source_min DOUBLE PRECISION,
    ext_source_count INTEGER NOT NULL DEFAULT 0,
    obs_30_cnt_social_circle DOUBLE PRECISION,
    def_30_cnt_social_circle DOUBLE PRECISION,
    days_last_phone_change DOUBLE PRECISION,
    amt_req_credit_bureau_mon DOUBLE PRECISION,
    amt_req_credit_bureau_qrt DOUBLE PRECISION,
    amt_req_credit_bureau_year DOUBLE PRECISION,
    credit_to_income_ratio DOUBLE PRECISION,
    annuity_to_income_ratio DOUBLE PRECISION,
    credit_to_annuity_ratio DOUBLE PRECISION,
    credit_to_goods_ratio DOUBLE PRECISION,
    has_bureau_history SMALLINT NOT NULL DEFAULT 0,
    bureau_loan_count INTEGER NOT NULL DEFAULT 0,
    bureau_days_credit_max DOUBLE PRECISION,
    bureau_days_credit_min DOUBLE PRECISION,
    bureau_days_credit_mean DOUBLE PRECISION,
    bureau_overdue_loan_count INTEGER NOT NULL DEFAULT 0,
    bureau_max_day_overdue DOUBLE PRECISION,
    bureau_credit_sum_total DOUBLE PRECISION NOT NULL DEFAULT 0,
    bureau_debt_sum_total DOUBLE PRECISION NOT NULL DEFAULT 0,
    bureau_debt_to_credit_ratio DOUBLE PRECISION,
    bureau_overdue_to_credit_ratio DOUBLE PRECISION,
    bureau_prolong_sum INTEGER NOT NULL DEFAULT 0,
    has_bureau_balance_history SMALLINT NOT NULL DEFAULT 0,
    bb_bureau_count INTEGER NOT NULL DEFAULT 0,
    bb_valid_month_sum INTEGER NOT NULL DEFAULT 0,
    bb_overdue_month_sum INTEGER NOT NULL DEFAULT 0,
    bb_cx_month_sum INTEGER NOT NULL DEFAULT 0,
    bb_overdue_month_ratio DOUBLE PRECISION,
    bb_ever_overdue_bureau_ratio DOUBLE PRECISION,
    has_prev_app_history SMALLINT NOT NULL DEFAULT 0,
    prev_app_count INTEGER NOT NULL DEFAULT 0,
    prev_refused_count INTEGER NOT NULL DEFAULT 0,
    prev_refused_ratio DOUBLE PRECISION,
    prev_approved_ratio DOUBLE PRECISION,
    prev_amt_application_mean DOUBLE PRECISION,
    prev_credit_to_app_ratio DOUBLE PRECISION,
    prev_days_decision_max DOUBLE PRECISION,
    has_pos_history SMALLINT NOT NULL DEFAULT 0,
    pos_contract_count INTEGER NOT NULL DEFAULT 0,
    pos_max_dpd DOUBLE PRECISION,
    pos_max_dpd_def DOUBLE PRECISION,
    pos_dpd_contract_ratio DOUBLE PRECISION,
    pos_months_count INTEGER NOT NULL DEFAULT 0,
    has_cc_history SMALLINT NOT NULL DEFAULT 0,
    cc_month_count INTEGER NOT NULL DEFAULT 0,
    cc_utilization_ratio DOUBLE PRECISION,
    cc_max_dpd DOUBLE PRECISION,
    cc_dpd_month_ratio DOUBLE PRECISION,
    cc_drawings_mean DOUBLE PRECISION,
    has_inst_history SMALLINT NOT NULL DEFAULT 0,
    inst_due_count INTEGER NOT NULL DEFAULT 0,
    inst_underpaid_count INTEGER NOT NULL DEFAULT 0,
    inst_underpaid_ratio DOUBLE PRECISION,
    inst_paid_to_due_ratio DOUBLE PRECISION,
    inst_late_ratio DOUBLE PRECISION,
    inst_due_amt_sum DOUBLE PRECISION NOT NULL DEFAULT 0,
    inst_paid_amt_sum DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Isolated label & subgroup audit table (NEVER joined into online serving view)
CREATE TABLE IF NOT EXISTS credit.application_labels (
    sk_id_curr BIGINT PRIMARY KEY REFERENCES credit.fact_application_features(sk_id_curr),
    target SMALLINT NOT NULL CHECK (target IN (0, 1)),
    split_name TEXT,
    age_band TEXT,
    income_quartile TEXT,
    contract_type TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Per-table reconciliation audit log
CREATE TABLE IF NOT EXISTS credit.reconciliation_log (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    table_name TEXT NOT NULL,
    raw_rows BIGINT NOT NULL,
    null_key_rows BIGINT NOT NULL,
    orphan_key_rows BIGINT NOT NULL,
    future_excluded_rows BIGINT NOT NULL,
    retained_rows BIGINT NOT NULL,
    unique_sk_id_curr BIGINT NOT NULL,
    join_step_rows BIGINT,
    join_step_unique_keys BIGINT,
    symmetric_key_diff BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Published model release registry
CREATE TABLE IF NOT EXISTS credit.model_releases (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    manifest_relpath TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Transactional decision audit & idempotency log
CREATE TABLE IF NOT EXISTS credit.decision_audit_log (
    trace_id TEXT PRIMARY KEY,
    request_id TEXT UNIQUE NOT NULL,
    request_hash TEXT NOT NULL,
    application_id BIGINT NOT NULL,
    feature_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    run_id TEXT NOT NULL,
    scorecard_points INTEGER NOT NULL,
    pd_scorecard NUMERIC(10, 6) NOT NULL,
    pd_lgbm NUMERIC(10, 6),
    risk_grade TEXT NOT NULL,
    decision TEXT NOT NULL,
    response_payload JSONB NOT NULL,
    evidence_payload JSONB NOT NULL,
    latency_ms NUMERIC(10, 3) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_decision_audit_app_id
    ON credit.decision_audit_log (application_id);
CREATE INDEX IF NOT EXISTS idx_decision_audit_created_at
    ON credit.decision_audit_log (created_at);

-- Online serving view: strictly excludes TARGET and all protected attributes
CREATE OR REPLACE VIEW credit.v_application_features_serving AS
SELECT * FROM credit.fact_application_features;
