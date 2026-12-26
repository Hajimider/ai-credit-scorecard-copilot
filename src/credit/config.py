"""Central configuration, version identifiers, feature registry, and protected-attribute guards."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

FEATURE_VERSION = "v1.0.0"
SPLIT_VERSION = "split_v1.0.0"
BINNING_VERSION = "binning_v1.0.0"
MODEL_VERSION = "model_v1.0.0"
CALIBRATOR_VERSION = "calibrator_v1.0.0"
POLICY_VERSION = "policy_v1.0.0"
REASON_DICT_VERSION = "reasons_v1.0.0"
EVAL_VERSION = "eval_v1.0.0"
SQL_VERSION = "sql_v1.0.0"

DEFAULT_SEED = 2026
DAYS_EMPLOYED_SENTINEL = 365243

# Strictly prohibited from entering feature matrices, models, pricing, tools, or adverse-action notices
PROTECTED_COLUMNS: frozenset[str] = frozenset(
    {
        "CODE_GENDER",
        "NAME_FAMILY_STATUS",
        "DAYS_BIRTH",
        "AGE",
        "AGE_YEARS",
        "AGE_BAND",
        "GENDER",
        "SEX",
        "MARITAL_STATUS",
        "FAMILY_STATUS",
        "BIRTH_DATE",
        "DATE_OF_BIRTH",
        "DOB",
        "NATIONAL_ID",
        "SSN",
        "ID_NUMBER",
        "SK_ID_CURR",
        "TARGET",
    }
)

PROTECTED_COLUMN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|_)(?:gender|sex|birth|marital|family_status)(?:$|_)", re.IGNORECASE),
    re.compile(r"^(?:client_|applicant_|customer_)?age(?:$|_)", re.IGNORECASE),
)

CANDIDATE_NUMERIC_FEATURES: tuple[str, ...] = (
    "cnt_children",
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "region_population_relative",
    "days_employed_clean",
    "days_employed_anomaly_flag",
    "employed_years",
    "days_registration",
    "days_id_publish",
    "own_car_age",
    "region_rating_client",
    "region_rating_client_w_city",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "ext_source_mean",
    "ext_source_min",
    "ext_source_count",
    "obs_30_cnt_social_circle",
    "def_30_cnt_social_circle",
    "days_last_phone_change",
    "amt_req_credit_bureau_mon",
    "amt_req_credit_bureau_qrt",
    "amt_req_credit_bureau_year",
    "credit_to_income_ratio",
    "annuity_to_income_ratio",
    "credit_to_annuity_ratio",
    "credit_to_goods_ratio",
    "has_bureau_history",
    "bureau_loan_count",
    "bureau_days_credit_max",
    "bureau_days_credit_min",
    "bureau_days_credit_mean",
    "bureau_overdue_loan_count",
    "bureau_max_day_overdue",
    "bureau_credit_sum_total",
    "bureau_debt_sum_total",
    "bureau_debt_to_credit_ratio",
    "bureau_overdue_to_credit_ratio",
    "bureau_prolong_sum",
    "has_bureau_balance_history",
    "bb_bureau_count",
    "bb_valid_month_sum",
    "bb_overdue_month_sum",
    "bb_cx_month_sum",
    "bb_overdue_month_ratio",
    "bb_ever_overdue_bureau_ratio",
    "has_prev_app_history",
    "prev_app_count",
    "prev_refused_count",
    "prev_refused_ratio",
    "prev_approved_ratio",
    "prev_amt_application_mean",
    "prev_credit_to_app_ratio",
    "prev_days_decision_max",
    "has_pos_history",
    "pos_contract_count",
    "pos_max_dpd",
    "pos_max_dpd_def",
    "pos_dpd_contract_ratio",
    "pos_months_count",
    "has_cc_history",
    "cc_month_count",
    "cc_utilization_ratio",
    "cc_max_dpd",
    "cc_dpd_month_ratio",
    "cc_drawings_mean",
    "has_inst_history",
    "inst_due_count",
    "inst_underpaid_count",
    "inst_underpaid_ratio",
    "inst_paid_to_due_ratio",
    "inst_late_ratio",
    "inst_due_amt_sum",
    "inst_paid_amt_sum",
)

CANDIDATE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "name_contract_type",
    "flag_own_car",
    "flag_own_realty",
    "name_income_type",
    "name_education_type",
    "name_housing_type",
)

ALL_CANDIDATE_FEATURES: tuple[str, ...] = (
    *CANDIDATE_NUMERIC_FEATURES,
    *CANDIDATE_CATEGORICAL_FEATURES,
)

# Columns required from each of the 7 Home Credit CSV files
REQUIRED_CSV_COLUMNS: dict[str, tuple[str, ...]] = {
    "application_train.csv": (
        "SK_ID_CURR",
        "TARGET",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "CNT_CHILDREN",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "REGION_POPULATION_RELATIVE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "OWN_CAR_AGE",
        "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "OBS_30_CNT_SOCIAL_CIRCLE",
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "DAYS_LAST_PHONE_CHANGE",
        "AMT_REQ_CREDIT_BUREAU_MON",
        "AMT_REQ_CREDIT_BUREAU_QRT",
        "AMT_REQ_CREDIT_BUREAU_YEAR",
    ),
    "bureau.csv": (
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE",
        "CNT_CREDIT_PROLONG",
    ),
    "bureau_balance.csv": (
        "SK_ID_BUREAU",
        "MONTHS_BALANCE",
        "STATUS",
    ),
    "previous_application.csv": (
        "SK_ID_PREV",
        "SK_ID_CURR",
        "DAYS_DECISION",
        "NAME_CONTRACT_STATUS",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "CNT_PAYMENT",
    ),
    "POS_CASH_balance.csv": (
        "SK_ID_PREV",
        "SK_ID_CURR",
        "MONTHS_BALANCE",
        "SK_DPD",
        "SK_DPD_DEF",
        "CNT_INSTALMENT_FUTURE",
    ),
    "credit_card_balance.csv": (
        "SK_ID_PREV",
        "SK_ID_CURR",
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "SK_DPD",
        "SK_DPD_DEF",
        "AMT_DRAWINGS_CURRENT",
    ),
    "installments_payments.csv": (
        "SK_ID_PREV",
        "SK_ID_CURR",
        "NUM_INSTALMENT_VERSION",
        "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
    ),
}


@dataclass(frozen=True)
class FeatureMeta:
    feature_name: str
    source_table: str
    cutoff_rule: str
    unit: str
    missing_semantics: str
    sql_version: str = SQL_VERSION


def build_feature_registry() -> list[dict[str, str]]:
    """Return lineage metadata for every whitelisted modeling feature."""
    registry: list[dict[str, str]] = []
    for feat in ALL_CANDIDATE_FEATURES:
        if feat.startswith(("has_bureau_balance", "bb_")):
            src, cutoff = "bureau_balance.csv", "MONTHS_BALANCE < 0 via unique SK_ID_BUREAU->SK_ID_CURR"
        elif feat.startswith(("has_bureau", "bureau_")):
            src, cutoff = "bureau.csv", "DAYS_CREDIT < 0"
        elif feat.startswith(("has_prev", "prev_")):
            src, cutoff = "previous_application.csv", "DAYS_DECISION < 0"
        elif feat.startswith(("has_pos", "pos_")):
            src, cutoff = "POS_CASH_balance.csv", "MONTHS_BALANCE < 0 (contract -> applicant)"
        elif feat.startswith(("has_cc", "cc_")):
            src, cutoff = "credit_card_balance.csv", "MONTHS_BALANCE < 0 (limit>0 & balance not null for util)"
        elif feat.startswith(("has_inst", "inst_")):
            src, cutoff = "installments_payments.csv", "DAYS_INSTALMENT < 0; paid only if DAYS_ENTRY_PAYMENT < 0"
        else:
            src, cutoff = "application_train.csv", "At application (t=0); DAYS_EMPLOYED=365243 -> NULL + flag"

        if feat.endswith("_ratio") or feat in {"region_population_relative", "ext_source_1", "ext_source_2", "ext_source_3", "ext_source_mean", "ext_source_min"}:
            unit = "ratio"
        elif feat.endswith("_count") or feat.endswith("_sum") and "amt" not in feat and "total" not in feat:
            unit = "count"
        elif feat.endswith("_flag") or feat.startswith("has_"):
            unit = "flag"
        elif "amt" in feat or "total" in feat or "drawings" in feat:
            unit = "currency"
        elif "days" in feat or "dpd" in feat:
            unit = "days"
        elif "years" in feat or "age" in feat:
            unit = "years"
        else:
            unit = "category" if feat in CANDIDATE_CATEGORICAL_FEATURES else "numeric"

        missing_sem = (
            "0_when_no_history"
            if (feat.startswith("has_") or feat.endswith(("_count", "_flag", "_sum", "_total")))
            else "null_preserved"
        )
        registry.append(
            {
                "feature_name": feat,
                "source_table": src,
                "cutoff_rule": cutoff,
                "unit": unit,
                "missing_semantics": missing_sem,
                "sql_version": SQL_VERSION,
            }
        )
    return registry


def is_protected_column(col_name: str) -> bool:
    """Return True if column name is a protected attribute, target, or primary identifier."""
    upper = col_name.strip().upper()
    if upper in PROTECTED_COLUMNS:
        return True
    return any(pat.search(col_name) for pat in PROTECTED_COLUMN_PATTERNS)


def assert_no_protected_columns(columns: Iterable[str], allow_key: bool = False) -> None:
    """Raise ValueError if any protected attribute or target appears in modeling columns."""
    violations: list[str] = []
    for col in columns:
        if allow_key and col.strip().upper() == "SK_ID_CURR":
            continue
        if is_protected_column(col):
            violations.append(col)
    if violations:
        raise ValueError(f"Protected or prohibited columns detected in feature matrix: {sorted(violations)}")


def get_project_root() -> Path:
    """Resolve repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


def get_artifacts_dir(override: str | Path | None = None) -> Path:
    """Return configured artifacts directory path (relative to CWD unless overridden)."""
    if override is not None:
        return Path(override)
    return Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
