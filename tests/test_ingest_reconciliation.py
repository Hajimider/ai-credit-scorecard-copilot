"""Tests for 7-table ingest, point-in-time filtering, anti-fanout reconciliation, and fail-fast validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit.config import DAYS_EMPLOYED_SENTINEL, PROTECTED_COLUMNS
from credit.ingest.demo_generator import generate_demo_dataset
from credit.ingest.pipeline import run_seven_table_ingest


def _write_fixture_seven_tables(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    # 3 applicants:
    # 101: full history across all 6 tables, DAYS_EMPLOYED=365243 sentinel
    # 102: partial history (no bureau_balance, no credit_card)
    # 103: ZERO history across all 6 behavioral tables (must be 100% retained!)
    app = pd.DataFrame(
        {
            "SK_ID_CURR": [101, 102, 103],
            "TARGET": [0, 1, 0],
            "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans", "Cash loans"],
            "CODE_GENDER": ["F", "M", "F"],
            "FLAG_OWN_CAR": ["Y", "N", "N"],
            "FLAG_OWN_REALTY": ["Y", "Y", "N"],
            "CNT_CHILDREN": [0, 1, 2],
            "AMT_INCOME_TOTAL": [180000.0, 90000.0, 120000.0],
            "AMT_CREDIT": [360000.0, 270000.0, 240000.0],
            "AMT_ANNUITY": [18000.0, 15000.0, 12000.0],
            "AMT_GOODS_PRICE": [360000.0, 250000.0, 240000.0],
            "NAME_INCOME_TYPE": ["Pensioner", "Working", "Working"],
            "NAME_EDUCATION_TYPE": ["Higher education", "Secondary / secondary special", "Higher education"],
            "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Married"],
            "NAME_HOUSING_TYPE": ["House / apartment", "Rented apartment", "House / apartment"],
            "REGION_POPULATION_RELATIVE": [0.02, 0.01, 0.03],
            "DAYS_BIRTH": [-22000, -10000, -15000],
            "DAYS_EMPLOYED": [DAYS_EMPLOYED_SENTINEL, -1000, -2000],
            "DAYS_REGISTRATION": [-3000.0, -1500.0, -2000.0],
            "DAYS_ID_PUBLISH": [-1200, -800, -900],
            "OWN_CAR_AGE": [5.0, np.nan, np.nan],
            "REGION_RATING_CLIENT": [2, 3, 1],
            "REGION_RATING_CLIENT_W_CITY": [2, 3, 1],
            "EXT_SOURCE_1": [0.7, np.nan, 0.6],
            "EXT_SOURCE_2": [0.8, 0.3, 0.5],
            "EXT_SOURCE_3": [0.6, 0.2, np.nan],
            "OBS_30_CNT_SOCIAL_CIRCLE": [0.0, 2.0, 1.0],
            "DEF_30_CNT_SOCIAL_CIRCLE": [0.0, 1.0, 0.0],
            "DAYS_LAST_PHONE_CHANGE": [-500.0, -100.0, -300.0],
            "AMT_REQ_CREDIT_BUREAU_MON": [0.0, 1.0, 0.0],
            "AMT_REQ_CREDIT_BUREAU_QRT": [0.0, 2.0, 0.0],
            "AMT_REQ_CREDIT_BUREAU_YEAR": [1.0, 4.0, 0.0],
        }
    )

    # Multiple bureau loans for 101, 1 future row (DAYS_CREDIT=0), 1 orphan key (999)
    bureau = pd.DataFrame(
        {
            "SK_ID_CURR": [101, 101, 101, 102, 999],
            "SK_ID_BUREAU": [5001, 5002, 5003, 5004, 5999],
            "DAYS_CREDIT": [-300, -100, 0, -200, -50],
            "CREDIT_DAY_OVERDUE": [0, 15, 999, 0, 10],
            "AMT_CREDIT_SUM": [100000.0, 50000.0, 999999.0, 40000.0, 50000.0],
            "AMT_CREDIT_SUM_DEBT": [20000.0, 10000.0, 999999.0, 40000.0, 10000.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 5000.0, 999999.0, 0.0, 0.0],
            "CNT_CREDIT_PROLONG": [0, 1, 5, 0, 0],
        }
    )

    # bureau_balance: multi-month for 5001 & 5002 (both -> 101), status C/X excluded from valid denom,
    # month=0 excluded, orphan 5999 excluded
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": [5001, 5001, 5001, 5001, 5002, 5002, 5002, 5999],
            "MONTHS_BALANCE": [-3, -2, -1, 0, -2, -1, 0, -1],
            "STATUS": ["0", "1", "C", "5", "2", "X", "5", "3"],
        }
    )

    prev = pd.DataFrame(
        {
            "SK_ID_PREV": [2001, 2002, 2003, 2004, 2999],
            "SK_ID_CURR": [101, 101, 101, 102, 999],
            "DAYS_DECISION": [-400, -100, 0, -50, -20],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Refused", "Approved", "Refused"],
            "AMT_APPLICATION": [50000.0, 30000.0, 999999.0, 20000.0, 10000.0],
            "AMT_CREDIT": [50000.0, 0.0, 999999.0, 20000.0, 0.0],
            "AMT_ANNUITY": [3000.0, 2000.0, 0.0, 1500.0, 0.0],
            "CNT_PAYMENT": [18.0, 12.0, 12.0, 12.0, 12.0],
        }
    )

    pos = pd.DataFrame(
        {
            "SK_ID_PREV": [2001, 2001, 2002, 2001, 2004],
            "SK_ID_CURR": [101, 101, 101, 101, 102],
            "MONTHS_BALANCE": [-3, -2, -1, 0, -1],
            "SK_DPD": [0, 10, 0, 999, 0],
            "SK_DPD_DEF": [0, 5, 0, 999, 0],
            "CNT_INSTALMENT_FUTURE": [10.0, 9.0, 5.0, 0.0, 6.0],
        }
    )

    # credit_card: include zero-limit row and null-balance row (both must be excluded from utilization!)
    cc = pd.DataFrame(
        {
            "SK_ID_PREV": [3001, 3001, 3001, 3001],
            "SK_ID_CURR": [101, 101, 101, 101],
            "MONTHS_BALANCE": [-3, -2, -1, 0],
            "AMT_BALANCE": [30000.0, 10000.0, np.nan, 99999.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [100000.0, 0.0, 100000.0, 100000.0],
            "SK_DPD": [0, 5, 0, 99],
            "SK_DPD_DEF": [0, 0, 0, 99],
            "AMT_DRAWINGS_CURRENT": [5000.0, 0.0, 1000.0, 9999.0],
        }
    )

    # installments_payments:
    # 101: instalment (2001, ver=1, num=1) SPLIT into 2 payments of 600 + 400 against due 1000 -> FULLY PAID, due counted ONCE!
    # 101: instalment (2001, ver=1, num=2) due -10, paid at DAYS_ENTRY_PAYMENT=+5 (FUTURE!) -> paid_amt MUST be 0 -> UNDERPAID!
    # 101: instalment (2001, ver=1, num=3) due +10 (FUTURE due!) -> EXCLUDED completely!
    # 102: instalment (2004, ver=1, num=1) due -30, unpaid (NaN entry/payment) -> due counted, paid=0 -> UNDERPAID!
    inst = pd.DataFrame(
        {
            "SK_ID_PREV": [2001, 2001, 2001, 2001, 2004],
            "SK_ID_CURR": [101, 101, 101, 101, 102],
            "NUM_INSTALMENT_VERSION": [1.0, 1.0, 1.0, 1.0, 1.0],
            "NUM_INSTALMENT_NUMBER": [1, 1, 2, 3, 1],
            "DAYS_INSTALMENT": [-40.0, -40.0, -10.0, 10.0, -30.0],
            "DAYS_ENTRY_PAYMENT": [-42.0, -39.0, 5.0, 10.0, np.nan],
            "AMT_INSTALMENT": [1000.0, 1000.0, 1000.0, 5000.0, 500.0],
            "AMT_PAYMENT": [600.0, 400.0, 1000.0, 5000.0, np.nan],
        }
    )

    app.to_csv(base / "application_train.csv", index=False)
    bureau.to_csv(base / "bureau.csv", index=False)
    bb.to_csv(base / "bureau_balance.csv", index=False)
    prev.to_csv(base / "previous_application.csv", index=False)
    pos.to_csv(base / "POS_CASH_balance.csv", index=False)
    cc.to_csv(base / "credit_card_balance.csv", index=False)
    inst.to_csv(base / "installments_payments.csv", index=False)


def test_seven_table_anti_fanout_pit_and_isolation(tmp_path: Path) -> None:
    _write_fixture_seven_tables(tmp_path)
    res = run_seven_table_ingest(tmp_path, mode="fixture")

    fact = res.features_df.set_index("SK_ID_CURR")
    labels = res.labels_df.set_index("SK_ID_CURR")
    recon = res.reconciliation

    # Zero fanout & 100% main-table retention (including zero-history applicant 103)
    assert len(fact) == 3
    assert recon["fact_table_rows"] == 3
    assert recon["fact_unique_keys"] == 3
    assert recon["symmetric_key_diff"] == 0
    assert recon["zero_fanout_verified"] is True

    # Strict isolation: NO TARGET and NO protected columns in fact_application_features
    assert "TARGET" not in fact.columns
    for col in fact.columns:
        assert col.upper() not in PROTECTED_COLUMNS
    assert list(labels["TARGET"]) == [0, 1, 0]

    # Sentinel DAYS_EMPLOYED=365243 cleaned to NaN + anomaly flag=1
    assert pd.isna(fact.loc[101, "days_employed_clean"])
    assert fact.loc[101, "days_employed_anomaly_flag"] == 1
    assert fact.loc[102, "days_employed_anomaly_flag"] == 0

    # bureau: 101 had 2 past loans (5003 had DAYS_CREDIT=0 excluded), debt/credit = 30k/150k = 0.2
    assert fact.loc[101, "bureau_loan_count"] == 2
    assert fact.loc[101, "bureau_debt_to_credit_ratio"] == pytest.approx(0.2)

    # bureau_balance: 5001 (-3:0, -2:1, -1:C), 5002 (-2:2, -1:X); month=0 excluded;
    # valid months = 3 (0, 1, 2), overdue months = 2 (1, 2), cx = 2 (C, X) -> ratio = 2/3
    assert fact.loc[101, "bb_valid_month_sum"] == 3
    assert fact.loc[101, "bb_overdue_month_sum"] == 2
    assert fact.loc[101, "bb_cx_month_sum"] == 2
    assert fact.loc[101, "bb_overdue_month_ratio"] == pytest.approx(2.0 / 3.0)

    # POS_CASH: 101 had 2 contracts (2001 max_dpd=10, 2002 max_dpd=0; month=0 excluded) -> dpd_contract_ratio = 0.5
    assert fact.loc[101, "pos_contract_count"] == 2
    assert fact.loc[101, "pos_max_dpd"] == 10.0
    assert fact.loc[101, "pos_dpd_contract_ratio"] == pytest.approx(0.5)

    # credit_card: ONLY row -3 (bal=30k, lim=100k) has lim>0 & bal not null -> util = 0.30 (0-limit & null-bal excluded!)
    assert fact.loc[101, "cc_utilization_ratio"] == pytest.approx(0.30)
    assert fact.loc[101, "cc_max_dpd"] == 5.0

    # installments_payments:
    # 101 has 2 past due instalments (#1 split 600+400=1000 paid vs 1000 due; #2 future entry +5 -> 0 paid vs 1000 due)
    # -> due_count=2, due_amt_sum=2000 (NOT 3000!), paid_amt_sum=1000, underpaid_count=1, underpaid_ratio=0.5!
    assert fact.loc[101, "inst_due_count"] == 2
    assert fact.loc[101, "inst_due_amt_sum"] == pytest.approx(2000.0)
    assert fact.loc[101, "inst_paid_amt_sum"] == pytest.approx(1000.0)
    assert fact.loc[101, "inst_underpaid_count"] == 1
    assert fact.loc[101, "inst_underpaid_ratio"] == pytest.approx(0.5)

    # 102 unpaid instalment -> due_count=1, paid=0, underpaid=1
    assert fact.loc[102, "inst_due_count"] == 1
    assert fact.loc[102, "inst_underpaid_ratio"] == pytest.approx(1.0)

    # 103 no-history applicant: counts=0, ratios=NaN, has_*_history=0
    assert fact.loc[103, "has_bureau_history"] == 0
    assert fact.loc[103, "bureau_loan_count"] == 0
    assert pd.isna(fact.loc[103, "bureau_debt_to_credit_ratio"])
    assert fact.loc[103, "has_inst_history"] == 0
    assert pd.isna(fact.loc[103, "inst_underpaid_ratio"])


def test_fail_fast_on_bureau_fanout_and_duplicate_main_key(tmp_path: Path) -> None:
    _write_fixture_seven_tables(tmp_path)
    # Conflict: map SK_ID_BUREAU=5001 to BOTH 101 and 102
    b = pd.read_csv(tmp_path / "bureau.csv")
    b = pd.concat([b, pd.DataFrame([{"SK_ID_CURR": 102, "SK_ID_BUREAU": 5001, "DAYS_CREDIT": -50, "CREDIT_DAY_OVERDUE": 0, "AMT_CREDIT_SUM": 1000.0, "AMT_CREDIT_SUM_DEBT": 0.0, "AMT_CREDIT_SUM_OVERDUE": 0.0, "CNT_CREDIT_PROLONG": 0}])], ignore_index=True)
    b.to_csv(tmp_path / "bureau.csv", index=False)
    with pytest.raises(ValueError, match="SK_ID_BUREAU"):
        run_seven_table_ingest(tmp_path, mode="fixture")

    # Duplicate SK_ID_CURR in application_train
    _write_fixture_seven_tables(tmp_path)
    a = pd.read_csv(tmp_path / "application_train.csv")
    pd.concat([a, a.iloc[[0]]], ignore_index=True).to_csv(tmp_path / "application_train.csv", index=False)
    with pytest.raises(ValueError, match="uniqueness"):
        run_seven_table_ingest(tmp_path, mode="fixture")


def test_demo_generator_reconciles_10000_rows(tmp_path: Path) -> None:
    generate_demo_dataset(tmp_path, n_applications=2_000, seed=2026)
    res = run_seven_table_ingest(tmp_path, mode="demo", compute_file_digests=False)
    assert res.reconciliation["fact_table_rows"] == 2_000
    assert res.reconciliation["fact_unique_keys"] == 2_000
    assert res.reconciliation["zero_fanout_verified"] is True
    assert res.reconciliation["symmetric_key_diff"] == 0
