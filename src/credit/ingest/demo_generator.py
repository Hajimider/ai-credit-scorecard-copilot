"""Deterministic synthetic 7-table credit dataset generator for --demo mode (seed=2026).

Strictly generates applicant latent credit risk and historical behavior FIRST,
and samples TARGET LAST — guaranteeing zero target leakage into historical tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from credit.config import DAYS_EMPLOYED_SENTINEL, DEFAULT_SEED


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_demo_dataset(
    output_dir: str | Path,
    n_applications: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Generate 7 Home Credit schema-compatible CSV files deterministically."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Applicant keys & latent credit risk score z (higher z = higher default risk)
    sk_id_curr = np.arange(100_001, 100_001 + n_applications, dtype=np.int64)
    z = rng.normal(0.0, 1.0, size=n_applications)

    # Main application features correlated with latent risk z
    ext1 = np.clip(0.55 - 0.14 * z + rng.normal(0.0, 0.14, n_applications), 0.01, 0.99)
    ext2 = np.clip(0.54 - 0.17 * z + rng.normal(0.0, 0.13, n_applications), 0.01, 0.99)
    ext3 = np.clip(0.52 - 0.16 * z + rng.normal(0.0, 0.14, n_applications), 0.01, 0.99)
    # Realistic missingness
    ext1[rng.random(n_applications) < 0.35] = np.nan
    ext2[rng.random(n_applications) < 0.02] = np.nan
    ext3[rng.random(n_applications) < 0.20] = np.nan

    amt_income = np.round(np.exp(rng.normal(11.95 - 0.12 * z, 0.45, n_applications)), 2)
    amt_income = np.clip(amt_income, 25_000.0, 2_000_000.0)
    credit_mult = np.clip(rng.normal(3.2 + 0.55 * z, 1.1, n_applications), 0.5, 10.0)
    amt_credit = np.round(amt_income * credit_mult, 2)
    amt_annuity = np.round(amt_credit / np.clip(rng.normal(20.0 - 2.0 * z, 4.5, n_applications), 6.0, 48.0), 2)
    amt_goods = np.round(amt_credit * np.clip(rng.normal(0.92, 0.08, n_applications), 0.6, 1.1), 2)

    days_employed = -rng.integers(60, 5500, size=n_applications)
    # Higher risk -> shorter employment
    days_employed = np.minimum(-30, (days_employed * np.clip(1.0 - 0.22 * z, 0.15, 2.0)).astype(np.int64))
    # ~18% registered sentinel 365243
    sentinel_mask = rng.random(n_applications) < 0.18
    days_employed[sentinel_mask] = DAYS_EMPLOYED_SENTINEL

    # Protected attributes (generated in raw CSV to verify strict 3-layer isolation)
    code_gender = rng.choice(["F", "M"], size=n_applications, p=[0.65, 0.35])
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        size=n_applications,
        p=[0.63, 0.15, 0.10, 0.07, 0.05],
    )
    days_birth = -rng.integers(21 * 365, 69 * 365, size=n_applications)

    contract_type = rng.choice(["Cash loans", "Revolving loans"], size=n_applications, p=[0.90, 0.10])
    flag_own_car = rng.choice(["Y", "N"], size=n_applications, p=[0.34, 0.66])
    flag_own_realty = rng.choice(["Y", "N"], size=n_applications, p=[0.69, 0.31])
    cnt_children = rng.choice([0, 1, 2, 3], size=n_applications, p=[0.70, 0.20, 0.08, 0.02])

    income_type = rng.choice(
        ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
        size=n_applications,
        p=[0.52, 0.23, 0.17, 0.075, 0.005],
    )
    edu_probs = np.where(z > 0.5, 0.80, 0.65)
    edu_type = np.where(
        rng.random(n_applications) < edu_probs,
        "Secondary / secondary special",
        rng.choice(["Higher education", "Incomplete higher", "Lower secondary"], size=n_applications, p=[0.78, 0.15, 0.07]),
    )
    housing_type = rng.choice(
        ["House / apartment", "With parents", "Municipal apartment", "Rented apartment"],
        size=n_applications,
        p=[0.88, 0.05, 0.04, 0.03],
    )

    region_pop = np.clip(rng.normal(0.021, 0.013, n_applications), 0.001, 0.072)
    days_reg = -rng.integers(10, 12000, size=n_applications).astype(float)
    days_id = -rng.integers(10, 6000, size=n_applications)
    own_car_age = np.where(flag_own_car == "Y", rng.integers(0, 25, size=n_applications).astype(float), np.nan)
    region_rating = rng.choice([1, 2, 3], size=n_applications, p=[0.11, 0.74, 0.15])
    region_rating_city = np.clip(region_rating + rng.choice([-1, 0, 0, 0, 1], size=n_applications), 1, 3)
    obs_30 = rng.poisson(1.4, size=n_applications).astype(float)
    def_30 = rng.binomial(obs_30.astype(int), np.clip(0.05 + 0.04 * np.maximum(z, 0), 0.01, 0.4)).astype(float)
    days_phone = -rng.integers(0, 3500, size=n_applications).astype(float)
    req_mon = rng.poisson(0.25, size=n_applications).astype(float)
    req_qrt = rng.poisson(0.45, size=n_applications).astype(float)
    req_year = rng.poisson(np.clip(1.6 + 0.6 * z, 0.2, 8.0)).astype(float)
    req_year[rng.random(n_applications) < 0.12] = np.nan

    # 2. bureau.csv & bureau_balance.csv (include ~15% no-history applicants and some orphan/future rows)
    has_bureau = rng.random(n_applications) < 0.85
    bureau_counts = np.where(has_bureau, rng.integers(1, 5, size=n_applications), 0)
    b_curr = np.repeat(sk_id_curr, bureau_counts)
    n_b = len(b_curr)
    b_z = np.repeat(z, bureau_counts)
    sk_id_bureau = np.arange(5_000_001, 5_000_001 + n_b, dtype=np.int64)
    b_days_credit = -rng.integers(15, 2500, size=n_b)
    # Inject ~2% future rows (DAYS_CREDIT >= 0) to verify point-in-time filtering
    future_b_mask = rng.random(n_b) < 0.02
    b_days_credit[future_b_mask] = rng.integers(0, 30, size=int(future_b_mask.sum()))
    b_credit_sum = np.round(np.exp(rng.normal(11.8, 0.9, n_b)), 2)
    b_debt_ratio = np.clip(rng.beta(1.5, 3.0, n_b) + 0.12 * b_z, 0.0, 1.15)
    b_debt_sum = np.round(b_credit_sum * b_debt_ratio, 2)
    b_ovd_prob = _sigmoid(-2.4 + 0.95 * b_z)
    b_is_ovd = rng.random(n_b) < b_ovd_prob
    b_day_ovd = np.where(b_is_ovd, rng.integers(5, 180, size=n_b), 0)
    b_amt_ovd = np.where(b_is_ovd, np.round(b_credit_sum * rng.uniform(0.02, 0.35, n_b), 2), 0.0)
    b_prolong = np.where(rng.random(n_b) < _sigmoid(-3.0 + 0.6 * b_z), rng.integers(1, 3, size=n_b), 0)

    # Add 50 orphan bureau rows (SK_ID_CURR outside U) to test semi-join filtering
    orphan_b = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(9_900_001, 9_900_051, dtype=np.int64),
            "SK_ID_BUREAU": np.arange(9_000_001, 9_000_051, dtype=np.int64),
            "DAYS_CREDIT": -rng.integers(30, 500, size=50),
            "CREDIT_DAY_OVERDUE": np.zeros(50, dtype=np.int64),
            "AMT_CREDIT_SUM": np.full(50, 50000.0),
            "AMT_CREDIT_SUM_DEBT": np.full(50, 10000.0),
            "AMT_CREDIT_SUM_OVERDUE": np.zeros(50),
            "CNT_CREDIT_PROLONG": np.zeros(50, dtype=np.int64),
        }
    )
    bureau_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "SK_ID_CURR": b_curr,
                    "SK_ID_BUREAU": sk_id_bureau,
                    "DAYS_CREDIT": b_days_credit,
                    "CREDIT_DAY_OVERDUE": b_day_ovd,
                    "AMT_CREDIT_SUM": b_credit_sum,
                    "AMT_CREDIT_SUM_DEBT": b_debt_sum,
                    "AMT_CREDIT_SUM_OVERDUE": b_amt_ovd,
                    "CNT_CREDIT_PROLONG": b_prolong,
                }
            ),
            orphan_b,
        ],
        ignore_index=True,
    )

    # bureau_balance.csv (only ~60% of bureaus have monthly balance history)
    bb_has = rng.random(n_b) < 0.60
    bb_b_ids = sk_id_bureau[bb_has]
    bb_b_z = b_z[bb_has]
    bb_months_cnt = rng.integers(3, 9, size=len(bb_b_ids))
    bb_id_rep = np.repeat(bb_b_ids, bb_months_cnt)
    bb_z_rep = np.repeat(bb_b_z, bb_months_cnt)
    n_bb = len(bb_id_rep)
    # Assign months -1, -2, ... plus ~3% month=0 (excluded by MONTHS_BALANCE < 0)
    bb_months = -rng.integers(1, 24, size=n_bb)
    bb_zero_mask = rng.random(n_bb) < 0.03
    bb_months[bb_zero_mask] = 0
    u_stat = rng.random(n_bb)
    p_ovd_m = _sigmoid(-2.5 + 0.9 * bb_z_rep)
    bb_status = np.where(
        u_stat < 0.25,
        np.where(u_stat < 0.15, "C", "X"),
        np.where(u_stat < 0.25 + 0.75 * p_ovd_m, rng.choice(["1", "2", "3"], size=n_bb, p=[0.7, 0.2, 0.1]), "0"),
    )
    bureau_balance_df = pd.DataFrame(
        {
            "SK_ID_BUREAU": bb_id_rep,
            "MONTHS_BALANCE": bb_months,
            "STATUS": bb_status,
        }
    )

    # 3. previous_application.csv
    has_prev = rng.random(n_applications) < 0.90
    prev_counts = np.where(has_prev, rng.integers(1, 5, size=n_applications), 0)
    p_curr = np.repeat(sk_id_curr, prev_counts)
    p_z = np.repeat(z, prev_counts)
    n_p = len(p_curr)
    sk_id_prev = np.arange(2_000_001, 2_000_001 + n_p, dtype=np.int64)
    p_days = -rng.integers(10, 1800, size=n_p)
    p_days[rng.random(n_p) < 0.015] = 0  # excluded
    p_ref_prob = _sigmoid(-1.5 + 0.85 * p_z)
    p_rand = rng.random(n_p)
    p_status = np.where(p_rand < p_ref_prob, "Refused", np.where(p_rand < p_ref_prob + 0.10, "Canceled", "Approved"))
    p_amt_app = np.round(np.exp(rng.normal(11.3, 0.8, n_p)), 2)
    p_amt_cred = np.where(p_status == "Approved", np.round(p_amt_app * rng.uniform(0.85, 1.15, n_p), 2), 0.0)
    p_annuity = np.round(np.maximum(p_amt_cred, p_amt_app) / 18.0, 2)
    p_cnt_pay = rng.choice([6.0, 12.0, 18.0, 24.0, 36.0], size=n_p)

    prev_app_df = pd.DataFrame(
        {
            "SK_ID_PREV": sk_id_prev,
            "SK_ID_CURR": p_curr,
            "DAYS_DECISION": p_days,
            "NAME_CONTRACT_STATUS": p_status,
            "AMT_APPLICATION": p_amt_app,
            "AMT_CREDIT": p_amt_cred,
            "AMT_ANNUITY": p_annuity,
            "CNT_PAYMENT": p_cnt_pay,
        }
    )

    # 4. POS_CASH_balance.csv (derived from ~70% of previous contracts)
    pos_mask = rng.random(n_p) < 0.70
    pos_prev_ids = sk_id_prev[pos_mask]
    pos_curr_ids = p_curr[pos_mask]
    pos_z_base = p_z[pos_mask]
    pos_m_cnt = rng.integers(2, 6, size=len(pos_prev_ids))
    pos_prev = np.repeat(pos_prev_ids, pos_m_cnt)
    pos_curr = np.repeat(pos_curr_ids, pos_m_cnt)
    pos_z = np.repeat(pos_z_base, pos_m_cnt)
    n_pos = len(pos_curr)
    pos_months = -rng.integers(1, 36, size=n_pos)
    pos_months[rng.random(n_pos) < 0.02] = 0
    pos_dpd_flag = rng.random(n_pos) < _sigmoid(-2.8 + 0.9 * pos_z)
    pos_dpd = np.where(pos_dpd_flag, rng.integers(1, 90, size=n_pos), 0)
    pos_dpd_def = np.where(pos_dpd_flag, np.maximum(0, pos_dpd - rng.integers(0, 10, size=n_pos)), 0)
    pos_future = rng.integers(0, 24, size=n_pos).astype(float)

    pos_cash_df = pd.DataFrame(
        {
            "SK_ID_PREV": pos_prev,
            "SK_ID_CURR": pos_curr,
            "MONTHS_BALANCE": pos_months,
            "SK_DPD": pos_dpd,
            "SK_DPD_DEF": pos_dpd_def,
            "CNT_INSTALMENT_FUTURE": pos_future,
        }
    )

    # 5. credit_card_balance.csv (~45% of applicants have CC history; include 0-limit & null-balance edge cases)
    cc_has = rng.random(n_applications) < 0.45
    cc_app_idx = np.where(cc_has)[0]
    cc_m_cnt = rng.integers(3, 8, size=len(cc_app_idx))
    cc_curr = np.repeat(sk_id_curr[cc_app_idx], cc_m_cnt)
    cc_prev = np.repeat(np.arange(3_000_001, 3_000_001 + len(cc_app_idx), dtype=np.int64), cc_m_cnt)
    cc_z = np.repeat(z[cc_app_idx], cc_m_cnt)
    n_cc = len(cc_curr)
    cc_months = -rng.integers(1, 30, size=n_cc)
    cc_months[rng.random(n_cc) < 0.02] = 0
    cc_limit = rng.choice([0.0, 45000.0, 90000.0, 135000.0, 180000.0, 270000.0], size=n_cc, p=[0.08, 0.22, 0.25, 0.20, 0.15, 0.10])
    cc_util = np.clip(rng.beta(2.0, 3.0, n_cc) + 0.18 * cc_z, 0.0, 1.05)
    cc_balance = np.round(cc_limit * cc_util, 2)
    cc_balance[rng.random(n_cc) < 0.03] = np.nan
    cc_dpd_flag = rng.random(n_cc) < _sigmoid(-2.9 + 0.85 * cc_z)
    cc_dpd = np.where(cc_dpd_flag, rng.integers(1, 60, size=n_cc), 0)
    cc_dpd_def = np.where(cc_dpd_flag, np.maximum(0, cc_dpd - 2), 0)
    cc_drawings = np.round(np.maximum(0.0, cc_balance * rng.uniform(0.0, 0.3, n_cc)), 2)

    cc_df = pd.DataFrame(
        {
            "SK_ID_PREV": cc_prev,
            "SK_ID_CURR": cc_curr,
            "MONTHS_BALANCE": cc_months,
            "AMT_BALANCE": cc_balance,
            "AMT_CREDIT_LIMIT_ACTUAL": cc_limit,
            "SK_DPD": cc_dpd,
            "SK_DPD_DEF": cc_dpd_def,
            "AMT_DRAWINGS_CURRENT": cc_drawings,
        }
    )

    # 6. installments_payments.csv (explicitly includes split payments, unpaid dues, and future entry payments)
    inst_mask = rng.random(n_p) < 0.82
    inst_prev_base = sk_id_prev[inst_mask]
    inst_curr_base = p_curr[inst_mask]
    inst_z_base = p_z[inst_mask]
    inst_cnt = rng.integers(2, 6, size=len(inst_prev_base))
    i_prev = np.repeat(inst_prev_base, inst_cnt)
    i_curr = np.repeat(inst_curr_base, inst_cnt)
    i_z = np.repeat(inst_z_base, inst_cnt)
    n_i = len(i_curr)
    i_ver = np.ones(n_i, dtype=np.float64)
    # Sequential instalment number per contract
    i_num = np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in inst_cnt])
    i_days_due = -rng.integers(15, 1200, size=n_i).astype(float)
    i_amt_due = np.round(np.exp(rng.normal(9.1, 0.65, n_i)), 2)

    # Determine payment behavior based on latent risk i_z
    p_underpay = _sigmoid(-2.4 + 0.95 * i_z)
    is_underpaid = rng.random(n_i) < p_underpay
    is_late = rng.random(n_i) < _sigmoid(-2.1 + 0.85 * i_z)
    i_days_entry = i_days_due + np.where(is_late, rng.integers(1, 25, size=n_i), -rng.integers(0, 8, size=n_i))
    # Inject ~2% future entry payments (DAYS_ENTRY_PAYMENT >= 0) -> must count as 0 paid!
    fut_pay_mask = rng.random(n_i) < 0.02
    i_days_entry[fut_pay_mask] = rng.integers(0, 20, size=int(fut_pay_mask.sum())).astype(float)
    i_amt_pay = np.where(is_underpaid, np.round(i_amt_due * rng.uniform(0.0, 0.75, n_i), 2), i_amt_due)

    # Inject split payments (~12% of instalments split into 2 rows with same key & same AMT_INSTALMENT)
    split_idx = np.where((rng.random(n_i) < 0.12) & (~fut_pay_mask))[0]
    part1_frac = rng.uniform(0.3, 0.7, size=len(split_idx))
    part2_amt = np.round(i_amt_pay[split_idx] * (1.0 - part1_frac), 2)
    i_amt_pay[split_idx] = np.round(i_amt_pay[split_idx] * part1_frac, 2)

    inst_main = pd.DataFrame(
        {
            "SK_ID_PREV": i_prev,
            "SK_ID_CURR": i_curr,
            "NUM_INSTALMENT_VERSION": i_ver,
            "NUM_INSTALMENT_NUMBER": i_num,
            "DAYS_INSTALMENT": i_days_due,
            "DAYS_ENTRY_PAYMENT": i_days_entry,
            "AMT_INSTALMENT": i_amt_due,
            "AMT_PAYMENT": i_amt_pay,
        }
    )
    inst_splits = pd.DataFrame(
        {
            "SK_ID_PREV": i_prev[split_idx],
            "SK_ID_CURR": i_curr[split_idx],
            "NUM_INSTALMENT_VERSION": i_ver[split_idx],
            "NUM_INSTALMENT_NUMBER": i_num[split_idx],
            "DAYS_INSTALMENT": i_days_due[split_idx],
            "DAYS_ENTRY_PAYMENT": np.minimum(-1.0, i_days_entry[split_idx] + 2.0),
            "AMT_INSTALMENT": i_amt_due[split_idx],
            "AMT_PAYMENT": part2_amt,
        }
    )
    inst_df = pd.concat([inst_main, inst_splits], ignore_index=True)

    # 7. Sample TARGET LAST from latent risk z (NEVER used to generate any historical column!)
    # Calibrate intercept so bad rate is ~8.2% (realistic Home Credit default rate)
    true_prob = _sigmoid(-2.72 + 1.05 * z)
    target = (rng.random(n_applications) < true_prob).astype(np.int64)

    app_df = pd.DataFrame(
        {
            "SK_ID_CURR": sk_id_curr,
            "TARGET": target,
            "NAME_CONTRACT_TYPE": contract_type,
            "CODE_GENDER": code_gender,
            "FLAG_OWN_CAR": flag_own_car,
            "FLAG_OWN_REALTY": flag_own_realty,
            "CNT_CHILDREN": cnt_children,
            "AMT_INCOME_TOTAL": amt_income,
            "AMT_CREDIT": amt_credit,
            "AMT_ANNUITY": amt_annuity,
            "AMT_GOODS_PRICE": amt_goods,
            "NAME_INCOME_TYPE": income_type,
            "NAME_EDUCATION_TYPE": edu_type,
            "NAME_FAMILY_STATUS": family_status,
            "NAME_HOUSING_TYPE": housing_type,
            "REGION_POPULATION_RELATIVE": np.round(region_pop, 6),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "DAYS_REGISTRATION": days_reg,
            "DAYS_ID_PUBLISH": days_id,
            "OWN_CAR_AGE": own_car_age,
            "REGION_RATING_CLIENT": region_rating,
            "REGION_RATING_CLIENT_W_CITY": region_rating_city,
            "EXT_SOURCE_1": np.round(ext1, 6),
            "EXT_SOURCE_2": np.round(ext2, 6),
            "EXT_SOURCE_3": np.round(ext3, 6),
            "OBS_30_CNT_SOCIAL_CIRCLE": obs_30,
            "DEF_30_CNT_SOCIAL_CIRCLE": def_30,
            "DAYS_LAST_PHONE_CHANGE": days_phone,
            "AMT_REQ_CREDIT_BUREAU_MON": req_mon,
            "AMT_REQ_CREDIT_BUREAU_QRT": req_qrt,
            "AMT_REQ_CREDIT_BUREAU_YEAR": req_year,
        }
    )

    app_df.to_csv(out / "application_train.csv", index=False)
    bureau_df.to_csv(out / "bureau.csv", index=False)
    bureau_balance_df.to_csv(out / "bureau_balance.csv", index=False)
    prev_app_df.to_csv(out / "previous_application.csv", index=False)
    pos_cash_df.to_csv(out / "POS_CASH_balance.csv", index=False)
    cc_df.to_csv(out / "credit_card_balance.csv", index=False)
    inst_df.to_csv(out / "installments_payments.csv", index=False)
    return out
