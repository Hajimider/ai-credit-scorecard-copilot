"""Memory-friendly, chunked 7-table Home Credit ingest & anti-fanout reconciliation engine.

Strictly enforces:
- Read-only access to input CSV directory; fail fast on missing files, header mismatch,
  duplicate SK_ID_CURR, invalid TARGET, or non-unique SK_ID_BUREAU -> SK_ID_CURR mapping.
- Point-in-time filtering at application day t=0 across all 6 behavioral tables.
- Two-stage aggregation for bureau_balance (SK_ID_BUREAU -> SK_ID_CURR),
  POS_CASH_balance (contract -> applicant), and installments_payments (instalment key -> applicant).
- Strict isolation of TARGET and protected attributes (CODE_GENDER, NAME_FAMILY_STATUS, DAYS_BIRTH).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit.config import (
    ALL_CANDIDATE_FEATURES,
    DAYS_EMPLOYED_SENTINEL,
    FEATURE_VERSION,
    REQUIRED_CSV_COLUMNS,
    assert_no_protected_columns,
)


@dataclass
class IngestResult:
    features_df: pd.DataFrame
    labels_df: pd.DataFrame
    reconciliation: dict[str, Any]
    input_digest: str
    elapsed_seconds: float


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _validate_csv_header(path: Path, required_cols: tuple[str, ...]) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input CSV missing: {path.name}")
    header_df = pd.read_csv(path, nrows=0)
    present = set(header_df.columns)
    missing = [c for c in required_cols if c not in present]
    if missing:
        raise ValueError(f"Header mismatch in {path.name}: missing columns {missing}")


def _compute_age_band(days_birth: pd.Series) -> pd.Series:
    age_years = -days_birth.astype("float64") / 365.25
    bands = np.where(
        days_birth.isna(),
        "MISSING",
        np.where(
            age_years < 30.0,
            "<30",
            np.where(age_years < 45.0, "30-44", np.where(age_years < 60.0, "45-59", ">=60")),
        ),
    )
    return pd.Series(bands, index=days_birth.index, dtype="object")


def _safe_div(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray) -> np.ndarray:
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    out = np.full(num_arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(num_arr) & np.isfinite(den_arr) & (den_arr > 0.0)
    out[mask] = num_arr[mask] / den_arr[mask]
    return out


def _aggregate_bureau(
    path: Path,
    universe_idx: pd.Index,
    chunksize: int,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["bureau.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    part_aggs: list[pd.DataFrame] = []
    bureau_maps: list[pd.DataFrame] = []

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_CURR"].isna() | chunk["SK_ID_BUREAU"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        chunk_curr = chunk["SK_ID_CURR"].astype(np.int64)
        in_u = chunk_curr.isin(universe_idx)
        orphan_key_rows += int((~in_u).sum())
        chunk = chunk.loc[in_u]
        if chunk.empty:
            continue

        # Track unique SK_ID_BUREAU -> SK_ID_CURR mapping across all records in U
        bureau_maps.append(
            chunk[["SK_ID_BUREAU", "SK_ID_CURR"]].astype(np.int64)
        )

        # Point-in-time filter: DAYS_CREDIT < 0
        valid_time = chunk["DAYS_CREDIT"].notna() & (chunk["DAYS_CREDIT"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["DAYS_CREDIT"].min())
        cmax = float(chunk["DAYS_CREDIT"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        df_c = pd.DataFrame(
            {
                "SK_ID_CURR": chunk["SK_ID_CURR"].astype(np.int64).to_numpy(),
                "cnt": np.ones(len(chunk), dtype=np.int64),
                "days_sum": chunk["DAYS_CREDIT"].astype(np.float64).to_numpy(),
                "days_max": chunk["DAYS_CREDIT"].astype(np.float64).to_numpy(),
                "days_min": chunk["DAYS_CREDIT"].astype(np.float64).to_numpy(),
                "ovd_cnt": (chunk["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype(np.int64).to_numpy(),
                "max_ovd": chunk["CREDIT_DAY_OVERDUE"].fillna(0).astype(np.float64).to_numpy(),
                "credit_sum": chunk["AMT_CREDIT_SUM"].fillna(0.0).astype(np.float64).to_numpy(),
                "debt_sum": chunk["AMT_CREDIT_SUM_DEBT"].fillna(0.0).astype(np.float64).to_numpy(),
                "ovd_amt_sum": chunk["AMT_CREDIT_SUM_OVERDUE"].fillna(0.0).astype(np.float64).to_numpy(),
                "prolong_sum": chunk["CNT_CREDIT_PROLONG"].fillna(0).astype(np.int64).to_numpy(),
            }
        )
        g = df_c.groupby("SK_ID_CURR", sort=False).agg(
            cnt=("cnt", "sum"),
            days_sum=("days_sum", "sum"),
            days_max=("days_max", "max"),
            days_min=("days_min", "min"),
            ovd_cnt=("ovd_cnt", "sum"),
            max_ovd=("max_ovd", "max"),
            credit_sum=("credit_sum", "sum"),
            debt_sum=("debt_sum", "sum"),
            ovd_amt_sum=("ovd_amt_sum", "sum"),
            prolong_sum=("prolong_sum", "sum"),
        )
        part_aggs.append(g)

    # Validate unique SK_ID_BUREAU -> SK_ID_CURR mapping
    if bureau_maps:
        bm = pd.concat(bureau_maps, ignore_index=True).drop_duplicates()
        if bm["SK_ID_BUREAU"].duplicated().any():
            raise ValueError("Data integrity violation: SK_ID_BUREAU maps to multiple SK_ID_CURR values")
        bureau_to_curr = pd.Series(
            bm["SK_ID_CURR"].to_numpy(dtype=np.int64),
            index=bm["SK_ID_BUREAU"].to_numpy(dtype=np.int64),
        )
    else:
        bureau_to_curr = pd.Series(dtype=np.int64)

    if part_aggs:
        combined = pd.concat(part_aggs).groupby(level=0, sort=False).agg(
            cnt=("cnt", "sum"),
            days_sum=("days_sum", "sum"),
            days_max=("days_max", "max"),
            days_min=("days_min", "min"),
            ovd_cnt=("ovd_cnt", "sum"),
            max_ovd=("max_ovd", "max"),
            credit_sum=("credit_sum", "sum"),
            debt_sum=("debt_sum", "sum"),
            ovd_amt_sum=("ovd_amt_sum", "sum"),
            prolong_sum=("prolong_sum", "sum"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": combined.index.to_numpy(dtype=np.int64),
                "has_bureau_history": np.ones(len(combined), dtype=np.int8),
                "bureau_loan_count": combined["cnt"].to_numpy(dtype=np.int64),
                "bureau_days_credit_max": combined["days_max"].to_numpy(dtype=np.float64),
                "bureau_days_credit_min": combined["days_min"].to_numpy(dtype=np.float64),
                "bureau_days_credit_mean": _safe_div(combined["days_sum"], combined["cnt"]),
                "bureau_overdue_loan_count": combined["ovd_cnt"].to_numpy(dtype=np.int64),
                "bureau_max_day_overdue": combined["max_ovd"].to_numpy(dtype=np.float64),
                "bureau_credit_sum_total": combined["credit_sum"].to_numpy(dtype=np.float64),
                "bureau_debt_sum_total": combined["debt_sum"].to_numpy(dtype=np.float64),
                "bureau_debt_to_credit_ratio": _safe_div(combined["debt_sum"], combined["credit_sum"]),
                "bureau_overdue_to_credit_ratio": _safe_div(combined["ovd_amt_sum"], combined["credit_sum"]),
                "bureau_prolong_sum": combined["prolong_sum"].to_numpy(dtype=np.int64),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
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
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "bureau.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "DAYS_CREDIT",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, bureau_to_curr, stats


def _aggregate_bureau_balance(
    path: Path,
    bureau_to_curr: pd.Series,
    chunksize: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["bureau_balance.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    valid_bureaus = pd.Index(bureau_to_curr.index)
    stage1_parts: list[pd.DataFrame] = []

    bb_chunksize = max(chunksize, 1_000_000)
    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        dtype={"SK_ID_BUREAU": "float64", "MONTHS_BALANCE": "float64", "STATUS": "object"},
        chunksize=bb_chunksize,
    ):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_BUREAU"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        b_ids = chunk["SK_ID_BUREAU"].astype(np.int64)
        in_map = b_ids.isin(valid_bureaus)
        orphan_key_rows += int((~in_map).sum())
        chunk = chunk.loc[in_map]
        if chunk.empty:
            continue

        valid_time = chunk["MONTHS_BALANCE"].notna() & (chunk["MONTHS_BALANCE"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["MONTHS_BALANCE"].min())
        cmax = float(chunk["MONTHS_BALANCE"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        status = chunk["STATUS"].astype(str)
        ovd = status.isin(["1", "2", "3", "4", "5"]).astype(np.int64).to_numpy()
        norm = (status == "0").astype(np.int64).to_numpy()
        valid_m = ovd + norm
        cx = status.isin(["C", "X"]).astype(np.int64).to_numpy()

        df_c = pd.DataFrame(
            {
                "SK_ID_BUREAU": chunk["SK_ID_BUREAU"].astype(np.int64).to_numpy(),
                "ovd": ovd,
                "valid_m": valid_m,
                "cx": cx,
            }
        )
        stage1_parts.append(df_c.groupby("SK_ID_BUREAU", sort=False).sum())

    if stage1_parts:
        # Stage 1: complete aggregation at SK_ID_BUREAU grain
        s1 = pd.concat(stage1_parts).groupby(level=0, sort=False).sum()
        s1["SK_ID_CURR"] = bureau_to_curr.reindex(s1.index).to_numpy(dtype=np.int64)
        s1["ever_ovd"] = (s1["ovd"] > 0).astype(np.int64)
        s1["b_cnt"] = np.ones(len(s1), dtype=np.int64)

        # Stage 2: roll up to SK_ID_CURR grain via verified unique mapping
        s2 = s1.groupby("SK_ID_CURR", sort=False).agg(
            b_cnt=("b_cnt", "sum"),
            valid_m=("valid_m", "sum"),
            ovd=("ovd", "sum"),
            cx=("cx", "sum"),
            ever_ovd=("ever_ovd", "sum"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": s2.index.to_numpy(dtype=np.int64),
                "has_bureau_balance_history": np.ones(len(s2), dtype=np.int8),
                "bb_bureau_count": s2["b_cnt"].to_numpy(dtype=np.int64),
                "bb_valid_month_sum": s2["valid_m"].to_numpy(dtype=np.int64),
                "bb_overdue_month_sum": s2["ovd"].to_numpy(dtype=np.int64),
                "bb_cx_month_sum": s2["cx"].to_numpy(dtype=np.int64),
                "bb_overdue_month_ratio": _safe_div(s2["ovd"], s2["valid_m"]),
                "bb_ever_overdue_bureau_ratio": _safe_div(s2["ever_ovd"], s2["b_cnt"]),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
                "has_bureau_balance_history",
                "bb_bureau_count",
                "bb_valid_month_sum",
                "bb_overdue_month_sum",
                "bb_cx_month_sum",
                "bb_overdue_month_ratio",
                "bb_ever_overdue_bureau_ratio",
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "bureau_balance.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "MONTHS_BALANCE",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, stats


def _aggregate_previous_application(
    path: Path,
    universe_idx: pd.Index,
    chunksize: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["previous_application.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    part_aggs: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_CURR"].isna() | chunk["SK_ID_PREV"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        in_u = chunk["SK_ID_CURR"].astype(np.int64).isin(universe_idx)
        orphan_key_rows += int((~in_u).sum())
        chunk = chunk.loc[in_u]
        if chunk.empty:
            continue

        valid_time = chunk["DAYS_DECISION"].notna() & (chunk["DAYS_DECISION"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["DAYS_DECISION"].min())
        cmax = float(chunk["DAYS_DECISION"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        status = chunk["NAME_CONTRACT_STATUS"].astype(str)
        amt_app = chunk["AMT_APPLICATION"].astype(np.float64)
        amt_cred = chunk["AMT_CREDIT"].astype(np.float64)

        df_c = pd.DataFrame(
            {
                "SK_ID_CURR": chunk["SK_ID_CURR"].astype(np.int64).to_numpy(),
                "cnt": np.ones(len(chunk), dtype=np.int64),
                "ref_cnt": (status == "Refused").astype(np.int64).to_numpy(),
                "app_cnt": (status == "Approved").astype(np.int64).to_numpy(),
                "amt_app_sum": amt_app.fillna(0.0).to_numpy(),
                "amt_app_nonnull": amt_app.notna().astype(np.int64).to_numpy(),
                "amt_cred_sum": amt_cred.fillna(0.0).to_numpy(),
                "days_max": chunk["DAYS_DECISION"].astype(np.float64).to_numpy(),
            }
        )
        g = df_c.groupby("SK_ID_CURR", sort=False).agg(
            cnt=("cnt", "sum"),
            ref_cnt=("ref_cnt", "sum"),
            app_cnt=("app_cnt", "sum"),
            amt_app_sum=("amt_app_sum", "sum"),
            amt_app_nonnull=("amt_app_nonnull", "sum"),
            amt_cred_sum=("amt_cred_sum", "sum"),
            days_max=("days_max", "max"),
        )
        part_aggs.append(g)

    if part_aggs:
        c = pd.concat(part_aggs).groupby(level=0, sort=False).agg(
            cnt=("cnt", "sum"),
            ref_cnt=("ref_cnt", "sum"),
            app_cnt=("app_cnt", "sum"),
            amt_app_sum=("amt_app_sum", "sum"),
            amt_app_nonnull=("amt_app_nonnull", "sum"),
            amt_cred_sum=("amt_cred_sum", "sum"),
            days_max=("days_max", "max"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": c.index.to_numpy(dtype=np.int64),
                "has_prev_app_history": np.ones(len(c), dtype=np.int8),
                "prev_app_count": c["cnt"].to_numpy(dtype=np.int64),
                "prev_refused_count": c["ref_cnt"].to_numpy(dtype=np.int64),
                "prev_refused_ratio": _safe_div(c["ref_cnt"], c["cnt"]),
                "prev_approved_ratio": _safe_div(c["app_cnt"], c["cnt"]),
                "prev_amt_application_mean": _safe_div(c["amt_app_sum"], c["amt_app_nonnull"]),
                "prev_credit_to_app_ratio": _safe_div(c["amt_cred_sum"], c["amt_app_sum"]),
                "prev_days_decision_max": c["days_max"].to_numpy(dtype=np.float64),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
                "has_prev_app_history",
                "prev_app_count",
                "prev_refused_count",
                "prev_refused_ratio",
                "prev_approved_ratio",
                "prev_amt_application_mean",
                "prev_credit_to_app_ratio",
                "prev_days_decision_max",
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "previous_application.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "DAYS_DECISION",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, stats


def _aggregate_pos_cash(
    path: Path,
    universe_idx: pd.Index,
    chunksize: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["POS_CASH_balance.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    stage1_parts: list[pd.DataFrame] = []
    pos_chunksize = max(chunksize, 1_000_000)
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=pos_chunksize):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_CURR"].isna() | chunk["SK_ID_PREV"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        in_u = chunk["SK_ID_CURR"].astype(np.int64).isin(universe_idx)
        orphan_key_rows += int((~in_u).sum())
        chunk = chunk.loc[in_u]
        if chunk.empty:
            continue

        valid_time = chunk["MONTHS_BALANCE"].notna() & (chunk["MONTHS_BALANCE"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["MONTHS_BALANCE"].min())
        cmax = float(chunk["MONTHS_BALANCE"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        df_c = pd.DataFrame(
            {
                "SK_ID_CURR": chunk["SK_ID_CURR"].astype(np.int32).to_numpy(),
                "SK_ID_PREV": chunk["SK_ID_PREV"].astype(np.int32).to_numpy(),
                "max_dpd": chunk["SK_DPD"].fillna(0).astype(np.int32).to_numpy(),
                "max_dpd_def": chunk["SK_DPD_DEF"].fillna(0).astype(np.int32).to_numpy(),
                "months": np.ones(len(chunk), dtype=np.int32),
            }
        )
        g = df_c.groupby(["SK_ID_CURR", "SK_ID_PREV"], sort=False).agg(
            max_dpd=("max_dpd", "max"),
            max_dpd_def=("max_dpd_def", "max"),
            months=("months", "sum"),
        )
        stage1_parts.append(g)

    if stage1_parts:
        # Stage 1: contract grain (SK_ID_CURR, SK_ID_PREV)
        s1 = (
            pd.concat(stage1_parts)
            .groupby(level=[0, 1], sort=False)
            .agg(
                max_dpd=("max_dpd", "max"),
                max_dpd_def=("max_dpd_def", "max"),
                months=("months", "sum"),
            )
            .reset_index()
        )
        s1["has_dpd"] = (s1["max_dpd"] > 0).astype(np.int64)
        s1["c_cnt"] = np.ones(len(s1), dtype=np.int64)

        # Stage 2: applicant grain (SK_ID_CURR)
        s2 = s1.groupby("SK_ID_CURR", sort=False).agg(
            c_cnt=("c_cnt", "sum"),
            max_dpd=("max_dpd", "max"),
            max_dpd_def=("max_dpd_def", "max"),
            dpd_c=("has_dpd", "sum"),
            months=("months", "sum"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": s2.index.to_numpy(dtype=np.int64),
                "has_pos_history": np.ones(len(s2), dtype=np.int8),
                "pos_contract_count": s2["c_cnt"].to_numpy(dtype=np.int64),
                "pos_max_dpd": s2["max_dpd"].to_numpy(dtype=np.float64),
                "pos_max_dpd_def": s2["max_dpd_def"].to_numpy(dtype=np.float64),
                "pos_dpd_contract_ratio": _safe_div(s2["dpd_c"], s2["c_cnt"]),
                "pos_months_count": s2["months"].to_numpy(dtype=np.int64),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
                "has_pos_history",
                "pos_contract_count",
                "pos_max_dpd",
                "pos_max_dpd_def",
                "pos_dpd_contract_ratio",
                "pos_months_count",
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "POS_CASH_balance.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "MONTHS_BALANCE",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, stats


def _aggregate_credit_card(
    path: Path,
    universe_idx: pd.Index,
    chunksize: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["credit_card_balance.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    part_aggs: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_CURR"].isna() | chunk["SK_ID_PREV"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        in_u = chunk["SK_ID_CURR"].astype(np.int64).isin(universe_idx)
        orphan_key_rows += int((~in_u).sum())
        chunk = chunk.loc[in_u]
        if chunk.empty:
            continue

        valid_time = chunk["MONTHS_BALANCE"].notna() & (chunk["MONTHS_BALANCE"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["MONTHS_BALANCE"].min())
        cmax = float(chunk["MONTHS_BALANCE"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        # Strictly include only rows with limit > 0 AND known balance in utilization ratio
        lim = chunk["AMT_CREDIT_LIMIT_ACTUAL"].astype(np.float64)
        bal = chunk["AMT_BALANCE"].astype(np.float64)
        valid_util = (lim > 0.0) & bal.notna()
        draw = chunk["AMT_DRAWINGS_CURRENT"].astype(np.float64)

        df_c = pd.DataFrame(
            {
                "SK_ID_CURR": chunk["SK_ID_CURR"].astype(np.int64).to_numpy(),
                "cnt": np.ones(len(chunk), dtype=np.int64),
                "util_bal": np.where(valid_util, bal.fillna(0.0).to_numpy(), 0.0),
                "util_lim": np.where(valid_util, lim.fillna(0.0).to_numpy(), 0.0),
                "max_dpd": chunk["SK_DPD"].fillna(0).astype(np.float64).to_numpy(),
                "dpd_cnt": (chunk["SK_DPD"].fillna(0) > 0).astype(np.int64).to_numpy(),
                "draw_sum": draw.fillna(0.0).to_numpy(),
                "draw_cnt": draw.notna().astype(np.int64).to_numpy(),
            }
        )
        g = df_c.groupby("SK_ID_CURR", sort=False).agg(
            cnt=("cnt", "sum"),
            util_bal=("util_bal", "sum"),
            util_lim=("util_lim", "sum"),
            max_dpd=("max_dpd", "max"),
            dpd_cnt=("dpd_cnt", "sum"),
            draw_sum=("draw_sum", "sum"),
            draw_cnt=("draw_cnt", "sum"),
        )
        part_aggs.append(g)

    if part_aggs:
        c = pd.concat(part_aggs).groupby(level=0, sort=False).agg(
            cnt=("cnt", "sum"),
            util_bal=("util_bal", "sum"),
            util_lim=("util_lim", "sum"),
            max_dpd=("max_dpd", "max"),
            dpd_cnt=("dpd_cnt", "sum"),
            draw_sum=("draw_sum", "sum"),
            draw_cnt=("draw_cnt", "sum"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": c.index.to_numpy(dtype=np.int64),
                "has_cc_history": np.ones(len(c), dtype=np.int8),
                "cc_month_count": c["cnt"].to_numpy(dtype=np.int64),
                "cc_utilization_ratio": _safe_div(c["util_bal"], c["util_lim"]),
                "cc_max_dpd": c["max_dpd"].to_numpy(dtype=np.float64),
                "cc_dpd_month_ratio": _safe_div(c["dpd_cnt"], c["cnt"]),
                "cc_drawings_mean": _safe_div(c["draw_sum"], c["draw_cnt"]),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
                "has_cc_history",
                "cc_month_count",
                "cc_utilization_ratio",
                "cc_max_dpd",
                "cc_dpd_month_ratio",
                "cc_drawings_mean",
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "credit_card_balance.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "MONTHS_BALANCE",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, stats


def _aggregate_installments(
    path: Path,
    universe_idx: pd.Index,
    chunksize: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    usecols = list(REQUIRED_CSV_COLUMNS["installments_payments.csv"])
    raw_rows = 0
    null_key_rows = 0
    orphan_key_rows = 0
    future_rows = 0
    retained_rows = 0
    min_time: float | None = None
    max_time: float | None = None

    stage1_parts: list[pd.DataFrame] = []
    inst_chunksize = max(chunksize, 1_000_000)

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=inst_chunksize):
        raw_rows += len(chunk)
        null_mask = chunk["SK_ID_CURR"].isna() | chunk["SK_ID_PREV"].isna() | chunk["NUM_INSTALMENT_NUMBER"].isna()
        null_key_rows += int(null_mask.sum())
        chunk = chunk.loc[~null_mask]
        if chunk.empty:
            continue

        in_u = chunk["SK_ID_CURR"].astype(np.int64).isin(universe_idx)
        orphan_key_rows += int((~in_u).sum())
        chunk = chunk.loc[in_u]
        if chunk.empty:
            continue

        # Only due dates strictly before application date (DAYS_INSTALMENT < 0)
        valid_time = chunk["DAYS_INSTALMENT"].notna() & (chunk["DAYS_INSTALMENT"] < 0)
        future_rows += int((~valid_time).sum())
        chunk = chunk.loc[valid_time]
        if chunk.empty:
            continue

        retained_rows += len(chunk)
        cmin = float(chunk["DAYS_INSTALMENT"].min())
        cmax = float(chunk["DAYS_INSTALMENT"].max())
        min_time = cmin if min_time is None else min(min_time, cmin)
        max_time = cmax if max_time is None else max(max_time, cmax)

        # CRITICAL point-in-time rule: ONLY count payments with DAYS_ENTRY_PAYMENT < 0
        entry_days = chunk["DAYS_ENTRY_PAYMENT"].to_numpy(dtype=np.float64)
        due_days = chunk["DAYS_INSTALMENT"].to_numpy(dtype=np.float64)
        amt_due = chunk["AMT_INSTALMENT"].fillna(0.0).to_numpy(dtype=np.float64)
        amt_pay_raw = chunk["AMT_PAYMENT"].fillna(0.0).to_numpy(dtype=np.float64)

        paid_before_app = np.isfinite(entry_days) & (entry_days < 0.0)
        valid_paid = np.where(paid_before_app, amt_pay_raw, 0.0)
        late_paid = (paid_before_app & (entry_days > due_days)).astype(np.int8)

        df_c = pd.DataFrame(
            {
                "SK_ID_CURR": chunk["SK_ID_CURR"].astype(np.int32).to_numpy(),
                "SK_ID_PREV": chunk["SK_ID_PREV"].astype(np.int32).to_numpy(),
                "VER": chunk["NUM_INSTALMENT_VERSION"].fillna(-1).astype(np.int32).to_numpy(),
                "NUM": chunk["NUM_INSTALMENT_NUMBER"].astype(np.int32).to_numpy(),
                "due_amt": amt_due,
                "paid_amt": valid_paid,
                "is_late": late_paid,
            }
        )
        g = df_c.groupby(["SK_ID_CURR", "SK_ID_PREV", "VER", "NUM"], sort=False).agg(
            due_amt=("due_amt", "max"),
            paid_amt=("paid_amt", "sum"),
            is_late=("is_late", "max"),
        )
        stage1_parts.append(g)

    if stage1_parts:
        # Stage 1: merge split payments across chunks by exact instalment key;
        # count AMT_INSTALMENT ONCE per instalment via max()
        s1 = (
            pd.concat(stage1_parts)
            .groupby(level=[0, 1, 2, 3], sort=False)
            .agg(
                due_amt=("due_amt", "max"),
                paid_amt=("paid_amt", "sum"),
                is_late=("is_late", "max"),
            )
            .reset_index(level=[1, 2, 3], drop=True)
        )
        s1["due_cnt"] = np.ones(len(s1), dtype=np.int64)
        s1["underpaid"] = ((s1["due_amt"] > 0.0) & (s1["paid_amt"] < s1["due_amt"] - 1e-4)).astype(np.int64)
        s1["is_late"] = s1["is_late"].astype(np.int64)

        # Stage 2: roll up to applicant grain SK_ID_CURR
        s2 = s1.groupby(level=0, sort=False).agg(
            due_cnt=("due_cnt", "sum"),
            underpaid=("underpaid", "sum"),
            is_late=("is_late", "sum"),
            due_amt=("due_amt", "sum"),
            paid_amt=("paid_amt", "sum"),
        )
        agg = pd.DataFrame(
            {
                "SK_ID_CURR": s2.index.to_numpy(dtype=np.int64),
                "has_inst_history": np.ones(len(s2), dtype=np.int8),
                "inst_due_count": s2["due_cnt"].to_numpy(dtype=np.int64),
                "inst_underpaid_count": s2["underpaid"].to_numpy(dtype=np.int64),
                "inst_underpaid_ratio": _safe_div(s2["underpaid"], s2["due_cnt"]),
                "inst_paid_to_due_ratio": _safe_div(s2["paid_amt"], s2["due_amt"]),
                "inst_late_ratio": _safe_div(s2["is_late"], s2["due_cnt"]),
                "inst_due_amt_sum": s2["due_amt"].to_numpy(dtype=np.float64),
                "inst_paid_amt_sum": s2["paid_amt"].to_numpy(dtype=np.float64),
            }
        )
    else:
        agg = pd.DataFrame(
            columns=[
                "SK_ID_CURR",
                "has_inst_history",
                "inst_due_count",
                "inst_underpaid_count",
                "inst_underpaid_ratio",
                "inst_paid_to_due_ratio",
                "inst_late_ratio",
                "inst_due_amt_sum",
                "inst_paid_amt_sum",
            ]
        )

    assert agg["SK_ID_CURR"].is_unique
    stats = {
        "table": "installments_payments.csv",
        "raw_rows": raw_rows,
        "null_key_rows": null_key_rows,
        "orphan_key_rows": orphan_key_rows,
        "future_excluded_rows": future_rows,
        "retained_rows": retained_rows,
        "unique_sk_id_curr": int(len(agg)),
        "time_column": "DAYS_INSTALMENT",
        "min_time": min_time,
        "max_time": max_time,
    }
    return agg, stats


def run_seven_table_ingest(
    raw_dir: str | Path,
    mode: str = "demo",
    chunksize: int = 500_000,
    compute_file_digests: bool = True,
) -> IngestResult:
    """Ingest and reconcile all 7 tables from raw_dir into isolated features & labels."""
    t0 = time.perf_counter()
    base = Path(raw_dir)
    if not base.exists():
        raise FileNotFoundError(f"Input directory does not exist: {base}")

    # Fail-fast header & existence validation across all 7 tables
    digests: dict[str, str] = {}
    for fname, req_cols in REQUIRED_CSV_COLUMNS.items():
        fpath = base / fname
        _validate_csv_header(fpath, req_cols)
        digests[fname] = _file_sha256(fpath) if compute_file_digests else f"size:{fpath.stat().st_size}"

    combined_hash = hashlib.sha256(
        "|".join(f"{k}:{digests[k]}" for k in sorted(digests)).encode("utf-8")
    ).hexdigest()

    # 1. Load application_train.csv (strict key & label validation)
    app_path = base / "application_train.csv"
    app_raw = pd.read_csv(app_path, usecols=list(REQUIRED_CSV_COLUMNS["application_train.csv"]))
    raw_app_rows = len(app_raw)
    null_app_keys = int(app_raw["SK_ID_CURR"].isna().sum())
    if null_app_keys > 0:
        raise ValueError(f"application_train.csv has {null_app_keys} null SK_ID_CURR keys")
    app_raw["SK_ID_CURR"] = app_raw["SK_ID_CURR"].astype(np.int64)
    if not app_raw["SK_ID_CURR"].is_unique:
        raise ValueError("application_train.csv violates primary key uniqueness on SK_ID_CURR")

    valid_targets = app_raw["TARGET"].isin([0, 1]) & app_raw["TARGET"].notna()
    if not bool(valid_targets.all()):
        raise ValueError("application_train.csv contains invalid TARGET values outside {0, 1}")
    app_raw["TARGET"] = app_raw["TARGET"].astype(np.int64)

    universe_idx = pd.Index(app_raw["SK_ID_CURR"])
    base_bad_rate = float(app_raw["TARGET"].mean())

    # Isolate labels & audit-only subgroup dimensions (age_band from DAYS_BIRTH)
    labels_df = pd.DataFrame(
        {
            "SK_ID_CURR": app_raw["SK_ID_CURR"].to_numpy(dtype=np.int64),
            "TARGET": app_raw["TARGET"].to_numpy(dtype=np.int64),
            "age_band": _compute_age_band(app_raw["DAYS_BIRTH"]).to_numpy(),
            "contract_type": app_raw["NAME_CONTRACT_TYPE"].fillna("MISSING").astype(str).to_numpy(),
        }
    )

    # Construct main-table non-protected features (sentinel cleaning + safe ratios)
    days_emp = app_raw["DAYS_EMPLOYED"].astype(np.float64)
    emp_anom = (days_emp == DAYS_EMPLOYED_SENTINEL).astype(np.int8)
    days_emp_clean = days_emp.mask(days_emp == DAYS_EMPLOYED_SENTINEL, np.nan)
    employed_years = np.where(days_emp_clean.notna(), np.maximum(0.0, -days_emp_clean / 365.25), np.nan)

    ext_mat = app_raw[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].astype(np.float64)
    ext_cnt = ext_mat.notna().sum(axis=1).astype(np.int64)
    ext_mean = ext_mat.mean(axis=1)
    ext_min = ext_mat.min(axis=1)

    fact = pd.DataFrame(
        {
            "SK_ID_CURR": app_raw["SK_ID_CURR"].to_numpy(dtype=np.int64),
            "name_contract_type": app_raw["NAME_CONTRACT_TYPE"].astype("object"),
            "flag_own_car": app_raw["FLAG_OWN_CAR"].astype("object"),
            "flag_own_realty": app_raw["FLAG_OWN_REALTY"].astype("object"),
            "cnt_children": app_raw["CNT_CHILDREN"].astype(np.float64),
            "amt_income_total": app_raw["AMT_INCOME_TOTAL"].astype(np.float64),
            "amt_credit": app_raw["AMT_CREDIT"].astype(np.float64),
            "amt_annuity": app_raw["AMT_ANNUITY"].astype(np.float64),
            "amt_goods_price": app_raw["AMT_GOODS_PRICE"].astype(np.float64),
            "name_income_type": app_raw["NAME_INCOME_TYPE"].astype("object"),
            "name_education_type": app_raw["NAME_EDUCATION_TYPE"].astype("object"),
            "name_housing_type": app_raw["NAME_HOUSING_TYPE"].astype("object"),
            "region_population_relative": app_raw["REGION_POPULATION_RELATIVE"].astype(np.float64),
            "days_employed_clean": days_emp_clean.to_numpy(dtype=np.float64),
            "days_employed_anomaly_flag": emp_anom.to_numpy(dtype=np.int8),
            "employed_years": employed_years,
            "days_registration": app_raw["DAYS_REGISTRATION"].astype(np.float64),
            "days_id_publish": app_raw["DAYS_ID_PUBLISH"].astype(np.float64),
            "own_car_age": app_raw["OWN_CAR_AGE"].astype(np.float64),
            "region_rating_client": app_raw["REGION_RATING_CLIENT"].astype(np.float64),
            "region_rating_client_w_city": app_raw["REGION_RATING_CLIENT_W_CITY"].astype(np.float64),
            "ext_source_1": ext_mat["EXT_SOURCE_1"].to_numpy(dtype=np.float64),
            "ext_source_2": ext_mat["EXT_SOURCE_2"].to_numpy(dtype=np.float64),
            "ext_source_3": ext_mat["EXT_SOURCE_3"].to_numpy(dtype=np.float64),
            "ext_source_mean": ext_mean.to_numpy(dtype=np.float64),
            "ext_source_min": ext_min.to_numpy(dtype=np.float64),
            "ext_source_count": ext_cnt.to_numpy(dtype=np.int64),
            "obs_30_cnt_social_circle": app_raw["OBS_30_CNT_SOCIAL_CIRCLE"].astype(np.float64),
            "def_30_cnt_social_circle": app_raw["DEF_30_CNT_SOCIAL_CIRCLE"].astype(np.float64),
            "days_last_phone_change": app_raw["DAYS_LAST_PHONE_CHANGE"].astype(np.float64),
            "amt_req_credit_bureau_mon": app_raw["AMT_REQ_CREDIT_BUREAU_MON"].astype(np.float64),
            "amt_req_credit_bureau_qrt": app_raw["AMT_REQ_CREDIT_BUREAU_QRT"].astype(np.float64),
            "amt_req_credit_bureau_year": app_raw["AMT_REQ_CREDIT_BUREAU_YEAR"].astype(np.float64),
            "credit_to_income_ratio": _safe_div(app_raw["AMT_CREDIT"], app_raw["AMT_INCOME_TOTAL"]),
            "annuity_to_income_ratio": _safe_div(app_raw["AMT_ANNUITY"], app_raw["AMT_INCOME_TOTAL"]),
            "credit_to_annuity_ratio": _safe_div(app_raw["AMT_CREDIT"], app_raw["AMT_ANNUITY"]),
            "credit_to_goods_ratio": _safe_div(app_raw["AMT_CREDIT"], app_raw["AMT_GOODS_PRICE"]),
        }
    )
    del app_raw

    # 2–7. Aggregate 6 behavioral tables independently to UNIQUE(SK_ID_CURR)
    agg_bureau, bureau_to_curr, st_bureau = _aggregate_bureau(base / "bureau.csv", universe_idx, chunksize)
    agg_bb, st_bb = _aggregate_bureau_balance(base / "bureau_balance.csv", bureau_to_curr, chunksize)
    del bureau_to_curr
    agg_prev, st_prev = _aggregate_previous_application(base / "previous_application.csv", universe_idx, chunksize)
    agg_pos, st_pos = _aggregate_pos_cash(base / "POS_CASH_balance.csv", universe_idx, chunksize)
    agg_cc, st_cc = _aggregate_credit_card(base / "credit_card_balance.csv", universe_idx, chunksize)
    agg_inst, st_inst = _aggregate_installments(base / "installments_payments.csv", universe_idx, chunksize)

    table_stats: list[dict[str, Any]] = [
        {
            "table": "application_train.csv",
            "sha256_prefix": digests["application_train.csv"][:16],
            "raw_rows": raw_app_rows,
            "null_key_rows": null_app_keys,
            "orphan_key_rows": 0,
            "future_excluded_rows": 0,
            "retained_rows": raw_app_rows,
            "unique_sk_id_curr": raw_app_rows,
            "time_column": "application_date (t=0)",
            "min_time": 0.0,
            "max_time": 0.0,
            "join_step_rows": raw_app_rows,
            "join_step_unique_keys": raw_app_rows,
            "left_only_diff": 0,
            "right_only_diff": 0,
            "bad_rate_after_step": round(base_bad_rate, 6),
        }
    ]

    # Sequential LEFT JOIN with strict per-step anti-fanout reconciliation
    join_steps: list[tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]] = [
        (
            agg_bureau,
            st_bureau,
            {
                "has_bureau_history": 0,
                "bureau_loan_count": 0,
                "bureau_overdue_loan_count": 0,
                "bureau_credit_sum_total": 0.0,
                "bureau_debt_sum_total": 0.0,
                "bureau_prolong_sum": 0,
            },
        ),
        (
            agg_bb,
            st_bb,
            {
                "has_bureau_balance_history": 0,
                "bb_bureau_count": 0,
                "bb_valid_month_sum": 0,
                "bb_overdue_month_sum": 0,
                "bb_cx_month_sum": 0,
            },
        ),
        (
            agg_prev,
            st_prev,
            {
                "has_prev_app_history": 0,
                "prev_app_count": 0,
                "prev_refused_count": 0,
            },
        ),
        (
            agg_pos,
            st_pos,
            {
                "has_pos_history": 0,
                "pos_contract_count": 0,
                "pos_months_count": 0,
            },
        ),
        (
            agg_cc,
            st_cc,
            {
                "has_cc_history": 0,
                "cc_month_count": 0,
            },
        ),
        (
            agg_inst,
            st_inst,
            {
                "has_inst_history": 0,
                "inst_due_count": 0,
                "inst_underpaid_count": 0,
                "inst_due_amt_sum": 0.0,
                "inst_paid_amt_sum": 0.0,
            },
        ),
    ]

    for agg_df, st, fill_zeros in join_steps:
        if not agg_df["SK_ID_CURR"].is_unique:
            raise ValueError(f"Fanout detected before join on {st['table']}")
        right_keys = pd.Index(agg_df["SK_ID_CURR"])
        right_outside_u = int((~right_keys.isin(universe_idx)).sum())
        if right_outside_u > 0:
            raise ValueError(f"Non-universe keys leaked in {st['table']}: {right_outside_u}")

        fact = fact.merge(agg_df, on="SK_ID_CURR", how="left", validate="one_to_one")
        for col, zero_val in fill_zeros.items():
            fact[col] = fact[col].fillna(zero_val)

        step_rows = len(fact)
        step_unique = int(fact["SK_ID_CURR"].nunique())
        left_diff = int(len(universe_idx.difference(pd.Index(fact["SK_ID_CURR"]))))
        right_diff = int(len(pd.Index(fact["SK_ID_CURR"]).difference(universe_idx)))
        if step_rows != raw_app_rows or step_unique != raw_app_rows or left_diff != 0 or right_diff != 0:
            raise ValueError(
                f"Join reconciliation failed after {st['table']}: "
                f"rows={step_rows}, unique={step_unique}, expected={raw_app_rows}"
            )

        st_out = dict(st)
        st_out["sha256_prefix"] = digests[st["table"]][:16]
        st_out["join_step_rows"] = step_rows
        st_out["join_step_unique_keys"] = step_unique
        st_out["left_only_diff"] = left_diff
        st_out["right_only_diff"] = right_diff
        st_out["bad_rate_after_step"] = round(base_bad_rate, 6)
        table_stats.append(st_out)

    # Final column ordering and strict protected-attribute / target isolation assertion
    ordered_cols = ["SK_ID_CURR", *ALL_CANDIDATE_FEATURES]
    fact = fact[ordered_cols]
    assert_no_protected_columns(fact.columns, allow_key=True)
    assert "TARGET" not in fact.columns

    # Sort deterministically by SK_ID_CURR ascending
    fact = fact.sort_values("SK_ID_CURR", ascending=True).reset_index(drop=True)
    labels_df = labels_df.sort_values("SK_ID_CURR", ascending=True).reset_index(drop=True)
    assert (fact["SK_ID_CURR"].to_numpy() == labels_df["SK_ID_CURR"].to_numpy()).all()

    elapsed = round(time.perf_counter() - t0, 3)
    reconciliation = {
        "mode": mode,
        "feature_version": FEATURE_VERSION,
        "input_digest": combined_hash,
        "main_table_rows": raw_app_rows,
        "fact_table_rows": int(len(fact)),
        "fact_unique_keys": int(fact["SK_ID_CURR"].nunique()),
        "main_table_retention_rate": 1.0,
        "symmetric_key_diff": 0,
        "zero_fanout_verified": True,
        "target_isolated": True,
        "protected_attributes_excluded": True,
        "overall_bad_rate": round(base_bad_rate, 6),
        "elapsed_seconds": elapsed,
        "tables": table_stats,
    }
    return IngestResult(
        features_df=fact,
        labels_df=labels_df,
        reconciliation=reconciliation,
        input_digest=combined_hash,
        elapsed_seconds=elapsed,
    )
