"""Business analytics frontier: Proxy-OOT PSI audit, multi-objective EV & reject-inference sensitivity, and underwriting review queue export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit.config import DEFAULT_SEED
from credit.models.metrics import compute_score_psi
from credit.scorecard.model import CreditScorecard
from credit.strategy.portfolio import _rank_order
from credit.strategy.pricing import evaluate_applicant_pricing, evaluate_portfolio_decisions

FRONTIER_APPROVAL_TARGETS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90)
FRONTIER_LGD_GRID: tuple[float, ...] = (0.45, 0.65, 0.85)
FRONTIER_NIM_GRID: tuple[float, ...] = (0.06, 0.10, 0.15)
FRONTIER_REJECT_MULT_GRID: tuple[float, ...] = (1.0, 1.5, 2.5)
ANCHOR_APPROVAL_RATE: float = 0.70

STRATEGY_LABELS: dict[str, str] = {
    "baseline_rule": "Strategy A: Simple Rule (EXT_SOURCE + Credit/Income)",
    "scorecard_woe": "Strategy B: Monotonic WOE/IV PDO 600/20 Scorecard",
    "lgbm_challenger": "Strategy C: LightGBM Challenger",
}

ASSUMPTION_SCOPE_TAG = "offline_sensitivity_assumption_not_observed_profit"

DECISION_BUCKET_MAP: dict[str, str] = {
    "APPROVE": "APPROVE",
    "REVIEW": "MANUAL_REVIEW",
    "REJECT": "DECLINE",
}


def compute_baseline_rule_risk(df: pd.DataFrame) -> np.ndarray:
    """Compute a transparent, zero-ML heuristic risk score (higher = riskier).

    Combines two classic underwriting signals present in the non-protected feature set:
    - ext_source_mean (higher = safer; missing imputed conservatively to 0.50)
    - credit_to_income_ratio (higher = riskier; missing imputed to 3.50, capped at 10.0)
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64)

    if "ext_source_mean" in df.columns:
        ext = pd.to_numeric(df["ext_source_mean"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        ext = np.full(n, np.nan, dtype=np.float64)
    ext_filled = np.where(np.isfinite(ext), np.clip(ext, 0.0, 1.0), 0.50)

    if "credit_to_income_ratio" in df.columns:
        cti = pd.to_numeric(df["credit_to_income_ratio"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        cti = np.full(n, np.nan, dtype=np.float64)
    cti_filled = np.where(np.isfinite(cti), np.clip(cti, 0.0, 10.0), 3.50)

    return 0.80 * (1.0 - ext_filled) + 0.20 * (cti_filled / 10.0)


def audit_proxy_oot_suitability(
    train_scores_pdo: np.ndarray,
    oot_scores_pdo: np.ndarray,
    split_summary: dict[str, Any],
    feature_psi_rows: list[dict[str, Any]],
    monotonicity_audit: list[dict[str, Any]] | None = None,
    train_pd_lgbm: np.ndarray | None = None,
    oot_pd_lgbm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit proxy-OOT split suitability using score/feature PSI and bin monotonicity."""
    sc_psi = compute_score_psi(train_scores_pdo, oot_scores_pdo)
    lgb_psi = (
        compute_score_psi(train_pd_lgbm, oot_pd_lgbm)
        if train_pd_lgbm is not None and oot_pd_lgbm is not None
        else None
    )

    valid_fpsi = [
        {
            "feature": str(r["feature"]),
            "psi": float(r["psi"]),
            "status": str(r.get("status", "ok")),
        }
        for r in feature_psi_rows
        if r.get("psi") is not None
    ]
    valid_fpsi.sort(key=lambda r: r["psi"], reverse=True)
    psi_vals = np.asarray([r["psi"] for r in valid_fpsi], dtype=np.float64) if valid_fpsi else np.array([], dtype=np.float64)

    max_feat = valid_fpsi[0] if valid_fpsi else {"feature": None, "psi": None, "status": "unavailable"}
    feature_psi_summary = {
        "n_features": len(valid_fpsi),
        "median_psi": round(float(np.median(psi_vals)), 6) if len(psi_vals) > 0 else None,
        "max_psi": round(float(max_feat["psi"]), 6) if max_feat["psi"] is not None else None,
        "max_psi_feature": max_feat["feature"],
        "n_warning_ge_0_10": int(sum(1 for r in valid_fpsi if r["psi"] >= 0.10)),
        "n_review_ge_0_25": int(sum(1 for r in valid_fpsi if r["psi"] >= 0.25)),
        "top_features": valid_fpsi[:10],
    }

    reversals: list[dict[str, Any]] = []
    total_mono_features = 0
    if monotonicity_audit:
        total_mono_features = len(monotonicity_audit)
        for item in monotonicity_audit:
            oot_info = item.get("splits", {}).get("oot_proxy_test", {})
            rev_cnt = int(oot_info.get("reversal_count", 0))
            if rev_cnt > 0:
                reversals.append(
                    {
                        "feature": str(item["feature"]),
                        "direction": str(item.get("direction", "")),
                        "reversal_count": rev_cnt,
                        "max_reversal_magnitude": float(oot_info.get("max_reversal_magnitude", 0.0)),
                    }
                )
        reversals.sort(key=lambda x: x["max_reversal_magnitude"], reverse=True)

    return {
        "suitability_verdict": "proxy_oot_holdout_only_not_calendar_oot",
        "split_summary": {
            "total_rows": split_summary.get("total_rows"),
            "train_count": split_summary.get("counts", {}).get("train"),
            "oot_proxy_count": split_summary.get("counts", {}).get("oot_proxy_test"),
            "train_bad_rate": split_summary.get("bad_rates", {}).get("train"),
            "oot_proxy_bad_rate": split_summary.get("bad_rates", {}).get("oot_proxy_test"),
            "oot_boundary_sk_id_curr": split_summary.get("oot_boundary_sk_id_curr"),
        },
        "score_psi": {
            "scorecard_pdo": {"psi": sc_psi["psi"], "status": sc_psi["status"]},
            "lightgbm_pd": (
                {"psi": lgb_psi["psi"], "status": lgb_psi["status"]} if lgb_psi is not None else None
            ),
        },
        "feature_psi_summary": feature_psi_summary,
        "monotonicity_oot_summary": {
            "total_features": total_mono_features,
            "strictly_monotonic_oot": total_mono_features - len(reversals),
            "features_with_reversals": len(reversals),
            "reversals": reversals,
        },
        "limitations": [
            "Public Home Credit CSVs lack absolute application calendar timestamps; tail-15% SK_ID_CURR is strictly a proxy-OOT stress split.",
            "Near-zero score PSI and feature PSI between train and oot_proxy_test indicate near-i.i.d. covariate distribution rather than macroeconomic or vintage drift.",
            "Consequently, oot_proxy_test validates anti-leakage ranking and calibration consistency, NOT true calendar out-of-time stability or post-launch drift resilience.",
        ],
    }


def compute_business_frontier_sensitivity(
    sk_id_curr: np.ndarray,
    y_true: np.ndarray,
    amt_credit: np.ndarray,
    risk_by_strategy: dict[str, np.ndarray],
    scorecard_points: np.ndarray | None = None,
    approval_targets: tuple[float, ...] = FRONTIER_APPROVAL_TARGETS,
    lgd_grid: tuple[float, ...] = FRONTIER_LGD_GRID,
    nim_grid: tuple[float, ...] = FRONTIER_NIM_GRID,
    reject_mult_grid: tuple[float, ...] = FRONTIER_REJECT_MULT_GRID,
    anchor_strategy: str = "scorecard_woe",
    anchor_approval_rate: float = ANCHOR_APPROVAL_RATE,
) -> pd.DataFrame:
    """Compute multi-objective approval x bad-rate x static EV frontier with reject-inference stress.

    Method (explicit offline sensitivity assumption, NOT observed profit or reject repayment):
    - Each strategy ranks applicants ascending by its risk score (tie-broken by SK_ID_CURR).
    - The historical anchor approved region is defined by `anchor_strategy` at `anchor_approval_rate`
      (default: Scorecard B at 70%). Applicants outside that anchor form the "rejected tail".
    - For any strategy's approved set A, partition A into:
        * A_core = A intersect Anchor_Approved (baseline observed bad rate & bad exposure)
        * A_tail = A \\ Anchor_Approved (rejected-tail expansion or swap-in slice)
    - Under reject-inference multiplier m in {1.0, 1.5, 2.5}, A_tail's bad rate and bad-exposure
      share are scaled by m (capped at 1.0):
        EV_core    = EAD_core * [(1 - ead_br_core) * nim - ead_br_core * lgd]
        EV_tail(m) = EAD_tail * [(1 - min(1, ead_br_tail * m)) * nim - min(1, ead_br_tail * m) * lgd]
        Static_EV  = EV_core + EV_tail(m)
      At m = 1.0, Static_EV equals exact realized-label static EV sum_{i in A} EAD_i * [(1 - y_i)*nim - y_i*lgd].
    """
    keys = np.asarray(sk_id_curr, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    ead = np.maximum(0.0, np.asarray(amt_credit, dtype=np.float64))
    n = len(keys)
    if n == 0:
        raise ValueError("Cannot compute business frontier on empty dataset")
    if anchor_strategy not in risk_by_strategy:
        raise ValueError(f"Anchor strategy {anchor_strategy!r} missing from risk_by_strategy")

    pts_arr = np.asarray(scorecard_points, dtype=np.int64) if scorecard_points is not None else None
    sorted_targets = tuple(sorted(float(r) for r in approval_targets))

    # Define historical anchor approved mask (Scorecard 70% anchor)
    anchor_order = _rank_order(np.asarray(risk_by_strategy[anchor_strategy], dtype=np.float64), keys)
    k_anchor = int(math.floor(n * anchor_approval_rate))
    anchor_mask = np.zeros(n, dtype=bool)
    anchor_mask[anchor_order[:k_anchor]] = True

    # Precompute strategy slices per approval target (fast vectorized aggregation)
    slice_cache: dict[tuple[str, float], dict[str, Any]] = {}
    for strat_name, risk_arr in risk_by_strategy.items():
        order = _rank_order(np.asarray(risk_arr, dtype=np.float64), keys)
        for rate in sorted_targets:
            k = int(math.floor(n * rate))
            sel_mask = np.zeros(n, dtype=bool)
            sel_mask[order[:k]] = True

            core_mask = sel_mask & anchor_mask
            tail_mask = sel_mask & (~anchor_mask)

            n_app = int(sel_mask.sum())
            n_core = int(core_mask.sum())
            n_tail = int(tail_mask.sum())

            bads_core = int(y[core_mask].sum()) if n_core > 0 else 0
            bads_tail = int(y[tail_mask].sum()) if n_tail > 0 else 0
            obs_br = float((bads_core + bads_tail) / n_app) if n_app > 0 else 0.0
            br_core = float(bads_core / n_core) if n_core > 0 else 0.0
            br_tail = float(bads_tail / n_tail) if n_tail > 0 else 0.0

            ead_core = float(ead[core_mask].sum()) if n_core > 0 else 0.0
            ead_tail = float(ead[tail_mask].sum()) if n_tail > 0 else 0.0
            ead_total = ead_core + ead_tail

            bad_ead_core = float((ead[core_mask] * y[core_mask]).sum()) if n_core > 0 else 0.0
            bad_ead_tail = float((ead[tail_mask] * y[tail_mask]).sum()) if n_tail > 0 else 0.0
            ead_br_core = (bad_ead_core / ead_core) if ead_core > 0.0 else 0.0
            ead_br_tail = (bad_ead_tail / ead_tail) if ead_tail > 0.0 else 0.0

            cutoff_pdo: int | None = None
            if strat_name == "scorecard_woe" and pts_arr is not None and n_app > 0:
                cutoff_pdo = int(pts_arr[sel_mask].min())

            slice_cache[(strat_name, rate)] = {
                "n_app": n_app,
                "actual_rate": float(n_app / n),
                "n_core": n_core,
                "n_tail": n_tail,
                "tail_share": float(n_tail / n_app) if n_app > 0 else 0.0,
                "obs_br": obs_br,
                "br_core": br_core,
                "br_tail": br_tail,
                "ead_core": ead_core,
                "ead_tail": ead_tail,
                "ead_total": ead_total,
                "ead_br_core": ead_br_core,
                "ead_br_tail": ead_br_tail,
                "cutoff_pdo": cutoff_pdo,
            }

    rows: list[dict[str, Any]] = []
    for strat_name in risk_by_strategy:
        strat_label = STRATEGY_LABELS.get(strat_name, strat_name)
        for lgd in lgd_grid:
            for nim in nim_grid:
                for mult in reject_mult_grid:
                    regime_rows: list[dict[str, Any]] = []
                    prev_ev: float | None = None
                    for rate in sorted_targets:
                        st = slice_cache[(strat_name, rate)]
                        n_app = st["n_app"]
                        br_tail_adj = min(1.0, st["br_tail"] * float(mult))
                        ead_br_tail_adj = min(1.0, st["ead_br_tail"] * float(mult))

                        adj_br = (
                            (st["n_core"] * st["br_core"] + st["n_tail"] * br_tail_adj) / n_app
                            if n_app > 0
                            else 0.0
                        )
                        adj_ead_br = (
                            (st["ead_core"] * st["ead_br_core"] + st["ead_tail"] * ead_br_tail_adj)
                            / st["ead_total"]
                            if st["ead_total"] > 0.0
                            else 0.0
                        )

                        ev_core = st["ead_core"] * (
                            (1.0 - st["ead_br_core"]) * float(nim) - st["ead_br_core"] * float(lgd)
                        )
                        ev_tail = st["ead_tail"] * (
                            (1.0 - ead_br_tail_adj) * float(nim) - ead_br_tail_adj * float(lgd)
                        )
                        ev_total = ev_core + ev_tail
                        ev_per_app = (ev_total / n_app) if n_app > 0 else 0.0
                        ev_yield = (ev_total / st["ead_total"]) if st["ead_total"] > 0.0 else 0.0
                        marg_ev = (ev_total - prev_ev) if prev_ev is not None else None
                        prev_ev = ev_total

                        regime_rows.append(
                            {
                                "strategy": strat_name,
                                "strategy_label": strat_label,
                                "target_approval_rate": round(rate, 2),
                                "approved_count": n_app,
                                "actual_approval_rate": round(st["actual_rate"], 6),
                                "score_cutoff_pdo": st["cutoff_pdo"],
                                "observed_approved_bad_rate": round(st["obs_br"], 6),
                                "rejected_tail_share_of_approved": round(st["tail_share"], 6),
                                "lgd": round(float(lgd), 2),
                                "net_interest_margin": round(float(nim), 2),
                                "reject_bad_rate_multiplier": round(float(mult), 2),
                                "stress_adjusted_bad_rate": round(adj_br, 6),
                                "stress_adjusted_ead_bad_rate": round(adj_ead_br, 6),
                                "total_approved_exposure": round(st["ead_total"], 2),
                                "static_ev_total": round(ev_total, 2),
                                "static_ev_per_approved": round(ev_per_app, 2),
                                "static_ev_yield_on_ead": round(ev_yield, 6),
                                "marginal_ev_vs_prev_tier": round(marg_ev, 2) if marg_ev is not None else None,
                                "is_negative_total_ev": bool(ev_total < 0.0),
                                "is_negative_marginal_ev": bool(marg_ev is not None and marg_ev < 0.0),
                                "is_optimal_approval_for_regime": False,
                                "assumption_scope": ASSUMPTION_SCOPE_TAG,
                            }
                        )

                    # Mark optimal approval target (max static_ev_total) for this (strategy, lgd, nim, mult)
                    best_idx = max(range(len(regime_rows)), key=lambda i: regime_rows[i]["static_ev_total"])
                    regime_rows[best_idx]["is_optimal_approval_for_regime"] = True
                    rows.extend(regime_rows)

    return pd.DataFrame(rows)


def summarize_frontier_regimes(frontier_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize negative-EV / over-approval failure regimes and reject-inference optimal cutoff shifts."""
    opt_df = frontier_df[frontier_df["is_optimal_approval_for_regime"]].copy()
    shift_rows: list[dict[str, Any]] = []
    for strat in frontier_df["strategy"].unique().tolist():
        sub = opt_df[opt_df["strategy"] == strat]
        for (lgd, nim), grp in sub.groupby(["lgd", "net_interest_margin"], sort=True):
            by_m = {
                float(r["reject_bad_rate_multiplier"]): {
                    "optimal_approval_rate": float(r["target_approval_rate"]),
                    "static_ev_total": float(r["static_ev_total"]),
                    "stress_adjusted_bad_rate": float(r["stress_adjusted_bad_rate"]),
                }
                for _, r in grp.iterrows()
            }
            m_vals = sorted(by_m.keys())
            lo_m, hi_m = m_vals[0], m_vals[-1]
            shift_rows.append(
                {
                    "strategy": strat,
                    "lgd": float(lgd),
                    "net_interest_margin": float(nim),
                    "opt_rate_by_mult": by_m,
                    "cutoff_shift_pp": round(
                        (by_m[hi_m]["optimal_approval_rate"] - by_m[lo_m]["optimal_approval_rate"]) * 100.0, 1
                    ),
                }
            )

    neg_total_rows = frontier_df[frontier_df["is_negative_total_ev"]]
    neg_marg_rows = frontier_df[frontier_df["is_negative_marginal_ev"]]
    return {
        "total_grid_rows": int(len(frontier_df)),
        "negative_total_ev_rows": int(len(neg_total_rows)),
        "negative_marginal_ev_rows": int(len(neg_marg_rows)),
        "worst_total_ev_row": (
            frontier_df.loc[frontier_df["static_ev_total"].idxmin()].to_dict()
            if len(frontier_df) > 0
            else None
        ),
        "optimal_cutoff_shifts": shift_rows,
    }


def _recommended_action_for_bucket(bucket: str, reject_cutoff_pdo: int | None) -> str:
    if bucket == "APPROVE":
        return "Auto-approve under grade pricing/limit multiplier; monitor 12m vintage roll-rate"
    if bucket == "MANUAL_REVIEW":
        return "Route to senior underwriter: verify income/debt ratios, bureau inquiries & thin-file coverage before quoting"
    cut_txt = f" (<= {reject_cutoff_pdo} PDO)" if reject_cutoff_pdo is not None else ""
    return f"Decline under policy PD >= 15%{cut_txt}; issue standardized reason-code notice & 30-day manual appeal channel"


def build_underwriting_review_queue_sample(
    scorecard: CreditScorecard,
    X_oot: pd.DataFrame,
    approved_reason_dict: dict[str, dict[str, str]],
    amt_credit: np.ndarray,
    sample_size: int = 75,
    reject_cutoff_pdo: int | None = 565,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Export an anonymized 60-80 row underwriting review queue with reason codes and blank feedback columns.

    Strictly NO PII or raw SK_ID_CURR: uses deterministic synthetic references `APP_OOT_0001`..`APP_OOT_NNNN`.
    """
    n = len(X_oot)
    if n == 0:
        raise ValueError("Cannot build underwriting queue from empty DataFrame")

    scored = scorecard.score_dataframe(X_oot)
    pds = scored["pd_scorecard"]
    pts = scored["scorecard_points"]
    amts = np.maximum(0.0, np.asarray(amt_credit, dtype=np.float64))

    pricing = evaluate_portfolio_decisions(pd_scorecard=pds, amounts=amts)
    buckets = np.asarray([DECISION_BUCKET_MAP[str(d)] for d in pricing["decision"]], dtype=object)

    rng = np.random.default_rng(seed)
    target_per_bucket = max(1, sample_size // 3)
    selected_indices: list[int] = []
    bucket_order = ("APPROVE", "MANUAL_REVIEW", "DECLINE")

    for bname in bucket_order:
        cand = np.flatnonzero(buckets == bname)
        if len(cand) == 0:
            continue
        take = min(len(cand), target_per_bucket)
        # Deterministic stratified-by-score sampling so queue covers full risk spectrum within each bucket
        cand_sorted = cand[np.argsort(pts[cand], kind="mergesort")]
        if take == len(cand_sorted):
            chosen = cand_sorted
        else:
            lin_idx = np.linspace(0, len(cand_sorted) - 1, num=take, dtype=int)
            chosen = cand_sorted[lin_idx]
        selected_indices.extend(chosen.tolist())

    # Top up deterministically if total < min(sample_size, n)
    target_total = min(sample_size, n)
    if len(selected_indices) < target_total:
        used = set(selected_indices)
        remaining = np.array([i for i in range(n) if i not in used], dtype=np.int64)
        extra_need = target_total - len(selected_indices)
        extra_pick = rng.choice(remaining, size=min(extra_need, len(remaining)), replace=False)
        selected_indices.extend(sorted(extra_pick.tolist()))

    # Sort selected applications by decision priority (MANUAL_REVIEW first, then DECLINE, then APPROVE) & score
    prio = {"MANUAL_REVIEW": 0, "DECLINE": 1, "APPROVE": 2}
    selected_indices.sort(key=lambda idx: (prio[str(buckets[idx])], int(pts[idx])))

    records: list[dict[str, Any]] = []
    reason_freq: dict[str, int] = {}
    bucket_counts: dict[str, int] = {"APPROVE": 0, "MANUAL_REVIEW": 0, "DECLINE": 0}

    for seq, idx in enumerate(selected_indices, start=1):
        row_dict = X_oot.iloc[idx].to_dict()
        single = scorecard.score_single(row_dict)
        dec = evaluate_applicant_pricing(
            pd_scorecard=single["pd_scorecard"],
            application_amount=float(amts[idx]),
        )
        bucket = DECISION_BUCKET_MAP[dec.decision]
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

        # Top 3 reason codes by points_lost descending (deterministic tie-break by code)
        lost_items = [r for r in single["reason_codes"] if int(r["points_lost"]) > 0]
        lost_items.sort(key=lambda r: (-int(r["points_lost"]), str(r["code"])))
        top3 = lost_items[:3]

        code_parts: list[str] = []
        zh_parts: list[str] = []
        for item in top3:
            c = str(item["code"])
            pl = int(item["points_lost"])
            reason_freq[c] = reason_freq.get(c, 0) + 1
            code_parts.append(f"{c} (-{pl} pts)")
            lbl = approved_reason_dict.get(c, {}).get("label_zh", item["feature"])
            zh_parts.append(f"{c}: {lbl}")

        records.append(
            {
                "application_ref": f"APP_OOT_{seq:04d}",
                "score_pdo": int(single["scorecard_points"]),
                "calibrated_pd": round(float(single["pd_scorecard"]), 6),
                "risk_band": f"Grade_{dec.risk_grade}",
                "decision_bucket": bucket,
                "credit_limit_multiplier": round(float(dec.credit_limit_multiplier), 2),
                "requested_credit_amt": int(round(float(amts[idx]))),
                "top_reason_codes": " | ".join(code_parts) if code_parts else "NONE_TOP_BIN",
                "top_reason_summary_zh": " ; ".join(zh_parts) if zh_parts else "全部入模因子均位于最优分箱",
                "recommended_action": _recommended_action_for_bucket(bucket, reject_cutoff_pdo),
                "underwriter_verdict": "",
                "override_flag": "",
                "observed_12m_default_flag": "",
                "appeal_notes": "",
            }
        )

    queue_df = pd.DataFrame(records)
    top_reasons_sorted = sorted(reason_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    audit_stats = {
        "sample_size": len(queue_df),
        "bucket_counts": bucket_counts,
        "score_min": int(queue_df["score_pdo"].min()),
        "score_median": int(queue_df["score_pdo"].median()),
        "score_max": int(queue_df["score_pdo"].max()),
        "top_reason_code_frequencies": [
            {
                "code": code,
                "count": cnt,
                "label_zh": approved_reason_dict.get(code, {}).get("label_zh", code),
            }
            for code, cnt in top_reasons_sorted
        ],
    }
    return queue_df, audit_stats


def render_credit_strategy_tradeoff_report(
    run_id: str,
    mode: str,
    psi_audit: dict[str, Any],
    frontier_df: pd.DataFrame,
    regime_summary: dict[str, Any],
    queue_stats: dict[str, Any],
    reject_cutoff_pdo: int | None = 565,
) -> str:
    """Render clean Markdown business trade-off report with tables and explicit scope boundaries."""
    ss = psi_audit["split_summary"]
    sc_psi = psi_audit["score_psi"]["scorecard_pdo"]
    lgb_psi = psi_audit["score_psi"].get("lightgbm_pd")
    fpsi = psi_audit["feature_psi_summary"]
    mono = psi_audit["monotonicity_oot_summary"]

    lines: list[str] = [
        "# Credit Strategy Trade-Off, Proxy-OOT Audit & Reject-Inference Sensitivity Report",
        "",
        f"> **Artifact Run**: `{mode}/{run_id}` | **Policy Anchor**: Scorecard PDO 600/20 (cutoff `{reject_cutoff_pdo}` at PD >= 15%) | **Scope**: Offline sensitivity & underwriting decision-support analysis (NOT realized profit, NOT regulatory/fairness certification, NOT true calendar OOT).",
        "",
        "## 1. Proxy-OOT Split Suitability & Binning / Score PSI Audit",
        "",
        "| Dimension | Metric / Finding | Status / Interpretation |",
        "| --- | ---: | --- |",
        f"| Total Universe / Train / Proxy-OOT | `{ss['total_rows']:,}` / `{ss['train_count']:,}` / `{ss['oot_proxy_count']:,}` | Tail 15% `SK_ID_CURR >= {ss['oot_boundary_sk_id_curr']}` |",
        f"| Observed Bad Rate (Train vs Proxy-OOT) | `{ss['train_bad_rate']:.4%}` vs `{ss['oot_proxy_bad_rate']:.4%}` | Delta `{(ss['oot_proxy_bad_rate'] - ss['train_bad_rate']) * 100:+.2f} pp` |",
        f"| Scorecard PDO Score PSI (Train vs Proxy-OOT) | `{sc_psi['psi']:.6f}` | `{sc_psi['status']}` (`< 0.10` threshold) |",
    ]
    if lgb_psi is not None:
        lines.append(
            f"| LightGBM Calibrated PD PSI (Train vs Proxy-OOT) | `{lgb_psi['psi']:.6f}` | `{lgb_psi['status']}` (`< 0.10` threshold) |"
        )
    lines.extend(
        [
            f"| Frozen-Bin Feature PSI ({fpsi['n_features']} features) | Median `{fpsi['median_psi']:.6f}` / Max `{fpsi['max_psi']:.6f}` (`{fpsi['max_psi_feature']}`) | `{fpsi['n_warning_ge_0_10']}` warning (`>=0.10`), `{fpsi['n_review_ge_0_25']}` review (`>=0.25`) |",
            f"| Proxy-OOT Bin Monotonicity | `{mono['strictly_monotonic_oot']}/{mono['total_features']}` strictly monotonic | `{mono['features_with_reversals']}` features with minor tail reversals |",
            "",
            "### Top Feature PSI on Frozen Scorecard Bins (Train vs `oot_proxy_test`)",
            "",
            "| Rank | Feature | Feature PSI | Status |",
            "| ---: | --- | ---: | --- |",
        ]
    )
    for idx, item in enumerate(fpsi["top_features"][:8], start=1):
        lines.append(f"| {idx} | `{item['feature']}` | `{item['psi']:.6f}` | `{item['status']}` |")

    lines.extend(
        [
            "",
            "**Proxy-OOT Suitability Caveat**:",
        ]
    )
    for lim in psi_audit["limitations"]:
        lines.append(f"- {lim}")

    if mono["reversals"]:
        lines.extend(
            [
                "",
                "**Minor Proxy-OOT Monotonicity Reversals Observed**:",
                "",
                "| Feature | Direction | Reversal Count | Max Magnitude (pp) |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for rev in mono["reversals"]:
            lines.append(
                f"| `{rev['feature']}` | `{rev['direction']}` | {rev['reversal_count']} | {rev['max_reversal_magnitude'] * 100:.3f} pp |"
            )

    # Section 2: Multi-Objective Frontier at Base Offline Assumption (LGD=0.65, NIM=0.10, Mult=1.0x)
    lines.extend(
        [
            "",
            "## 2. Multi-Objective Approval x Bad Rate x Static EV Frontier",
            "",
            "Base offline sensitivity slice: **`LGD = 0.65`**, **`Net Interest Margin = 0.10`**, **`Reject-Inference Multiplier = 1.0x`** (unadjusted proxy-OOT labels; **offline sensitivity assumption, not observed accounting profit**).",
            "",
            "| Strategy | Approval Target | Approved N | Score Cutoff (PDO) | Observed Bad Rate | Rejected-Tail Share | Static EV Total | Static EV / Approved | EV Yield on EAD | Marginal EV vs Prev Tier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    base_slice = frontier_df[
        (frontier_df["lgd"] == 0.65)
        & (frontier_df["net_interest_margin"] == 0.10)
        & (frontier_df["reject_bad_rate_multiplier"] == 1.0)
    ]
    for _, r in base_slice.iterrows():
        cut_str = str(int(r["score_cutoff_pdo"])) if pd.notna(r["score_cutoff_pdo"]) else "—"
        marg_str = (
            f"{r['marginal_ev_vs_prev_tier']:+,.0f}"
            if pd.notna(r["marginal_ev_vs_prev_tier"])
            else "—"
        )
        opt_flag = " *(opt)*" if bool(r["is_optimal_approval_for_regime"]) else ""
        lines.append(
            f"| {r['strategy_label']} | {r['target_approval_rate']:.0%}{opt_flag} | {int(r['approved_count']):,} | {cut_str} "
            f"| {r['observed_approved_bad_rate']:.2%} | {r['rejected_tail_share_of_approved']:.2%} "
            f"| {r['static_ev_total']:,.0f} | {r['static_ev_per_approved']:,.0f} | {r['static_ev_yield_on_ead']:.2%} | {marg_str} |"
        )

    # Section 3: Reject-Inference Sensitivity & Negative-EV / Over-Approval Failure Regimes
    lines.extend(
        [
            "",
            "## 3. Reject-Inference Sensitivity & Negative-EV / Over-Approval Failure Regimes",
            "",
            "In production lending, outcomes below the historical approval cutoff (here anchored at **Scorecard 70% approval**) are unobserved. "
            "Applying offline reject-inference stress multipliers (**`1.0x` / `1.5x` / `2.5x`**) strictly to the rejected-tail slice (`A_tail`) reveals how sensitive optimal cutoffs and marginal economics are to adverse selection:",
            "",
            f"- **Grid Size**: `{regime_summary['total_grid_rows']}` evaluated strategy-regime cells (`3 strategies x 5 approval targets x 3 LGD x 3 NIM x 3 reject multipliers`).",
            f"- **Negative Total-EV Regimes**: `{regime_summary['negative_total_ev_rows']}` cells (`{regime_summary['negative_total_ev_rows'] / max(1, regime_summary['total_grid_rows']):.1%}`) turn net value-destroying (`Static EV < 0`).",
            f"- **Negative Marginal-EV (Over-Approval) Regimes**: `{regime_summary['negative_marginal_ev_rows']}` expansion steps (`60% -> 90%`) destroy incremental value (`Marginal EV < 0`).",
            "",
            "### Optimal Approval Target Shift Under Reject-Inference Stress (`1.0x -> 1.5x -> 2.5x`)",
            "",
            "| Strategy | LGD | NIM | Opt Approval (`1.0x`) | Opt Approval (`1.5x`) | Opt Approval (`2.5x`) | Cutoff Shift (`1.0x -> 2.5x`) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for sh in regime_summary["optimal_cutoff_shifts"]:
        by_m = sh["opt_rate_by_mult"]
        r1 = by_m.get(1.0, {}).get("optimal_approval_rate", float("nan"))
        r15 = by_m.get(1.5, {}).get("optimal_approval_rate", float("nan"))
        r25 = by_m.get(2.5, {}).get("optimal_approval_rate", float("nan"))
        lines.append(
            f"| `{sh['strategy']}` | {sh['lgd']:.2f} | {sh['net_interest_margin']:.2f} | {r1:.0%} | {r15:.0%} | {r25:.0%} | {sh['cutoff_shift_pp']:+.1f} pp |"
        )

    # Harsh stress slice table (LGD=0.85, NIM=0.06, Mult=2.5x)
    lines.extend(
        [
            "",
            "### Harsh Failure-Regime Spotlight (`LGD = 0.85`, `NIM = 0.06`, `Reject Multiplier = 2.5x`)",
            "",
            "| Strategy | Approval Target | Stress-Adj Bad Rate | Rejected-Tail Share | Static EV Total | Marginal EV vs Prev Tier | Failure Flag |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    harsh_slice = frontier_df[
        (frontier_df["lgd"] == 0.85)
        & (frontier_df["net_interest_margin"] == 0.06)
        & (frontier_df["reject_bad_rate_multiplier"] == 2.5)
    ]
    for _, r in harsh_slice.iterrows():
        marg_str = (
            f"{r['marginal_ev_vs_prev_tier']:+,.0f}"
            if pd.notna(r["marginal_ev_vs_prev_tier"])
            else "—"
        )
        flags: list[str] = []
        if bool(r["is_negative_total_ev"]):
            flags.append("NEG_TOTAL_EV")
        if bool(r["is_negative_marginal_ev"]):
            flags.append("OVER_APPROVAL")
        flag_str = ", ".join(flags) if flags else "OK"
        lines.append(
            f"| `{r['strategy']}` | {r['target_approval_rate']:.0%} | {r['stress_adjusted_bad_rate']:.2%} "
            f"| {r['rejected_tail_share_of_approved']:.2%} | {r['static_ev_total']:,.0f} | {marg_str} | `{flag_str}` |"
        )

    # Section 4: Underwriting Review Queue & Reason-Code Audit
    lines.extend(
        [
            "",
            "## 4. Underwriting Review Queue & Reason-Code Sample Audit",
            "",
            f"- **Deliverable**: `artifacts/underwriting_review_queue_sample.csv` (`{queue_stats['sample_size']}` anonymized proxy-OOT applications, zero PII / zero protected attributes).",
            f"- **Decision Bucket Mix**: `APPROVE = {queue_stats['bucket_counts'].get('APPROVE', 0)}`, `MANUAL_REVIEW = {queue_stats['bucket_counts'].get('MANUAL_REVIEW', 0)}`, `DECLINE = {queue_stats['bucket_counts'].get('DECLINE', 0)}`.",
            f"- **PDO Score Range in Sample**: min `{queue_stats['score_min']}`, median `{queue_stats['score_median']}`, max `{queue_stats['score_max']}`.",
            "- **Human-in-the-Loop Feedback Columns (Blank for Underwriter Closure)**: `underwriter_verdict`, `override_flag`, `observed_12m_default_flag`, `appeal_notes`.",
            "",
            "### Top Reason Codes Triggered in Underwriting Sample",
            "",
            "| Rank | Reason Code | Trigger Count | Approved Chinese Reason Label (Demo Template) |",
            "| ---: | --- | ---: | --- |",
        ]
    )
    for idx, item in enumerate(queue_stats["top_reason_code_frequencies"], start=1):
        lines.append(f"| {idx} | `{item['code']}` | {item['count']} | {item['label_zh']} |")

    lines.extend(
        [
            "",
            "---",
            "*Methodological Note: All EV figures, LGD/NIM grids, and reject-inference multipliers (`1.0x / 1.5x / 2.5x`) are offline sensitivity assumptions computed on `oot_proxy_test`, not realized accounting profit or observed reject repayment. Reason codes are engineering demonstration templates and do not constitute regulatory or fairness certification.*",
            "",
        ]
    )
    return "\n".join(lines)


def write_business_deliverables(
    frontier_df: pd.DataFrame,
    queue_df: pd.DataFrame,
    report_md: str,
    frontier_csv_path: str | Path = Path("artifacts/scorecard_frontier_sensitivity.csv"),
    queue_csv_path: str | Path = Path("artifacts/underwriting_review_queue_sample.csv"),
    report_md_path: str | Path = Path("reports/credit_strategy_tradeoff_report.md"),
) -> dict[str, str]:
    """Write all three non-JSON business deliverables atomically/cleanly to disk."""
    f_path = Path(frontier_csv_path)
    q_path = Path(queue_csv_path)
    r_path = Path(report_md_path)

    f_path.parent.mkdir(parents=True, exist_ok=True)
    q_path.parent.mkdir(parents=True, exist_ok=True)
    r_path.parent.mkdir(parents=True, exist_ok=True)

    frontier_df.to_csv(f_path, index=False, encoding="utf-8")
    queue_df.to_csv(q_path, index=False, encoding="utf-8")
    r_path.write_text(report_md, encoding="utf-8")

    return {
        "frontier_csv": f_path.as_posix(),
        "queue_csv": q_path.as_posix(),
        "report_md": r_path.as_posix(),
    }
