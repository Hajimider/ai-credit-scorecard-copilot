"""End-to-end Credit Scorecard model: nested 5-fold CV, L2 Logistic Regression, PDO integer scaling, and Platt calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from credit.config import (
    BINNING_VERSION,
    CALIBRATOR_VERSION,
    CANDIDATE_CATEGORICAL_FEATURES,
    CANDIDATE_NUMERIC_FEATURES,
    DEFAULT_SEED,
    MODEL_VERSION,
    assert_no_protected_columns,
)
from credit.scorecard.binning import UNKNOWN_BIN_ID, FeatureBinning, MonotonicBinner, round_half_up
from credit.scorecard.calibration import PlattCalibrator
from credit.scorecard.vif import VifResult, screen_vif

BASE_SCORE = 600.0
PDO = 20.0
BASE_ODDS = 1.0 / 19.0
FACTOR = PDO / math.log(2.0)
C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)


def continuous_score_from_eta(eta: np.ndarray | float) -> np.ndarray | float:
    """Exact PDO continuous score S = 600 + F * ln(1/19) - F * eta (odds = exp(eta))."""
    return BASE_SCORE + FACTOR * math.log(BASE_ODDS) - FACTOR * eta


@dataclass
class CreditScorecard:
    features: list[str]
    binner: MonotonicBinner
    intercept: float
    coefficients: dict[str, float]
    base_points: int
    reference_points: dict[str, int]
    reason_code_map: dict[str, str]
    calibrator: PlattCalibrator
    chosen_c: float
    cv_log_losses: dict[str, float]
    vif_result: VifResult
    base_score: float = BASE_SCORE
    pdo: float = PDO
    base_odds: float = BASE_ODDS
    factor: float = FACTOR

    def reachable_integer_scores(self) -> set[int]:
        """Compute exact set of reachable integer scorecard totals via subset-sum DP."""
        reachable: set[int] = {self.base_points}
        for feat in self.features:
            fb = self.binner.feature_binnings[feat]
            pts_options = {b.points for b in fb.bins}
            if not any(b.bin_id == UNKNOWN_BIN_ID for b in fb.bins):
                # Include 0 only if unseen fallback is possible? Reachable training-supported scores
                # come from supported bins.
                pass
            next_reach: set[int] = set()
            for s in reachable:
                for p in pts_options:
                    next_reach.add(s + p)
            reachable = next_reach
        return reachable

    def compute_reject_score_cutoff(self, reject_pd_threshold: float = 0.15) -> int | None:
        """Highest reachable integer score whose calibrated PD >= reject_pd_threshold, or None."""
        reachable = sorted(self.reachable_integer_scores(), reverse=True)
        for score in reachable:
            if self.calibrator.predict_single(-float(score)) >= reject_pd_threshold:
                return int(score)
        return None

    def score_dataframe(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Vectorized scoring returning integer scorecard_points, continuous_score, raw_pd, and calibrated pd_scorecard."""
        n = len(X)
        int_total = np.full(n, self.base_points, dtype=np.int64)
        eta = np.full(n, self.intercept, dtype=np.float64)

        for feat in self.features:
            fb = self.binner.feature_binnings[feat]
            coef = self.coefficients[feat]
            bin_ids = self.binner.assign_bin_ids(fb, X[feat])
            pts_lookup = {b.bin_id: b.points for b in fb.bins}
            pts_lookup[UNKNOWN_BIN_ID] = 0
            woe_lookup = {b.bin_id: b.woe for b in fb.bins}
            woe_lookup[UNKNOWN_BIN_ID] = 0.0

            pts_arr = np.fromiter((pts_lookup.get(bid, 0) for bid in bin_ids), dtype=np.int64, count=n)
            woe_arr = np.fromiter((woe_lookup.get(bid, 0.0) for bid in bin_ids), dtype=np.float64, count=n)
            int_total += pts_arr
            eta += coef * woe_arr

        cont_score = BASE_SCORE + FACTOR * math.log(BASE_ODDS) - FACTOR * eta
        raw_pd = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        cal_pd = self.calibrator.predict_proba(-int_total.astype(np.float64))
        return {
            "scorecard_points": int_total,
            "continuous_score": cont_score,
            "eta": eta,
            "pd_raw": raw_pd,
            "pd_scorecard": cal_pd,
        }

    def score_single(self, row: dict[str, Any]) -> dict[str, Any]:
        """Fast single-applicant lookup returning full integer breakdown and reason_codes."""
        total_points = int(self.base_points)
        eta = float(self.intercept)
        breakdown: list[dict[str, Any]] = []

        for feat in self.features:
            fb = self.binner.feature_binnings[feat]
            bid = self.binner.assign_single_bin_id(fb, row.get(feat))
            bmap = fb.bin_map()
            if bid in bmap:
                bspec = bmap[bid]
                pts = int(bspec.points)
                woe = float(bspec.woe)
                is_unknown = False
                bin_label = bspec.label
            else:
                pts = 0
                woe = 0.0
                is_unknown = True
                bin_label = "UNKNOWN_NEUTRAL_FALLBACK"

            total_points += pts
            eta += self.coefficients[feat] * woe
            ref_pts = int(self.reference_points[feat])
            pts_lost = max(0, ref_pts - pts)
            breakdown.append(
                {
                    "code": self.reason_code_map[feat],
                    "feature": feat,
                    "bin_id": bid,
                    "bin_label": bin_label,
                    "points": pts,
                    "reference_points": ref_pts,
                    "points_lost": pts_lost,
                    "is_unknown_fallback": is_unknown,
                }
            )

        pd_cal = float(self.calibrator.predict_single(-float(total_points)))
        cont_score = float(continuous_score_from_eta(eta))
        return {
            "base_points": int(self.base_points),
            "scorecard_points": int(total_points),
            "continuous_score": cont_score,
            "pd_scorecard": pd_cal,
            "reason_codes": breakdown,
        }

    def export_scorecard_table(self) -> list[dict[str, Any]]:
        """Export full versioned per-feature, per-bin scorecard table for audit & online lookup."""
        rows: list[dict[str, Any]] = []
        for feat in self.features:
            fb = self.binner.feature_binnings[feat]
            coef = self.coefficients[feat]
            ref_pts = self.reference_points[feat]
            code = self.reason_code_map[feat]
            for b in fb.bins:
                rows.append(
                    {
                        "feature": feat,
                        "reason_code": code,
                        "dtype": fb.dtype,
                        "direction": fb.direction,
                        "iv": round(fb.iv, 6),
                        "vif": self.vif_result.final_vifs.get(feat),
                        "coefficient": round(coef, 6),
                        "bin_id": b.bin_id,
                        "bin_type": b.bin_type,
                        "boundary": b.label,
                        "count": b.count,
                        "goods": b.goods,
                        "bads": b.bads,
                        "bad_rate": round(b.bad_rate, 6),
                        "woe": round(b.woe, 6),
                        "points": int(b.points),
                        "reference_points": int(ref_pts),
                    }
                )
        return rows

    def metadata_summary(self) -> dict[str, Any]:
        return {
            "binning_version": BINNING_VERSION,
            "model_version": MODEL_VERSION,
            "calibrator_version": CALIBRATOR_VERSION,
            "base_score": self.base_score,
            "pdo": self.pdo,
            "base_odds": self.base_odds,
            "factor": round(self.factor, 6),
            "base_points": int(self.base_points),
            "intercept": round(self.intercept, 6),
            "chosen_c": self.chosen_c,
            "cv_log_losses": self.cv_log_losses,
            "n_selected_features": len(self.features),
            "selected_features": list(self.features),
            "calibrator": self.calibrator.to_dict(),
            "vif_dropped": self.vif_result.dropped_log,
            "binning_audit": self.binner.binning_summary(),
        }


def _make_reason_code(feature: str, idx: int) -> str:
    slug = feature.upper().replace("_RATIO", "").replace("_", "")[:12]
    return f"RC{idx + 1:02d}_{slug}"


def fit_scorecard_pipeline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val_cal: pd.DataFrame,
    y_val_cal: np.ndarray,
    numeric_features: tuple[str, ...] = CANDIDATE_NUMERIC_FEATURES,
    categorical_features: tuple[str, ...] = CANDIDATE_CATEGORICAL_FEATURES,
    seed: int = DEFAULT_SEED,
    n_splits: int = 5,
    max_vif: float = 5.0,
    min_iv: float = 0.02,
) -> CreditScorecard:
    """Fit full leakage-free credit scorecard with nested 5-fold CV and val_cal Platt calibration."""
    assert_no_protected_columns(X_train.columns, allow_key=False)
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_cal = np.asarray(y_val_cal, dtype=np.int64)

    # 1. Nested 5-fold stratified CV on train: fit binning + IV + VIF strictly inside each fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_losses: dict[float, list[float]] = {c: [] for c in C_GRID}

    for tr_i, va_i in skf.split(X_train, y_tr):
        X_f_tr = X_train.iloc[tr_i]
        y_f_tr = y_tr[tr_i]
        X_f_va = X_train.iloc[va_i]
        y_f_va = y_tr[va_i]

        fold_binner = MonotonicBinner(numeric_features, categorical_features, min_iv=min_iv).fit(X_f_tr, y_f_tr)
        if not fold_binner.selected_features:
            continue
        X_f_tr_woe = fold_binner.transform_woe(X_f_tr)
        iv_map_fold = {f: fold_binner.feature_binnings[f].iv for f in fold_binner.selected_features}
        vif_fold = screen_vif(X_f_tr_woe, iv_map_fold, max_vif=max_vif)
        kept = vif_fold.kept_features
        if not kept:
            continue
        X_f_tr_m = X_f_tr_woe[kept].to_numpy(dtype=np.float64)
        X_f_va_m = fold_binner.transform_woe(X_f_va, kept).to_numpy(dtype=np.float64)

        for c in C_GRID:
            lr = LogisticRegression(
                penalty="l2",
                C=c,
                fit_intercept=True,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )
            lr.fit(X_f_tr_m, y_f_tr)
            probs = lr.predict_proba(X_f_va_m)[:, 1]
            fold_losses[c].append(float(log_loss(y_f_va, probs, labels=[0, 1])))

    mean_losses: dict[float, float] = {
        c: (float(np.mean(losses)) if losses else float("inf")) for c, losses in fold_losses.items()
    }
    # Select C minimizing log-loss; tie within 1e-12 chooses smaller C
    best_c = C_GRID[0]
    best_loss = mean_losses[best_c]
    for c in C_GRID[1:]:
        if mean_losses[c] < best_loss - 1e-12:
            best_loss = mean_losses[c]
            best_c = c

    # 2. Refit full binning -> IV -> VIF -> L2 Logistic Regression on ALL of X_train
    binner = MonotonicBinner(numeric_features, categorical_features, min_iv=min_iv).fit(X_train, y_tr)
    if not binner.selected_features:
        raise RuntimeError("No features passed monotonic binning and IV >= 0.02 screening")

    X_tr_woe = binner.transform_woe(X_train)
    iv_map = {f: binner.feature_binnings[f].iv for f in binner.selected_features}
    vif_res = screen_vif(X_tr_woe, iv_map, max_vif=max_vif)
    kept_features = list(vif_res.kept_features)
    if not kept_features:
        raise RuntimeError("No features survived VIF <= 5 screening")

    # Mark VIF-dropped features in binning audit for full traceability
    dropped_set = {d["feature"]: d["reason"] for d in vif_res.dropped_log}
    for feat, reason in dropped_set.items():
        if feat in binner.feature_binnings:
            binner.feature_binnings[feat].status = "rejected"
            binner.feature_binnings[feat].rejection_reason = reason

    lr_full = LogisticRegression(
        penalty="l2",
        C=best_c,
        fit_intercept=True,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    lr_full.fit(X_tr_woe[kept_features].to_numpy(dtype=np.float64), y_tr)

    intercept = float(lr_full.intercept_[0])
    coefficients = {feat: float(lr_full.coef_[0][i]) for i, feat in enumerate(kept_features)}

    # 3. Compute exact PDO integer scorecard scale
    base_points = round_half_up(BASE_SCORE + FACTOR * math.log(BASE_ODDS) - FACTOR * intercept)
    reference_points: dict[str, int] = {}
    reason_code_map: dict[str, str] = {}

    for idx, feat in enumerate(kept_features):
        fb: FeatureBinning = binner.feature_binnings[feat]
        coef = coefficients[feat]
        for b in fb.bins:
            b.points = round_half_up(-FACTOR * coef * b.woe)
        # Reference points = max points among training-supported compliant bins
        supported = [b.points for b in fb.bins if b.count > 0 and b.bin_type != "unknown"]
        reference_points[feat] = int(max(supported)) if supported else 0
        reason_code_map[feat] = _make_reason_code(feat, idx)

    # 4. Fit positive-slope Platt calibrator on val_cal ONLY using -scorecard_points
    # Temporarily construct scorecard with dummy calibrator to compute integer points on val_cal
    dummy_cal = PlattCalibrator(slope=1.0, intercept=0.0)
    sc = CreditScorecard(
        features=kept_features,
        binner=binner,
        intercept=intercept,
        coefficients=coefficients,
        base_points=base_points,
        reference_points=reference_points,
        reason_code_map=reason_code_map,
        calibrator=dummy_cal,
        chosen_c=best_c,
        cv_log_losses={str(k): round(v, 6) for k, v in mean_losses.items()},
        vif_result=vif_res,
    )

    val_cal_scored = sc.score_dataframe(X_val_cal)
    # Verify integer rounding error bound: |scorecard_points - S| <= (n_features + 1) / 2
    max_err = float(np.max(np.abs(val_cal_scored["scorecard_points"] - val_cal_scored["continuous_score"])))
    bound = (len(kept_features) + 1) / 2.0 + 1e-9
    if max_err > bound:
        raise AssertionError(f"Integer scorecard rounding bound violated: {max_err} > {bound}")

    calibrator = PlattCalibrator.fit(
        x=-val_cal_scored["scorecard_points"].astype(np.float64),
        y=y_cal,
        input_name="neg_scorecard_points",
    )
    sc.calibrator = calibrator
    return sc
