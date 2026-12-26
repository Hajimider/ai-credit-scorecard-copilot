"""LightGBM and XGBoost challenger models trained on identical splits & non-protected feature whitelist."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from credit.config import (
    CANDIDATE_CATEGORICAL_FEATURES,
    CANDIDATE_NUMERIC_FEATURES,
    DEFAULT_SEED,
    assert_no_protected_columns,
)
from credit.scorecard.calibration import PlattCalibrator


class FoldSafePreprocessor:
    """Fold-safe encoder mapping categorical values seen in training fold to integer codes (-1 for unseen/missing)."""

    def __init__(
        self,
        numeric_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
    ) -> None:
        self.numeric_features = tuple(numeric_features)
        self.categorical_features = tuple(categorical_features)
        self.feature_names: list[str] = []
        self.cat_maps: dict[str, dict[str, int]] = {}

    def fit(self, X: pd.DataFrame) -> FoldSafePreprocessor:
        assert_no_protected_columns(X.columns, allow_key=False)
        num_cols = [c for c in self.numeric_features if c in X.columns]
        cat_cols = [c for c in self.categorical_features if c in X.columns]
        self.feature_names = num_cols + cat_cols
        self.cat_maps = {}
        for c in cat_cols:
            uniq = sorted(X[c].dropna().astype(str).unique().tolist())
            self.cat_maps[c] = {val: i for i, val in enumerate(uniq)}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols_out: list[np.ndarray] = []
        for c in self.feature_names:
            if c in self.cat_maps:
                cmap = self.cat_maps[c]
                s = X[c]
                arr = np.full(len(X), -1.0, dtype=np.float32)
                not_na = s.notna().to_numpy()
                if not_na.any():
                    vals = s.loc[not_na].astype(str).to_numpy()
                    arr[not_na] = np.fromiter((cmap.get(v, -1) for v in vals), dtype=np.float32, count=len(vals))
                cols_out.append(arr)
            else:
                cols_out.append(X[c].to_numpy(dtype=np.float32))
        return np.column_stack(cols_out)

    def transform_single(self, row: dict[str, Any]) -> np.ndarray:
        vals = np.empty((1, len(self.feature_names)), dtype=np.float32)
        for j, c in enumerate(self.feature_names):
            raw = row.get(c)
            if c in self.cat_maps:
                if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                    vals[0, j] = -1.0
                else:
                    vals[0, j] = float(self.cat_maps[c].get(str(raw), -1))
            else:
                if raw is None:
                    vals[0, j] = np.nan
                else:
                    try:
                        vals[0, j] = float(raw)
                    except (TypeError, ValueError):
                        vals[0, j] = np.nan
        return vals


@dataclass
class ChallengerModel:
    name: str
    estimator: Any
    preprocessor: FoldSafePreprocessor
    calibrator: PlattCalibrator
    best_params: dict[str, Any]
    cv_log_losses: list[dict[str, Any]]

    def predict_raw_margin(self, X: pd.DataFrame) -> np.ndarray:
        mat = self.preprocessor.transform(X)
        if self.name == "lightgbm":
            return np.asarray(self.estimator.predict(mat, raw_score=True), dtype=np.float64)
        # xgboost
        booster = self.estimator.get_booster()
        dmat = xgb.DMatrix(mat)
        return np.asarray(booster.predict(dmat, output_margin=True), dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        margin = self.predict_raw_margin(X)
        return self.calibrator.predict_proba(margin)

    def predict_single(self, row: dict[str, Any]) -> float:
        mat = self.preprocessor.transform_single(row)
        if self.name == "lightgbm":
            margin = float(self.estimator.booster_.predict(mat, raw_score=True, num_threads=1)[0])
        else:
            booster = self.estimator.get_booster()
            margin = float(booster.predict(xgb.DMatrix(mat), output_margin=True)[0])
        return float(self.calibrator.predict_single(margin))


def fit_lgbm_challenger(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val_cal: pd.DataFrame,
    y_val_cal: np.ndarray,
    numeric_features: tuple[str, ...] = CANDIDATE_NUMERIC_FEATURES,
    categorical_features: tuple[str, ...] = CANDIDATE_CATEGORICAL_FEATURES,
    seed: int = DEFAULT_SEED,
    n_splits: int = 5,
) -> ChallengerModel:
    """Train LightGBM challenger with 5-fold log-loss selection and val_cal Platt calibration."""
    assert_no_protected_columns(X_train.columns, allow_key=False)
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_cal = np.asarray(y_val_cal, dtype=np.int64)

    n_est = 160 if len(X_train) >= 50_000 else 100
    n_threads = -1 if len(X_train) >= 50_000 else 4
    param_grid = [
        {"num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 60, "n_estimators": n_est, "subsample": 0.8, "colsample_bytree": 0.8},
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100, "n_estimators": n_est, "subsample": 0.8, "colsample_bytree": 0.8},
        {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "n_estimators": int(n_est * 1.25), "subsample": 0.8, "colsample_bytree": 0.7},
    ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_train, y_tr))
    # Pre-encode per fold strictly inside each training fold
    fold_mats = []
    for tr_i, va_i in folds:
        prep = FoldSafePreprocessor(numeric_features, categorical_features).fit(X_train.iloc[tr_i])
        fold_mats.append((prep.transform(X_train.iloc[tr_i]), y_tr[tr_i], prep.transform(X_train.iloc[va_i]), y_tr[va_i]))

    cv_records: list[dict[str, Any]] = []
    best_params = param_grid[0]
    best_loss = float("inf")

    for params in param_grid:
        losses: list[float] = []
        for Xf_tr, yf_tr, Xf_va, yf_va in fold_mats:
            clf = lgb.LGBMClassifier(
                objective="binary",
                random_state=seed,
                n_jobs=n_threads,
                verbose=-1,
                **params,
            )
            clf.fit(Xf_tr, yf_tr)
            p = clf.predict_proba(Xf_va)[:, 1]
            losses.append(float(log_loss(yf_va, p, labels=[0, 1])))
        mean_l = float(np.mean(losses))
        cv_records.append({"params": params, "mean_log_loss": round(mean_l, 6)})
        if mean_l < best_loss - 1e-12:
            best_loss = mean_l
            best_params = params

    # Refit on full train
    full_prep = FoldSafePreprocessor(numeric_features, categorical_features).fit(X_train)
    X_tr_mat = full_prep.transform(X_train)
    final_clf = lgb.LGBMClassifier(
        objective="binary",
        random_state=seed,
        n_jobs=n_threads,
        verbose=-1,
        **best_params,
    )
    final_clf.fit(X_tr_mat, y_tr)

    # Calibrate raw margin strictly on val_cal
    X_cal_mat = full_prep.transform(X_val_cal)
    cal_margin = np.asarray(final_clf.predict(X_cal_mat, raw_score=True), dtype=np.float64)
    calibrator = PlattCalibrator.fit(cal_margin, y_cal, input_name="lgbm_raw_margin")

    return ChallengerModel(
        name="lightgbm",
        estimator=final_clf,
        preprocessor=full_prep,
        calibrator=calibrator,
        best_params=best_params,
        cv_log_losses=cv_records,
    )


def fit_xgb_challenger(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val_cal: pd.DataFrame,
    y_val_cal: np.ndarray,
    numeric_features: tuple[str, ...] = CANDIDATE_NUMERIC_FEATURES,
    categorical_features: tuple[str, ...] = CANDIDATE_CATEGORICAL_FEATURES,
    seed: int = DEFAULT_SEED,
    n_splits: int = 5,
) -> ChallengerModel:
    """Train XGBoost challenger with 5-fold log-loss selection and val_cal Platt calibration."""
    assert_no_protected_columns(X_train.columns, allow_key=False)
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_cal = np.asarray(y_val_cal, dtype=np.int64)

    n_est = 160 if len(X_train) >= 50_000 else 100
    n_threads = -1 if len(X_train) >= 50_000 else 4
    param_grid = [
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 20, "reg_lambda": 5.0, "n_estimators": n_est, "subsample": 0.8, "colsample_bytree": 0.8},
        {"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 30, "reg_lambda": 10.0, "n_estimators": n_est, "subsample": 0.8, "colsample_bytree": 0.75},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 25, "reg_lambda": 5.0, "n_estimators": int(n_est * 1.25), "subsample": 0.8, "colsample_bytree": 0.75},
    ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_train, y_tr))
    fold_mats = []
    for tr_i, va_i in folds:
        prep = FoldSafePreprocessor(numeric_features, categorical_features).fit(X_train.iloc[tr_i])
        fold_mats.append((prep.transform(X_train.iloc[tr_i]), y_tr[tr_i], prep.transform(X_train.iloc[va_i]), y_tr[va_i]))

    cv_records: list[dict[str, Any]] = []
    best_params = param_grid[0]
    best_loss = float("inf")

    for params in param_grid:
        losses: list[float] = []
        for Xf_tr, yf_tr, Xf_va, yf_va in fold_mats:
            clf = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=n_threads,
                **params,
            )
            clf.fit(Xf_tr, yf_tr)
            p = clf.predict_proba(Xf_va)[:, 1]
            losses.append(float(log_loss(yf_va, p, labels=[0, 1])))
        mean_l = float(np.mean(losses))
        cv_records.append({"params": params, "mean_log_loss": round(mean_l, 6)})
        if mean_l < best_loss - 1e-12:
            best_loss = mean_l
            best_params = params

    full_prep = FoldSafePreprocessor(numeric_features, categorical_features).fit(X_train)
    X_tr_mat = full_prep.transform(X_train)
    final_clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=n_threads,
        **best_params,
    )
    final_clf.fit(X_tr_mat, y_tr)

    X_cal_mat = full_prep.transform(X_val_cal)
    cal_margin = np.asarray(
        final_clf.get_booster().predict(xgb.DMatrix(X_cal_mat), output_margin=True),
        dtype=np.float64,
    )
    calibrator = PlattCalibrator.fit(cal_margin, y_cal, input_name="xgb_raw_margin")

    return ChallengerModel(
        name="xgboost",
        estimator=final_clf,
        preprocessor=full_prep,
        calibrator=calibrator,
        best_params=best_params,
        cv_log_losses=cv_records,
    )
