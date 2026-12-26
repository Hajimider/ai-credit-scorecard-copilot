"""Monotone positive-slope Platt calibration fitted strictly on the calibration split (val_cal)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass
class PlattCalibrator:
    """Logistic calibrator P(y=1 | x) = sigmoid(slope * x + intercept) with slope > 0.

    For the integer scorecard, pass x = -scorecard_points so calibrated PD is guaranteed
    monotonically non-increasing in scorecard_points.
    For challenger tree models, pass x = raw_margin (log-odds).
    """

    slope: float
    intercept: float
    input_name: str = "neg_scorecard_points"
    x_mean: float = 0.0
    x_scale: float = 1.0

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        input_name: str = "neg_scorecard_points",
    ) -> PlattCalibrator:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        x_mean = float(np.mean(x_arr))
        x_scale = float(np.std(x_arr))
        if x_scale < 1e-12:
            x_scale = 1.0
        z = (x_arr - x_mean) / x_scale

        # Target prior for stable initialization
        p_bar = float(np.clip(y_arr.mean(), 1e-6, 1.0 - 1e-6))
        init_b = math.log(p_bar / (1.0 - p_bar))

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a_s, b_s = float(params[0]), float(params[1])
            logits = np.clip(a_s * z + b_s, -30.0, 30.0)
            # Stable log(1 + exp(logits)) - y * logits
            loss = float(np.mean(np.logaddexp(0.0, logits) - y_arr * logits))
            probs = 1.0 / (1.0 + np.exp(-logits))
            diff = probs - y_arr
            grad_a = float(np.mean(diff * z))
            grad_b = float(np.mean(diff))
            return loss, np.array([grad_a, grad_b], dtype=np.float64)

        res = minimize(
            loss_and_grad,
            x0=np.array([1.0, init_b], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-6, None), (None, None)],
        )
        a_s, b_s = float(res.x[0]), float(res.x[1])
        # Convert standardized params back to raw x scale: a_s * (x - mean)/scale + b_s
        slope = a_s / x_scale
        intercept = b_s - a_s * x_mean / x_scale
        return cls(
            slope=slope,
            intercept=intercept,
            input_name=input_name,
            x_mean=x_mean,
            x_scale=x_scale,
        )

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        logits = np.clip(self.slope * x_arr + self.intercept, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_single(self, x: float) -> float:
        logit = max(-30.0, min(30.0, self.slope * float(x) + self.intercept))
        return 1.0 / (1.0 + math.exp(-logit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_name": self.input_name,
            "slope": self.slope,
            "intercept": self.intercept,
            "x_mean": self.x_mean,
            "x_scale": self.x_scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattCalibrator:
        return cls(
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            input_name=str(data.get("input_name", "neg_scorecard_points")),
            x_mean=float(data.get("x_mean", 0.0)),
            x_scale=float(data.get("x_scale", 1.0)),
        )
