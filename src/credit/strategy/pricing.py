"""Risk-based pricing and credit decision engine with exact Decimal boundary and EV arithmetic."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np

from credit.config import POLICY_VERSION

DEFAULT_BASE_APR = Decimal("0.12")
DEFAULT_LGD = Decimal("0.60")
DEFAULT_R_FUND = Decimal("0.04")
REJECT_PD_THRESHOLD = Decimal("0.15")

# Left-closed, right-open intervals; E includes 1.0
GRADE_TABLE: tuple[dict[str, Any], ...] = (
    {
        "grade": "A",
        "pd_min": Decimal("0.00"),
        "pd_max": Decimal("0.03"),
        "limit_multiplier": Decimal("1.20"),
        "pricing_multiplier": Decimal("0.85"),
        "initial_action": "APPROVE",
    },
    {
        "grade": "B",
        "pd_min": Decimal("0.03"),
        "pd_max": Decimal("0.06"),
        "limit_multiplier": Decimal("1.00"),
        "pricing_multiplier": Decimal("1.00"),
        "initial_action": "APPROVE",
    },
    {
        "grade": "C",
        "pd_min": Decimal("0.06"),
        "pd_max": Decimal("0.10"),
        "limit_multiplier": Decimal("0.80"),
        "pricing_multiplier": Decimal("1.20"),
        "initial_action": "APPROVE",
    },
    {
        "grade": "D",
        "pd_min": Decimal("0.10"),
        "pd_max": Decimal("0.15"),
        "limit_multiplier": Decimal("0.50"),
        "pricing_multiplier": Decimal("1.40"),
        "initial_action": "REVIEW",
    },
    {
        "grade": "E",
        "pd_min": Decimal("0.15"),
        "pd_max": Decimal("1.00"),
        "limit_multiplier": Decimal("0.00"),
        "pricing_multiplier": Decimal("0.00"),
        "initial_action": "REJECT",
    },
)


def _to_decimal(val: float | int | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


@dataclass(frozen=True)
class PricingDecision:
    risk_grade: str
    initial_action: str
    decision: str
    ev_downgraded_to_review: bool
    credit_limit_multiplier: float
    pricing_multiplier: float
    ead: float
    apr: float | None
    expected_value: float
    is_quoted: bool
    policy_version: str = POLICY_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk_grade": self.risk_grade,
            "initial_action": self.initial_action,
            "decision": self.decision,
            "ev_downgraded_to_review": self.ev_downgraded_to_review,
            "credit_limit_multiplier": self.credit_limit_multiplier,
            "pricing_multiplier": self.pricing_multiplier,
            "ead": self.ead,
            "apr": self.apr,
            "expected_value": self.expected_value,
            "is_quoted": self.is_quoted,
            "policy_version": self.policy_version,
        }


def assign_grade_rule(pd_value: float | Decimal) -> dict[str, Any]:
    """Assign risk grade using unrounded PD with left-closed right-open intervals (E includes 1)."""
    p = _to_decimal(pd_value)
    if p < Decimal("0"):
        p = Decimal("0")
    if p > Decimal("1"):
        p = Decimal("1")
    for row in GRADE_TABLE:
        if row["grade"] == "E":
            if p >= row["pd_min"]:
                return row
        elif row["pd_min"] <= p < row["pd_max"]:
            return row
    return GRADE_TABLE[-1]


def evaluate_applicant_pricing(
    pd_scorecard: float | Decimal,
    application_amount: float | Decimal,
    base_apr: float | Decimal = DEFAULT_BASE_APR,
    lgd: float | Decimal = DEFAULT_LGD,
    r_fund: float | Decimal = DEFAULT_R_FUND,
) -> PricingDecision:
    """Compute exact risk grade, EAD, APR, EV, and decision for a single applicant.

    Formula (architecture_spec.md Section 7):
    - EAD = application_amount * limit_multiplier
    - APR = base_apr * pricing_multiplier (None for Grade E)
    - EV = EAD * [(1 - p) * APR - p * LGD - r_fund] (0 for Grade E)
    - For non-E grades, EV <= 0 downgrades decision to REVIEW.
    """
    p = _to_decimal(pd_scorecard)
    amt = max(Decimal("0"), _to_decimal(application_amount))
    b_apr = _to_decimal(base_apr)
    d_lgd = _to_decimal(lgd)
    d_rf = _to_decimal(r_fund)

    rule = assign_grade_rule(p)
    grade = str(rule["grade"])
    lim_mult: Decimal = rule["limit_multiplier"]
    prc_mult: Decimal = rule["pricing_multiplier"]
    init_act = str(rule["initial_action"])

    if grade == "E":
        return PricingDecision(
            risk_grade="E",
            initial_action="REJECT",
            decision="REJECT",
            ev_downgraded_to_review=False,
            credit_limit_multiplier=0.0,
            pricing_multiplier=0.0,
            ead=0.0,
            apr=None,
            expected_value=0.0,
            is_quoted=False,
        )

    ead = amt * lim_mult
    apr = b_apr * prc_mult
    ev = ead * ((Decimal("1") - p) * apr - p * d_lgd - d_rf)

    downgraded = ev <= Decimal("0")
    decision = "REVIEW" if downgraded else init_act

    ead_q = float(ead.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    ev_q = float(ev.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    apr_q = float(apr.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))

    return PricingDecision(
        risk_grade=grade,
        initial_action=init_act,
        decision=decision,
        ev_downgraded_to_review=downgraded,
        credit_limit_multiplier=float(lim_mult),
        pricing_multiplier=float(prc_mult),
        ead=ead_q,
        apr=apr_q,
        expected_value=ev_q,
        is_quoted=True,
    )


def evaluate_portfolio_decisions(
    pd_scorecard: np.ndarray,
    amounts: np.ndarray,
    base_apr: float = 0.12,
    lgd: float = 0.60,
    r_fund: float = 0.04,
) -> dict[str, np.ndarray]:
    """Vectorized portfolio pricing evaluation matching exact single-applicant rules."""
    p = np.asarray(pd_scorecard, dtype=np.float64)
    amt = np.maximum(0.0, np.asarray(amounts, dtype=np.float64))
    n = len(p)

    grades = np.full(n, "E", dtype=object)
    lim_mult = np.zeros(n, dtype=np.float64)
    prc_mult = np.zeros(n, dtype=np.float64)
    init_act = np.full(n, "REJECT", dtype=object)

    mask_a = p < 0.03
    mask_b = (p >= 0.03) & (p < 0.06)
    mask_c = (p >= 0.06) & (p < 0.10)
    mask_d = (p >= 0.10) & (p < 0.15)

    grades[mask_a], lim_mult[mask_a], prc_mult[mask_a], init_act[mask_a] = "A", 1.20, 0.85, "APPROVE"
    grades[mask_b], lim_mult[mask_b], prc_mult[mask_b], init_act[mask_b] = "B", 1.00, 1.00, "APPROVE"
    grades[mask_c], lim_mult[mask_c], prc_mult[mask_c], init_act[mask_c] = "C", 0.80, 1.20, "APPROVE"
    grades[mask_d], lim_mult[mask_d], prc_mult[mask_d], init_act[mask_d] = "D", 0.50, 1.40, "REVIEW"

    ead = amt * lim_mult
    apr = np.where(grades == "E", np.nan, base_apr * prc_mult)
    ev = np.where(grades == "E", 0.0, ead * ((1.0 - p) * apr - p * lgd - r_fund))

    decisions = init_act.copy()
    downgrade_mask = (grades != "E") & (ev <= 0.0)
    decisions[downgrade_mask] = "REVIEW"

    return {
        "risk_grade": grades,
        "decision": decisions,
        "credit_limit_multiplier": lim_mult,
        "pricing_multiplier": prc_mult,
        "ead": ead,
        "apr": apr,
        "expected_value": ev,
    }


def export_grade_table_json() -> list[dict[str, Any]]:
    return [
        {
            "grade": r["grade"],
            "pd_min": float(r["pd_min"]),
            "pd_max": float(r["pd_max"]),
            "limit_multiplier": float(r["limit_multiplier"]),
            "pricing_multiplier": float(r["pricing_multiplier"]),
            "initial_action": r["initial_action"],
        }
        for r in GRADE_TABLE
    ]
