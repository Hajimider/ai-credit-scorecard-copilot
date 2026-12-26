"""Optimal monotonic binning (exact DP), smoothed WOE, and IV screening."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np
import pandas as pd

MISSING_BIN_ID = "__MISSING__"
OTHER_CATEGORY = "__OTHER__"
UNKNOWN_BIN_ID = "__UNKNOWN__"


def round_half_up(value: float) -> int:
    """Round half away from zero for both positive and negative numbers (e.g., 2.5->3, -2.5->-3)."""
    d = Decimal(str(value))
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_woe_iv_arrays(
    goods: np.ndarray,
    bads: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute smoothed WOE per participating bin and total IV.

    Empty fallback bins must NOT be passed here so k equals participating bins only.
    pG_i = (g_i + 0.5) / (G + 0.5*k)
    pB_i = (b_i + 0.5) / (B + 0.5*k)
    WOE_i = ln(pG_i / pB_i)
    IV = sum((pG_i - pB_i) * WOE_i)
    """
    g = np.asarray(goods, dtype=np.float64)
    b = np.asarray(bads, dtype=np.float64)
    k = len(g)
    if k == 0:
        return np.array([], dtype=np.float64), 0.0
    total_g = float(g.sum())
    total_b = float(b.sum())
    pg = (g + 0.5) / (total_g + 0.5 * k)
    pb = (b + 0.5) / (total_b + 0.5 * k)
    woe = np.log(pg / pb)
    iv = float(np.sum((pg - pb) * woe))
    return woe, iv


@dataclass
class BinSpec:
    bin_id: str
    bin_type: str  # "ordinary", "missing", "special", "unknown"
    label: str
    lower: float | None = None  # inclusive for numeric
    upper: float | None = None  # exclusive for numeric
    categories: tuple[str, ...] = ()
    count: int = 0
    goods: int = 0
    bads: int = 0
    bad_rate: float = 0.0
    woe: float = 0.0
    points: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_id": self.bin_id,
            "bin_type": self.bin_type,
            "label": self.label,
            "lower": self.lower,
            "upper": self.upper,
            "categories": list(self.categories),
            "count": self.count,
            "goods": self.goods,
            "bads": self.bads,
            "bad_rate": round(self.bad_rate, 6),
            "woe": round(self.woe, 6),
            "points": int(self.points),
        }


@dataclass
class FeatureBinning:
    feature: str
    dtype: str  # "numeric" or "categorical"
    status: str  # "selected" or "rejected"
    rejection_reason: str | None = None
    direction: str | None = None  # "non_decreasing" or "non_increasing"
    iv: float = 0.0
    high_iv_flagged: bool = False
    cutpoints: tuple[float, ...] = ()
    bins: list[BinSpec] = field(default_factory=list)
    rare_categories_merged: bool = False
    has_other_bin: bool = False

    def ordinary_bins(self) -> list[BinSpec]:
        return [b for b in self.bins if b.bin_type == "ordinary"]

    def bin_map(self) -> dict[str, BinSpec]:
        return {b.bin_id: b for b in self.bins}


def _iv_term(g_i: float, b_i: float, denom_g: float, denom_b: float) -> float:
    pg = (g_i + 0.5) / denom_g
    pb = (b_i + 0.5) / denom_b
    return float((pg - pb) * math.log(pg / pb))


def _solve_optimal_monotonic_dp(
    pre_g: np.ndarray,
    pre_b: np.ndarray,
    total_n: int,
    total_g: float,
    total_b: float,
    special_g: list[float],
    special_b: list[float],
    directions: tuple[str, ...],
    min_bins: int = 2,
    max_bins: int = 6,
    min_share: float = 0.05,
    min_goods: int = 10,
    min_bads: int = 10,
) -> tuple[str, tuple[int, ...], float] | None:
    """Exact DP finding the contiguous partition of M pre-bins into K in [min_bins..max_bins]
    maximizing total IV subject to strict bad-rate monotonicity and bin support constraints.

    Returns (direction, end_indices_tuple, best_iv) or None if infeasible.
    """
    m = len(pre_g)
    if m < min_bins:
        return None

    min_count = max(1, int(math.ceil(min_share * total_n - 1e-12)))
    cum_g = np.concatenate([[0.0], np.cumsum(pre_g)])
    cum_b = np.concatenate([[0.0], np.cumsum(pre_b)])
    k_special = len(special_g)

    # Precompute valid intervals [s, e)
    valid_intervals: dict[tuple[int, int], tuple[float, float, float]] = {}
    for s in range(m):
        for e in range(s + 1, m + 1):
            g_se = float(cum_g[e] - cum_g[s])
            b_se = float(cum_b[e] - cum_b[s])
            n_se = g_se + b_se
            if n_se >= min_count and g_se >= min_goods and b_se >= min_bads:
                valid_intervals[(s, e)] = (g_se, b_se, b_se / n_se)

    if not valid_intervals:
        return None

    # Group valid intervals by start index
    by_start: list[list[tuple[int, float, float, float]]] = [[] for _ in range(m)]
    for (s, e), (g_se, b_se, br_se) in valid_intervals.items():
        by_start[s].append((e, g_se, b_se, br_se))

    best_candidate: tuple[float, int, tuple[int, ...], str] | None = None
    # Tie-break: maximize IV (tol 1e-12), then minimize K, then lexicographically smaller cut indices

    for k_ord in range(min_bins, min(max_bins, m) + 1):
        k_total = k_ord + k_special
        denom_g = total_g + 0.5 * k_total
        denom_b = total_b + 0.5 * k_total

        special_iv = sum(
            _iv_term(sg, sb, denom_g, denom_b)
            for sg, sb in zip(special_g, special_b, strict=True)
        )

        # Interval IV lookup for this fixed k_total
        iv_lookup = {
            (s, e): _iv_term(g_se, b_se, denom_g, denom_b)
            for (s, e), (g_se, b_se, _) in valid_intervals.items()
        }

        for direction in directions:
            # DP layers: dp[step] maps (end_pos, prev_start) -> (best_iv, path_tuple)
            # We track (start, end) of last bin because monotonicity depends on its bad rate.
            dp: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
            for e, _, _, _ in by_start[0]:
                # Ensure enough remaining pre-bins for remaining k_ord - 1 bins
                if m - e >= k_ord - 1:
                    dp[(0, e)] = (iv_lookup[(0, e)], (e,))

            for step in range(2, k_ord + 1):
                rem_after = k_ord - step
                next_dp: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
                for (prev_s, prev_e), (prev_iv, prev_path) in dp.items():
                    prev_br = valid_intervals[(prev_s, prev_e)][2]
                    if prev_e >= m:
                        continue
                    for next_e, _, _, next_br in by_start[prev_e]:
                        if rem_after == 0 and next_e != m:
                            continue
                        if rem_after > 0 and m - next_e < rem_after:
                            continue
                        if direction == "non_decreasing" and next_br + 1e-15 < prev_br:
                            continue
                        if direction == "non_increasing" and next_br - 1e-15 > prev_br:
                            continue
                        cand_iv = prev_iv + iv_lookup[(prev_e, next_e)]
                        cand_path = (*prev_path, next_e)
                        key = (prev_e, next_e)
                        existing = next_dp.get(key)
                        if (
                            existing is None
                            or cand_iv > existing[0] + 1e-12
                            or (abs(cand_iv - existing[0]) <= 1e-12 and cand_path < existing[1])
                        ):
                            next_dp[key] = (cand_iv, cand_path)
                dp = next_dp
                if not dp:
                    break

            for (_, end_pos), (ord_iv, path) in dp.items():
                if end_pos != m:
                    continue
                tot_iv = ord_iv + special_iv
                if best_candidate is None:
                    best_candidate = (tot_iv, k_ord, path, direction)
                else:
                    b_iv, b_k, b_path, _ = best_candidate
                    if tot_iv > b_iv + 1e-12 or abs(tot_iv - b_iv) <= 1e-12 and (
                        k_ord < b_k or (k_ord == b_k and path < b_path)
                    ):
                        best_candidate = (tot_iv, k_ord, path, direction)

    if best_candidate is None:
        return None
    best_iv, _, best_path, best_dir = best_candidate
    return best_dir, best_path, best_iv


def _fit_numeric_feature(
    feature: str,
    values: pd.Series,
    y: np.ndarray,
    max_prebins: int = 20,
    min_iv: float = 0.02,
    high_iv_threshold: float = 0.50,
) -> FeatureBinning:
    arr = values.to_numpy(dtype=np.float64)
    total_n = len(arr)
    total_b = float(y.sum())
    total_g = float(total_n - total_b)

    miss_mask = ~np.isfinite(arr)
    valid_mask = ~miss_mask
    special_g: list[float] = []
    special_b: list[float] = []
    has_missing = bool(miss_mask.any())
    if has_missing:
        mb = float(y[miss_mask].sum())
        mg = float(miss_mask.sum() - mb)
        special_g.append(mg)
        special_b.append(mb)

    valid_vals = arr[valid_mask]
    valid_y = y[valid_mask]
    if len(valid_vals) < 20 or np.unique(valid_vals).size < 2:
        return FeatureBinning(
            feature=feature,
            dtype="numeric",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )

    quantiles = np.linspace(0.0, 1.0, max_prebins + 1)
    raw_edges = np.unique(np.quantile(valid_vals, quantiles))
    if len(raw_edges) < 3:
        # Fallback to unique midpoints if discrete with few distinct values (e.g. binary 0/1)
        uniq = np.unique(valid_vals)
        if len(uniq) < 2:
            return FeatureBinning(
                feature=feature,
                dtype="numeric",
                status="rejected",
                rejection_reason="no_feasible_monotonic_binning",
            )
        inner_cuts = (uniq[:-1] + uniq[1:]) / 2.0
    else:
        inner_cuts = raw_edges[1:-1]

    # Left-closed right-open: bin_idx = searchsorted(inner_cuts, x, side="right")
    pre_idx = np.searchsorted(inner_cuts, valid_vals, side="right")
    m = len(inner_cuts) + 1
    pre_n = np.bincount(pre_idx, minlength=m).astype(np.float64)
    pre_b = np.bincount(pre_idx, weights=valid_y, minlength=m).astype(np.float64)
    pre_g = pre_n - pre_b

    # Drop empty pre-bins while preserving exact inner cut boundaries
    non_empty = np.where(pre_n > 0)[0]
    if len(non_empty) < 2:
        return FeatureBinning(
            feature=feature,
            dtype="numeric",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )
    kept_cuts = np.array([inner_cuts[i - 1] for i in non_empty[1:]], dtype=np.float64)
    pre_idx = np.searchsorted(kept_cuts, valid_vals, side="right")
    m = len(kept_cuts) + 1
    pre_n = np.bincount(pre_idx, minlength=m).astype(np.float64)
    pre_b = np.bincount(pre_idx, weights=valid_y, minlength=m).astype(np.float64)
    pre_g = pre_n - pre_b

    sol = _solve_optimal_monotonic_dp(
        pre_g=pre_g,
        pre_b=pre_b,
        total_n=total_n,
        total_g=total_g,
        total_b=total_b,
        special_g=special_g,
        special_b=special_b,
        directions=("non_decreasing", "non_increasing"),
    )
    if sol is None:
        return FeatureBinning(
            feature=feature,
            dtype="numeric",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )

    direction, end_indices, _ = sol
    final_cuts = tuple(float(kept_cuts[e - 1]) for e in end_indices[:-1])

    # Build participating bin statistics & compute exact smoothed WOE / IV
    ord_goods: list[float] = []
    ord_bads: list[float] = []
    prev_e = 0
    for e in end_indices:
        ord_goods.append(float(pre_g[prev_e:e].sum()))
        ord_bads.append(float(pre_b[prev_e:e].sum()))
        prev_e = e

    all_g = np.array(ord_goods + special_g, dtype=np.float64)
    all_b = np.array(ord_bads + special_b, dtype=np.float64)
    woes, iv = compute_woe_iv_arrays(all_g, all_b)

    bins: list[BinSpec] = []
    k_ord = len(end_indices)
    for idx in range(k_ord):
        lo = None if idx == 0 else final_cuts[idx - 1]
        hi = None if idx == k_ord - 1 else final_cuts[idx]
        lo_str = "-inf" if lo is None else f"{lo:.6g}"
        hi_str = "+inf" if hi is None else f"{hi:.6g}"
        cnt = int(round(ord_goods[idx] + ord_bads[idx]))
        g_i = int(round(ord_goods[idx]))
        b_i = int(round(ord_bads[idx]))
        bins.append(
            BinSpec(
                bin_id=f"B{idx}",
                bin_type="ordinary",
                label=f"[{lo_str}, {hi_str})",
                lower=lo,
                upper=hi,
                count=cnt,
                goods=g_i,
                bads=b_i,
                bad_rate=b_i / cnt if cnt > 0 else 0.0,
                woe=float(woes[idx]),
            )
        )

    if has_missing:
        cnt = int(round(special_g[0] + special_b[0]))
        g_i = int(round(special_g[0]))
        b_i = int(round(special_b[0]))
        bins.append(
            BinSpec(
                bin_id=MISSING_BIN_ID,
                bin_type="missing",
                label="MISSING",
                count=cnt,
                goods=g_i,
                bads=b_i,
                bad_rate=b_i / cnt if cnt > 0 else 0.0,
                woe=float(woes[k_ord]),
            )
        )

    status = "selected"
    reason: str | None = None
    if iv < min_iv:
        status = "rejected"
        reason = "low_iv"

    return FeatureBinning(
        feature=feature,
        dtype="numeric",
        status=status,
        rejection_reason=reason,
        direction=direction,
        iv=float(iv),
        high_iv_flagged=bool(iv > high_iv_threshold),
        cutpoints=final_cuts,
        bins=bins,
    )


def _fit_categorical_feature(
    feature: str,
    values: pd.Series,
    y: np.ndarray,
    rare_threshold: float = 0.01,
    min_iv: float = 0.02,
    high_iv_threshold: float = 0.50,
) -> FeatureBinning:
    total_n = len(values)
    total_b = float(y.sum())
    total_g = float(total_n - total_b)

    miss_mask = values.isna().to_numpy()
    special_g: list[float] = []
    special_b: list[float] = []
    has_missing = bool(miss_mask.any())
    if has_missing:
        mb = float(y[miss_mask].sum())
        mg = float(miss_mask.sum() - mb)
        special_g.append(mg)
        special_b.append(mb)

    valid_mask = ~miss_mask
    if int(valid_mask.sum()) < 20:
        return FeatureBinning(
            feature=feature,
            dtype="categorical",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )

    s_valid = values.loc[valid_mask].astype(str)
    y_valid = y[valid_mask]
    counts = s_valid.value_counts()
    rare_cats = set(counts[counts / total_n < rare_threshold].index.tolist())
    rare_merged = len(rare_cats) > 0
    mapped = s_valid.where(~s_valid.isin(rare_cats), OTHER_CATEGORY)

    cat_df = pd.DataFrame({"cat": mapped.to_numpy(), "y": y_valid})
    grp = cat_df.groupby("cat", sort=True)["y"].agg(["count", "sum"]).reset_index()
    grp["goods"] = grp["count"] - grp["sum"]
    grp["smooth_br"] = (grp["sum"] + 0.5) / (grp["count"] + 1.0)
    grp = grp.sort_values(["smooth_br", "cat"], ascending=[True, True]).reset_index(drop=True)

    if len(grp) < 2:
        return FeatureBinning(
            feature=feature,
            dtype="categorical",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )

    pre_g = grp["goods"].to_numpy(dtype=np.float64)
    pre_b = grp["sum"].to_numpy(dtype=np.float64)
    cat_names = grp["cat"].tolist()

    sol = _solve_optimal_monotonic_dp(
        pre_g=pre_g,
        pre_b=pre_b,
        total_n=total_n,
        total_g=total_g,
        total_b=total_b,
        special_g=special_g,
        special_b=special_b,
        directions=("non_decreasing",),
    )
    if sol is None:
        return FeatureBinning(
            feature=feature,
            dtype="categorical",
            status="rejected",
            rejection_reason="no_feasible_monotonic_binning",
        )

    direction, end_indices, _ = sol
    ord_goods: list[float] = []
    ord_bads: list[float] = []
    ord_cats: list[tuple[str, ...]] = []
    prev_e = 0
    for e in end_indices:
        ord_goods.append(float(pre_g[prev_e:e].sum()))
        ord_bads.append(float(pre_b[prev_e:e].sum()))
        ord_cats.append(tuple(cat_names[prev_e:e]))
        prev_e = e

    all_g = np.array(ord_goods + special_g, dtype=np.float64)
    all_b = np.array(ord_bads + special_b, dtype=np.float64)
    woes, iv = compute_woe_iv_arrays(all_g, all_b)

    bins: list[BinSpec] = []
    k_ord = len(end_indices)
    has_other = any(OTHER_CATEGORY in cats for cats in ord_cats)
    for idx in range(k_ord):
        cnt = int(round(ord_goods[idx] + ord_bads[idx]))
        g_i = int(round(ord_goods[idx]))
        b_i = int(round(ord_bads[idx]))
        bins.append(
            BinSpec(
                bin_id=f"C{idx}",
                bin_type="ordinary",
                label=" | ".join(ord_cats[idx]),
                categories=ord_cats[idx],
                count=cnt,
                goods=g_i,
                bads=b_i,
                bad_rate=b_i / cnt if cnt > 0 else 0.0,
                woe=float(woes[idx]),
            )
        )

    if has_missing:
        cnt = int(round(special_g[0] + special_b[0]))
        g_i = int(round(special_g[0]))
        b_i = int(round(special_b[0]))
        bins.append(
            BinSpec(
                bin_id=MISSING_BIN_ID,
                bin_type="missing",
                label="MISSING",
                count=cnt,
                goods=g_i,
                bads=b_i,
                bad_rate=b_i / cnt if cnt > 0 else 0.0,
                woe=float(woes[k_ord]),
            )
        )

    status = "selected"
    reason: str | None = None
    if iv < min_iv:
        status = "rejected"
        reason = "low_iv"

    return FeatureBinning(
        feature=feature,
        dtype="categorical",
        status=status,
        rejection_reason=reason,
        direction=direction,
        iv=float(iv),
        high_iv_flagged=bool(iv > high_iv_threshold),
        bins=bins,
        rare_categories_merged=rare_merged,
        has_other_bin=has_other,
    )


class MonotonicBinner:
    """Fits optimal monotonic binnings across all candidate numeric & categorical features."""

    def __init__(
        self,
        numeric_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
        min_iv: float = 0.02,
        high_iv_threshold: float = 0.50,
    ) -> None:
        self.numeric_features = tuple(numeric_features)
        self.categorical_features = tuple(categorical_features)
        self.min_iv = min_iv
        self.high_iv_threshold = high_iv_threshold
        self.feature_binnings: dict[str, FeatureBinning] = {}
        self.selected_features: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> MonotonicBinner:
        y_arr = np.asarray(y, dtype=np.int64)
        self.feature_binnings = {}
        self.selected_features = []

        for col in self.numeric_features:
            if col not in X.columns:
                continue
            fb = _fit_numeric_feature(
                feature=col,
                values=X[col],
                y=y_arr,
                min_iv=self.min_iv,
                high_iv_threshold=self.high_iv_threshold,
            )
            self.feature_binnings[col] = fb
            if fb.status == "selected":
                self.selected_features.append(col)

        for col in self.categorical_features:
            if col not in X.columns:
                continue
            fb = _fit_categorical_feature(
                feature=col,
                values=X[col],
                y=y_arr,
                min_iv=self.min_iv,
                high_iv_threshold=self.high_iv_threshold,
            )
            self.feature_binnings[col] = fb
            if fb.status == "selected":
                self.selected_features.append(col)

        return self

    def assign_bin_ids(self, fb: FeatureBinning, series: pd.Series) -> np.ndarray:
        """Assign each row of series to its bin_id (or __UNKNOWN__ for unseen fallback)."""
        n = len(series)
        out = np.empty(n, dtype=object)
        has_missing_bin = any(b.bin_id == MISSING_BIN_ID for b in fb.bins)

        if fb.dtype == "numeric":
            arr = series.to_numpy(dtype=np.float64)
            miss = ~np.isfinite(arr)
            cuts = np.asarray(fb.cutpoints, dtype=np.float64)
            valid_idx = np.searchsorted(cuts, arr[~miss], side="right")
            ord_ids = np.array([f"B{i}" for i in range(len(cuts) + 1)], dtype=object)
            out[~miss] = ord_ids[valid_idx]
            out[miss] = MISSING_BIN_ID if has_missing_bin else UNKNOWN_BIN_ID
            return out

        # Categorical
        cat_to_bin: dict[str, str] = {}
        other_bin_id: str | None = None
        for b in fb.ordinary_bins():
            for c in b.categories:
                cat_to_bin[c] = b.bin_id
                if c == OTHER_CATEGORY:
                    other_bin_id = b.bin_id

        fallback = other_bin_id if other_bin_id is not None else UNKNOWN_BIN_ID
        miss = series.isna().to_numpy()
        vals = series.astype(str).to_numpy()
        for i in range(n):
            if miss[i]:
                out[i] = MISSING_BIN_ID if has_missing_bin else UNKNOWN_BIN_ID
            else:
                out[i] = cat_to_bin.get(vals[i], fallback)
        return out

    def assign_single_bin_id(self, fb: FeatureBinning, value: Any) -> str:
        """Fast single-applicant bin lookup."""
        has_missing_bin = any(b.bin_id == MISSING_BIN_ID for b in fb.bins)
        is_null = value is None or (isinstance(value, float) and not math.isfinite(value))
        if not is_null:
            try:
                is_null = bool(pd.isna(value))
            except Exception:
                is_null = False
        if is_null:
            return MISSING_BIN_ID if has_missing_bin else UNKNOWN_BIN_ID

        if fb.dtype == "numeric":
            v = float(value)
            idx = 0
            for c in fb.cutpoints:
                if v < c:
                    break
                idx += 1
            return f"B{idx}"

        s_val = str(value)
        other_bin_id: str | None = None
        for b in fb.ordinary_bins():
            if s_val in b.categories:
                return b.bin_id
            if OTHER_CATEGORY in b.categories:
                other_bin_id = b.bin_id
        return other_bin_id if other_bin_id is not None else UNKNOWN_BIN_ID

    def transform_woe(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        """Transform DataFrame to WOE matrix (unseen fallback maps to neutral WOE = 0.0)."""
        cols = features if features is not None else self.selected_features
        woe_data: dict[str, np.ndarray] = {}
        for col in cols:
            fb = self.feature_binnings[col]
            bin_ids = self.assign_bin_ids(fb, X[col])
            lookup = {b.bin_id: b.woe for b in fb.bins}
            lookup[UNKNOWN_BIN_ID] = 0.0
            woe_data[col] = np.fromiter((lookup.get(bid, 0.0) for bid in bin_ids), dtype=np.float64, count=len(bin_ids))
        return pd.DataFrame(woe_data, index=X.index)

    def binning_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "feature": fb.feature,
                "dtype": fb.dtype,
                "status": fb.status,
                "rejection_reason": fb.rejection_reason,
                "direction": fb.direction,
                "iv": round(fb.iv, 6),
                "high_iv_flagged": fb.high_iv_flagged,
                "n_ordinary_bins": len(fb.ordinary_bins()),
                "n_total_bins": len(fb.bins),
            }
            for fb in self.feature_binnings.values()
        ]
