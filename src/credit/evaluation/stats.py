"""Exact two-sided McNemar test and stratified paired Bootstrap 95% percentile CI (seed=2026)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest

from credit.config import DEFAULT_SEED


def exact_mcnemar_test(
    offline_pass: Sequence[bool],
    online_pass: Sequence[bool],
) -> dict[str, Any]:
    """Two-sided exact McNemar test on paired binary primary endpoints.

    b = count(offline=True, online=False)
    c = count(offline=False, online=True)
    When b + c == 0, p_value = 1.0.
    """
    off = np.asarray(offline_pass, dtype=bool)
    on = np.asarray(online_pass, dtype=bool)
    if len(off) != len(on):
        raise ValueError(f"Mismatched pair lengths: offline={len(off)}, online={len(on)}")

    both_pass = int(np.sum(off & on))
    both_fail = int(np.sum((~off) & (~on)))
    b = int(np.sum(off & (~on)))
    c = int(np.sum((~off) & on))
    n_disc = b + c
    p_value = 1.0 if n_disc == 0 else float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)

    return {
        "n_pairs": int(len(off)),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "b_offline_only": b,
        "c_online_only": c,
        "p_value": round(p_value, 6),
    }


def stratified_paired_bootstrap_ci(
    categories: Sequence[str],
    offline_pass: Sequence[bool],
    online_pass: Sequence[bool],
    n_resamples: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Stratified paired Bootstrap (10,000 resamples, seed=2026) for online - offline pass-rate diff."""
    cats = np.asarray(categories, dtype=object)
    off = np.asarray(offline_pass, dtype=np.float64)
    on = np.asarray(online_pass, dtype=np.float64)
    n = len(cats)
    if not (len(off) == n and len(on) == n) or n == 0:
        raise ValueError("Invalid paired bootstrap inputs")

    rng = np.random.default_rng(seed)
    unique_cats = sorted(set(cats.tolist()))
    stratum_indices = {c: np.where(cats == c)[0] for c in unique_cats}

    diffs = on - off
    obs_off = float(off.mean())
    obs_on = float(on.mean())
    obs_diff = float(obs_on - obs_off)

    # Vectorized stratified bootstrap resampling (fast: ~20 ms for 10,000 resamples)
    boot_sum = np.zeros(n_resamples, dtype=np.float64)
    per_stratum: dict[str, dict[str, Any]] = {}
    for c in unique_cats:
        idx = stratum_indices[c]
        k = len(idx)
        stratum_diffs = diffs[idx]
        draw_idx = rng.integers(0, k, size=(n_resamples, k))
        boot_sum += stratum_diffs[draw_idx].sum(axis=1)
        per_stratum[str(c)] = {
            "n": int(k),
            "offline_passed": int(off[idx].sum()),
            "online_passed": int(on[idx].sum()),
            "offline_rate": round(float(off[idx].mean()), 6),
            "online_rate": round(float(on[idx].mean()), 6),
        }

    boot_diffs = boot_sum / float(n)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "seed": seed,
        "n_resamples": n_resamples,
        "offline_pass_rate": round(obs_off, 6),
        "online_pass_rate": round(obs_on, 6),
        "diff_online_minus_offline": round(obs_diff, 6),
        "ci_95": [round(float(ci_low), 6), round(float(ci_high), 6)],
        "per_stratum": per_stratum,
    }
