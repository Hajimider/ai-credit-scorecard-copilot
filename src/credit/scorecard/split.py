"""Leakage-proof deterministic train / val (val_cal + val_strat) / oot_proxy_test splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from credit.config import DEFAULT_SEED, SPLIT_VERSION


@dataclass(frozen=True)
class SplitBundle:
    train_idx: np.ndarray
    val_idx: np.ndarray
    val_cal_idx: np.ndarray
    val_strat_idx: np.ndarray
    oot_idx: np.ndarray
    oot_boundary_sk_id_curr: int
    split_digest: str
    summary: dict[str, Any]

    def split_labels_series(self, n_rows: int) -> pd.Series:
        labels = np.full(n_rows, "", dtype=object)
        labels[self.train_idx] = "train"
        labels[self.val_cal_idx] = "val_cal"
        labels[self.val_strat_idx] = "val_strat"
        labels[self.oot_idx] = "oot_proxy_test"
        return pd.Series(labels)


def make_splits(
    sk_id_curr: np.ndarray | pd.Series,
    target: np.ndarray | pd.Series,
    seed: int = DEFAULT_SEED,
) -> SplitBundle:
    """Split universe U into train (70%), val (15% -> half cal / half strat), and tail oot_proxy_test (15%).

    Rules from architecture_spec.md Section 4:
    - Sort by SK_ID_CURR ascending.
    - Tail round(0.15 * N) forms oot_proxy_test strictly without consulting TARGET.
    - Remaining head is stratified by TARGET (seed=2026) into train = round(0.70 * N) and val = remainder.
    - val is stratified 50/50 (seed=2026) into val_cal and val_strat.
    """
    keys = np.asarray(sk_id_curr, dtype=np.int64)
    y = np.asarray(target, dtype=np.int64)
    n = len(keys)
    if n < 20:
        raise ValueError(f"Dataset too small to split reliably: n={n}")
    if len(np.unique(keys)) != n:
        raise ValueError("SK_ID_CURR must be unique before splitting")

    order = np.argsort(keys, kind="mergesort")
    n_oot = int(round(0.15 * n))
    n_train = int(round(0.70 * n))
    n_head = n - n_oot
    n_val = n_head - n_train
    if n_val <= 1 or n_oot <= 0 or n_train <= 1:
        raise ValueError(f"Invalid split sizes for n={n}: train={n_train}, val={n_val}, oot={n_oot}")

    head_idx = order[:n_head]
    oot_idx = np.sort(order[n_head:])
    oot_boundary = int(keys[order[n_head]])

    # Stratified split on head ONLY (never touches oot labels)
    sss_tv = StratifiedShuffleSplit(n_splits=1, train_size=n_train, test_size=n_val, random_state=seed)
    rel_train, rel_val = next(sss_tv.split(head_idx, y[head_idx]))
    train_idx = np.sort(head_idx[rel_train])
    val_idx = np.sort(head_idx[rel_val])

    # Stratified 50/50 split of val into calibration set and strategy validation set
    n_val_cal = n_val // 2
    n_val_strat = n_val - n_val_cal
    sss_val = StratifiedShuffleSplit(
        n_splits=1,
        train_size=n_val_cal,
        test_size=n_val_strat,
        random_state=seed,
    )
    rel_cal, rel_strat = next(sss_val.split(val_idx, y[val_idx]))
    val_cal_idx = np.sort(val_idx[rel_cal])
    val_strat_idx = np.sort(val_idx[rel_strat])

    # Verify strict mutual exclusivity and complete union
    s_train, s_val, s_oot = set(train_idx.tolist()), set(val_idx.tolist()), set(oot_idx.tolist())
    assert s_train.isdisjoint(s_val) and s_train.isdisjoint(s_oot) and s_val.isdisjoint(s_oot)
    assert len(s_train | s_val | s_oot) == n
    assert set(val_cal_idx.tolist()).isdisjoint(set(val_strat_idx.tolist()))
    assert set(val_cal_idx.tolist()) | set(val_strat_idx.tolist()) == s_val

    digest_hasher = hashlib.sha256()
    digest_hasher.update(keys[train_idx].tobytes())
    digest_hasher.update(b"|")
    digest_hasher.update(keys[val_cal_idx].tobytes())
    digest_hasher.update(b"|")
    digest_hasher.update(keys[val_strat_idx].tobytes())
    digest_hasher.update(b"|")
    digest_hasher.update(keys[oot_idx].tobytes())
    split_digest = digest_hasher.hexdigest()

    summary = {
        "split_version": SPLIT_VERSION,
        "seed": seed,
        "total_rows": n,
        "oot_proxy_disclaimer": (
            "Public Home Credit tables lack absolute application dates; tail SK_ID_CURR "
            "serves strictly as an oot_proxy_test stress split and does not prove true temporal ordering."
        ),
        "oot_boundary_sk_id_curr": oot_boundary,
        "oot_min_sk_id_curr": int(keys[oot_idx].min()),
        "oot_max_sk_id_curr": int(keys[oot_idx].max()),
        "head_max_sk_id_curr": int(keys[head_idx].max()),
        "split_digest": split_digest,
        "counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "val_cal": int(len(val_cal_idx)),
            "val_strat": int(len(val_strat_idx)),
            "oot_proxy_test": int(len(oot_idx)),
        },
        "bad_rates": {
            "train": round(float(y[train_idx].mean()), 6),
            "val": round(float(y[val_idx].mean()), 6),
            "val_cal": round(float(y[val_cal_idx].mean()), 6),
            "val_strat": round(float(y[val_strat_idx].mean()), 6),
            "oot_proxy_test": round(float(y[oot_idx].mean()), 6),
        },
    }
    return SplitBundle(
        train_idx=train_idx,
        val_idx=val_idx,
        val_cal_idx=val_cal_idx,
        val_strat_idx=val_strat_idx,
        oot_idx=oot_idx,
        oot_boundary_sk_id_curr=oot_boundary,
        split_digest=split_digest,
        summary=summary,
    )
