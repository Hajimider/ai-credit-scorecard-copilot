"""Tests for exact split boundaries, disjointness, and zero test-label leakage invariance."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from credit.config import ALL_CANDIDATE_FEATURES
from credit.ingest.demo_generator import generate_demo_dataset
from credit.ingest.pipeline import run_seven_table_ingest
from credit.scorecard.model import fit_scorecard_pipeline
from credit.scorecard.split import make_splits


def test_split_exact_sizes_and_contiguous_oot_boundary() -> None:
    # Verify exact contract counts for N=10,000 (7,000 / 1,500 / 1,500)
    rng = np.random.default_rng(2026)
    keys = np.arange(100_001, 110_001, dtype=np.int64)
    y = (rng.random(10_000) < 0.08).astype(np.int64)

    sp = make_splits(keys, y, seed=2026)
    assert sp.summary["counts"]["train"] == 7_000
    assert sp.summary["counts"]["val"] == 1_500
    assert sp.summary["counts"]["oot_proxy_test"] == 1_500
    assert sp.summary["counts"]["val_cal"] + sp.summary["counts"]["val_strat"] == 1_500

    # Contiguous tail keys strictly greater than head keys
    assert keys[sp.train_idx].max() < sp.oot_boundary_sk_id_curr
    assert keys[sp.val_idx].max() < sp.oot_boundary_sk_id_curr
    assert keys[sp.oot_idx].min() == sp.oot_boundary_sk_id_curr

    # Verify exact full Home Credit formula counts (307,511 -> 215,258 / 46,126 / 46,127)
    n_full = 307_511
    assert round(0.15 * n_full) == 46_127
    assert round(0.70 * n_full) == 215_258
    assert n_full - round(0.15 * n_full) - round(0.70 * n_full) == 46_126


def test_mutating_oot_labels_changes_nothing_in_trained_scorecard(tmp_path: Path) -> None:
    """Flipping TARGET on oot_proxy_test must NOT change cutpoints, WOE, coefs, points, calibrator, or cutoff."""
    generate_demo_dataset(tmp_path, n_applications=2_000, seed=2026)
    ingest = run_seven_table_ingest(tmp_path, mode="demo", compute_file_digests=False)
    X = ingest.features_df[list(ALL_CANDIDATE_FEATURES)]
    keys = ingest.features_df["SK_ID_CURR"].to_numpy()
    y_orig = ingest.labels_df["TARGET"].to_numpy().copy()

    sp1 = make_splits(keys, y_orig, seed=2026)
    # Flip EVERY label on oot_proxy_test
    y_flipped = y_orig.copy()
    y_flipped[sp1.oot_idx] = 1 - y_flipped[sp1.oot_idx]
    sp2 = make_splits(keys, y_flipped, seed=2026)

    assert np.array_equal(sp1.train_idx, sp2.train_idx)
    assert np.array_equal(sp1.val_cal_idx, sp2.val_cal_idx)
    assert np.array_equal(sp1.oot_idx, sp2.oot_idx)
    assert sp1.split_digest == sp2.split_digest

    sc1 = fit_scorecard_pipeline(
        X.iloc[sp1.train_idx],
        y_orig[sp1.train_idx],
        X.iloc[sp1.val_cal_idx],
        y_orig[sp1.val_cal_idx],
        seed=2026,
        n_splits=3,
    )
    sc2 = fit_scorecard_pipeline(
        X.iloc[sp2.train_idx],
        y_flipped[sp2.train_idx],
        X.iloc[sp2.val_cal_idx],
        y_flipped[sp2.val_cal_idx],
        seed=2026,
        n_splits=3,
    )

    assert sc1.features == sc2.features
    assert sc1.base_points == sc2.base_points
    assert sc1.coefficients == sc2.coefficients
    assert sc1.export_scorecard_table() == sc2.export_scorecard_table()
    assert sc1.calibrator.to_dict() == sc2.calibrator.to_dict()
    assert sc1.compute_reject_score_cutoff(0.15) == sc2.compute_reject_score_cutoff(0.15)
