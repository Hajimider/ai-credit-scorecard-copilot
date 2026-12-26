"""80-case frozen AI Eval suite, exact two-sided McNemar test, and stratified paired Bootstrap CI."""

from credit.evaluation.benchmark_builder import build_frozen_benchmark_80, ensure_benchmark_file
from credit.evaluation.runner import run_offline_eval, run_paired_comparison
from credit.evaluation.stats import exact_mcnemar_test, stratified_paired_bootstrap_ci

__all__ = [
    "build_frozen_benchmark_80",
    "ensure_benchmark_file",
    "exact_mcnemar_test",
    "run_offline_eval",
    "run_paired_comparison",
    "stratified_paired_bootstrap_ci",
]
