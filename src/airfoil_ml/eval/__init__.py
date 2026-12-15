"""Evaluation metrics, statistical tests, benchmarks, and plotting."""

from airfoil_ml.eval.metrics import (
    aggregate_seed_metrics,
    benchmark_surrogate_inference,
    compute_error_metrics,
    compute_speedup,
    paired_wilcoxon_test,
)
from airfoil_ml.eval.report import (
    generate_comparison_table,
    plot_convergence_map,
    plot_cp_overlay,
    plot_data_scaling_curve,
    plot_parity_and_metrics,
    plot_physical_field_example,
    plot_training_curves,
)

__all__ = [
    "aggregate_seed_metrics",
    "benchmark_surrogate_inference",
    "compute_error_metrics",
    "compute_speedup",
    "generate_comparison_table",
    "paired_wilcoxon_test",
    "plot_convergence_map",
    "plot_cp_overlay",
    "plot_data_scaling_curve",
    "plot_parity_and_metrics",
    "plot_physical_field_example",
    "plot_training_curves",
]
