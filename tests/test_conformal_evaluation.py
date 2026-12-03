"""Check held-out metrics against the labels in explicit prediction sets."""

import sys
from pathlib import Path

import numpy as np

TRAINING_DIR = Path(__file__).parents[1] / "scripts" / "model-training"
sys.path.insert(0, str(TRAINING_DIR))

from calibrate_model import evaluate_prediction_sets  # noqa: E402


def test_coverage_counts_the_threshold_crossing_label():
    probabilities = np.array([[0.70, 0.25, 0.05], [0.25, 0.05, 0.70]])
    observed = np.array([1, 1])
    weights = np.array([3.0, 1.0])
    # The two returned sets are [A, B] and [C, A]. Only the first contains B.
    coverage, size = evaluate_prediction_sets(
        probabilities, ["A", "B", "C"], observed, weights, 0.9
    )
    assert coverage == 0.75
    assert size == 2


def test_exact_cutoff_and_roundoff_at_one():
    categories = ["A", "B", "C"]
    probabilities = np.array([[0.5, 0.375, 0.125]])
    weights = np.ones(1)
    assert evaluate_prediction_sets(
        probabilities, categories, np.array([2]), weights, 0.875
    ) == (0.0, 2.0)
    assert evaluate_prediction_sets(
        probabilities * (1 - 1e-8), categories, np.array([2]), weights, 1.0
    ) == (1.0, 3.0)
