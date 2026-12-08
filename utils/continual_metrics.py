"""Canonical paper metrics for continual-learning experiments.

Keep these functions free of W&B and trainer state so the values reported by
training can be recomputed from the raw checkpoint trace.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def weighted_anytime_accuracy(
    checkpoint_accuracies: Sequence[float],
    checkpoint_batch_counts: Sequence[int],
) -> float:
    """Return WAI, weighting every checkpoint by its stream-batch count."""
    accuracies = np.asarray(checkpoint_accuracies, dtype=float)
    batch_counts = np.asarray(checkpoint_batch_counts, dtype=float)
    if accuracies.ndim != 1 or batch_counts.ndim != 1:
        raise ValueError("WAI inputs must be one-dimensional")
    if len(accuracies) == 0 or len(accuracies) != len(batch_counts):
        raise ValueError("WAI requires equally sized, non-empty inputs")
    if not np.all(np.isfinite(accuracies)):
        raise ValueError("WAI accuracies must be finite")
    if not np.all(np.isfinite(batch_counts)) or np.any(batch_counts <= 0):
        raise ValueError("WAI batch counts must be finite and strictly positive")
    return float(np.average(accuracies, weights=batch_counts))


def final_accuracy(checkpoint_accuracies: Sequence[float]) -> float:
    """Return final accuracy (FA) from a checkpoint-accuracy curve."""
    accuracies = np.asarray(checkpoint_accuracies, dtype=float)
    if accuracies.ndim != 1 or len(accuracies) == 0:
        raise ValueError("FA requires a non-empty one-dimensional curve")
    if not np.all(np.isfinite(accuracies)):
        raise ValueError("FA accuracies must be finite")
    return float(accuracies[-1])


def final_forgetting(
    per_class_checkpoint_accuracy: Sequence[Sequence[float]],
    observed_classes: int | None = None,
) -> float:
    """Return class-wise final forgetting in percentage points.

    The input shape is ``[checkpoint, class]``.  Only classes encountered by
    the final checkpoint are included; callers can pass ``observed_classes``
    for a partial stream.  Unseen-class placeholder zeros are consequently not
    allowed to affect the metric.
    """
    matrix = np.asarray(per_class_checkpoint_accuracy, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("FF requires a non-empty [checkpoint, class] matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("FF values must be finite")
    if observed_classes is None:
        observed_classes = matrix.shape[1]
    observed_classes = int(observed_classes)
    if observed_classes < 1 or observed_classes > matrix.shape[1]:
        raise ValueError("observed_classes is outside the matrix class dimension")
    observed = matrix[:, :observed_classes]
    return float(np.mean(np.max(observed, axis=0) - observed[-1]))
