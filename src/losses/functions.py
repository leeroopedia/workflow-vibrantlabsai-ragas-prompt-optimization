"""Loss functions measuring alignment between predicted and ground truth scores.

These drive the prompt optimization loop — the optimizer minimizes the chosen
loss function over the annotated dataset.
"""

from abc import ABC, abstractmethod
from typing import List, Literal


class Loss(ABC):
    """Abstract base class for optimization loss functions.

    A loss function compares predicted metric values against ground truth
    annotations and returns a scalar indicating how far apart they are.
    Lower values are better.
    """

    @abstractmethod
    def __call__(self, predicted: List, actual: List) -> float:
        """Compute the loss between predicted and actual values.

        Args:
            predicted: List of predicted metric values.
            actual: List of ground truth metric values.

        Returns:
            A non-negative float loss value.
        """
        ...


class MSELoss(Loss):
    """Mean Squared Error loss for continuous-valued metrics.

    Suitable for numeric metrics that produce continuous scores (e.g., 0.0–1.0).

    Args:
        reduction: How to aggregate per-sample losses — 'mean' or 'sum'.

    Example:
        >>> loss = MSELoss(reduction="mean")
        >>> loss([0.8, 0.6], [1.0, 0.5])
        0.025
    """

    def __init__(self, reduction: Literal["mean", "sum"] = "mean"):
        self.reduction = reduction

    def __call__(self, predicted: List, actual: List) -> float:
        if len(predicted) != len(actual):
            raise ValueError(
                f"Length mismatch: predicted has {len(predicted)} items, "
                f"actual has {len(actual)}"
            )
        if len(predicted) == 0:
            return 0.0

        total = sum((float(p) - float(a)) ** 2 for p, a in zip(predicted, actual))
        if self.reduction == "mean":
            return total / len(predicted)
        return total

    def __repr__(self) -> str:
        return f"MSELoss(reduction='{self.reduction}')"


class BinaryMetricLoss(Loss):
    """Loss for binary/discrete-valued metrics using accuracy or F1 scoring.

    Since this is a *loss* (lower is better), it returns ``1 - metric_value``.
    Suitable for metrics that produce categorical labels like 'pass'/'fail'.

    Args:
        metric: Which binary classification metric to use.

    Example:
        >>> loss = BinaryMetricLoss(metric="accuracy")
        >>> loss(["pass", "fail", "pass"], ["pass", "pass", "pass"])
        0.333...
    """

    def __init__(self, metric: Literal["accuracy", "f1_score"] = "accuracy"):
        self.metric = metric

    def __call__(self, predicted: List, actual: List) -> float:
        if len(predicted) != len(actual):
            raise ValueError(
                f"Length mismatch: predicted has {len(predicted)} items, "
                f"actual has {len(actual)}"
            )
        if len(predicted) == 0:
            return 0.0

        if self.metric == "accuracy":
            return 1.0 - self._accuracy(predicted, actual)
        elif self.metric == "f1_score":
            return 1.0 - self._f1_score(predicted, actual)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def _accuracy(self, predicted: List, actual: List) -> float:
        """Compute exact-match accuracy."""
        correct = sum(1 for p, a in zip(predicted, actual) if str(p) == str(a))
        return correct / len(predicted)

    def _f1_score(self, predicted: List, actual: List) -> float:
        """Compute binary F1 score (positive class is the first unique value)."""
        if not predicted:
            return 0.0

        # Determine positive class
        unique_vals = sorted(set(str(v) for v in actual))
        if len(unique_vals) < 2:
            # All same class — accuracy-based fallback
            return self._accuracy(predicted, actual)

        positive = unique_vals[0]
        tp = sum(1 for p, a in zip(predicted, actual) if str(p) == positive and str(a) == positive)
        fp = sum(1 for p, a in zip(predicted, actual) if str(p) == positive and str(a) != positive)
        fn = sum(1 for p, a in zip(predicted, actual) if str(p) != positive and str(a) == positive)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def __repr__(self) -> str:
        return f"BinaryMetricLoss(metric='{self.metric}')"
