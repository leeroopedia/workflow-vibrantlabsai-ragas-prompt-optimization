"""Tests for loss functions."""

import pytest

from src.losses.functions import BinaryMetricLoss, MSELoss


class TestMSELoss:
    def test_perfect_prediction(self):
        loss = MSELoss()
        assert loss([1.0, 0.5], [1.0, 0.5]) == 0.0

    def test_imperfect_prediction(self):
        loss = MSELoss()
        result = loss([0.8, 0.6], [1.0, 0.5])
        assert abs(result - 0.025) < 1e-6

    def test_sum_reduction(self):
        loss = MSELoss(reduction="sum")
        result = loss([0.8, 0.6], [1.0, 0.5])
        assert abs(result - 0.05) < 1e-6

    def test_empty_lists(self):
        loss = MSELoss()
        assert loss([], []) == 0.0

    def test_length_mismatch(self):
        loss = MSELoss()
        with pytest.raises(ValueError, match="Length mismatch"):
            loss([1.0], [1.0, 2.0])


class TestBinaryMetricLoss:
    def test_perfect_accuracy(self):
        loss = BinaryMetricLoss(metric="accuracy")
        result = loss(["pass", "fail"], ["pass", "fail"])
        assert result == 0.0

    def test_imperfect_accuracy(self):
        loss = BinaryMetricLoss(metric="accuracy")
        result = loss(["pass", "fail", "pass"], ["pass", "pass", "pass"])
        assert abs(result - 1 / 3) < 1e-6

    def test_f1_score(self):
        loss = BinaryMetricLoss(metric="f1_score")
        result = loss(["pass", "pass", "fail"], ["pass", "fail", "fail"])
        assert 0.0 <= result <= 1.0

    def test_empty_lists(self):
        loss = BinaryMetricLoss()
        assert loss([], []) == 0.0

    def test_length_mismatch(self):
        loss = BinaryMetricLoss()
        with pytest.raises(ValueError, match="Length mismatch"):
            loss(["a"], ["a", "b"])
