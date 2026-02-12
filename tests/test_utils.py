"""Tests for utility functions."""

import numpy as np
import pytest

from src.optimizers.utils import hamming_distance


class TestHammingDistance:
    def test_identical_vectors(self):
        vectors = np.array([[1, 0, 1], [1, 0, 1]])
        dist = hamming_distance(vectors)
        assert dist[0][1] == 0
        assert dist[1][0] == 0

    def test_opposite_vectors(self):
        vectors = np.array([[1, 0, 1], [0, 1, 0]])
        dist = hamming_distance(vectors)
        assert dist[0][1] == 3

    def test_symmetric(self):
        vectors = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0]])
        dist = hamming_distance(vectors)
        for i in range(3):
            for j in range(3):
                assert dist[i][j] == dist[j][i]

    def test_diagonal_zero(self):
        vectors = np.array([[1, 0], [0, 1], [1, 1]])
        dist = hamming_distance(vectors)
        for i in range(3):
            assert dist[i][i] == 0

    def test_invalid_dimension(self):
        with pytest.raises(ValueError, match="Expected 2D"):
            hamming_distance(np.array([1, 0, 1]))
