"""Utility functions for optimizer internals."""

import numpy as np


def hamming_distance(vectors: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances between binary vectors.

    The Hamming distance between two binary vectors is the number of
    positions where the corresponding values differ. This is used by
    the genetic optimizer to find dissimilar candidates for crossover.

    Args:
        vectors: 2D numpy array of shape (n_vectors, n_dimensions).
            Each row is a binary vector.

    Returns:
        Symmetric distance matrix of shape (n_vectors, n_vectors).

    Raises:
        ValueError: If vectors have inconsistent dimensions.

    Example:
        >>> import numpy as np
        >>> vectors = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0]])
        >>> hamming_distance(vectors)
        array([[0, 1, 2],
               [1, 0, 3],
               [2, 3, 0]])
    """
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D array, got {vectors.ndim}D")

    n = vectors.shape[0]
    dist = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            d = int(np.sum(vectors[i] != vectors[j]))
            dist[i][j] = d
            dist[j][i] = d

    return dist
