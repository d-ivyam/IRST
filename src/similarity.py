"""Image similarity for the near-duplicate diagnostic (not used by the detector).

Images are downsampled to 64x64 grayscale for this computation only; masks
are never resized.
"""

import cv2
import numpy as np


THUMB = 64


def thumbnail_vector(image: np.ndarray, size: int = THUMB) -> np.ndarray:
    """Zero-mean, unit-norm vector of the size x size area-resampled image."""
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    v = small.astype(np.float64).ravel()
    v -= v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def ncc_matrix(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation between rows of two thumbnail-vector arrays."""
    return queries @ references.T


def nearest(similarity: np.ndarray, exclude_self: bool = False) -> tuple:
    """(index, value) of the most similar reference for each query row.

    With exclude_self the matrix must be square and the diagonal is ignored.
    """
    s = similarity.copy()
    if exclude_self:
        if s.shape[0] != s.shape[1]:
            raise ValueError("exclude_self needs a square matrix.")
        np.fill_diagonal(s, -np.inf)
    index = np.argmax(s, axis=1)
    return index, s[np.arange(len(s)), index]


def similarity_groups(similarity: np.ndarray, threshold: float) -> np.ndarray:
    """Group id per item: connected components of the graph that links items
    with similarity >= threshold (square matrix; the diagonal is ignored)."""
    n = similarity.shape[0]
    if similarity.shape != (n, n):
        raise ValueError("Expected a square similarity matrix.")
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows, cols = np.nonzero(np.triu(similarity >= threshold, k=1))
    for i, j in zip(rows, cols):
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)

    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return groups
