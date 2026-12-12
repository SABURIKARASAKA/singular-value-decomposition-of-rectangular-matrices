"""Двухдиагонализация отражениями Хаусхолдера и компактное SVD."""

from __future__ import annotations

import numpy as np


def _reflector(x: np.ndarray) -> np.ndarray | None:
    scale = np.max(np.abs(x))
    if scale == 0 or not np.any(x[1:]):
        return None
    v = x / scale
    v[0] += np.copysign(np.linalg.norm(v), v[0])
    return v / np.linalg.norm(v)


def bidiagonalize(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает компактные Q, B, Pᵀ, где A = QBPᵀ с точностью округления.

    При m ≥ n B верхняя двухдиагональная, при m < n B нижняя.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError("Ожидается непустая вещественная матрица с конечными элементами")
    m, n = a.shape
    if m < n:
        q, b, pt = bidiagonalize(a.T)
        return pt.T, b.T, q.T

    b = a.copy()
    right = np.eye(n)
    left = []
    for j in range(n):
        v = _reflector(b[j:, j])
        left.append(v)
        if v is not None:
            block = b[j:, j:]
            block -= 2 * np.outer(v, v @ block)
        b[j + 1 :, j] = 0.0

        if j + 2 < n:
            w = _reflector(b[j, j + 1 :])
            if w is not None:
                block = b[j:, j + 1 :]
                block -= 2 * np.outer(block @ w, w)
                p_block = right[:, j + 1 :]
                p_block -= 2 * np.outer(p_block @ w, w)
            b[j, j + 2 :] = 0.0

    # Q = H₀ H₁ … Hₙ₋₁ E: применяем отражения к E в обратном порядке.
    q = np.eye(m, n)
    for j in range(n - 1, -1, -1):
        v = left[j]
        if v is not None:
            block = q[j:, j:]
            block -= 2 * np.outer(v, v @ block)
    return q, b[:n, :].copy(), right.T


def householder_svd(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Двухдиагонализация проекта и библиотечное SVD компактного блока."""
    q, b, pt = bidiagonalize(a)
    u, s, vt = np.linalg.svd(b, full_matrices=False)
    return q @ u, s, vt @ pt
