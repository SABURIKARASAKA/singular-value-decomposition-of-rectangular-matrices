"""Учебная реализация компактного SVD односторонними вращениями Якоби."""

import numpy as np


def _column_norm(x: np.ndarray) -> float:
    scale = np.max(np.abs(x))
    return float(scale * np.linalg.norm(x / scale)) if scale else 0.0


def jacobi_svd(
    a: np.ndarray, *, tol: float = 1e-14, max_sweeps: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает U, s, Vt форм m×r, r, r×n, где r=min(m,n)."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError("Ожидается непустая вещественная матрица с конечными элементами")
    if not 0 < tol < 1 or max_sweeps < 1:
        raise ValueError("Нужны 0 < tol < 1 и max_sweeps >= 1")
    if a.shape[0] < a.shape[1]:
        u, s, vt = jacobi_svd(a.T, tol=tol, max_sweeps=max_sweeps)
        return vt.T, s, u.T

    m, n = a.shape
    scale = np.max(np.abs(a))
    if scale == 0:
        return np.eye(m, n), np.zeros(n), np.eye(n)
    b = np.array(a / scale, order="F")
    v = np.eye(n, order="F")

    for _ in range(max_sweeps):
        rotated = False
        # Отсекаем только нулевые и практически непредставимые направления.
        for i in range(n - 1):
            ai = _column_norm(b[:, i])
            if ai < np.finfo(float).tiny:
                continue
            for j in range(i + 1, n):
                aj = _column_norm(b[:, j])
                if aj < np.finfo(float).tiny:
                    continue
                rho = np.clip((b[:, i] / ai) @ (b[:, j] / aj), -1.0, 1.0)
                if abs(rho) <= tol:
                    continue
                norm_scale = max(ai, aj)
                x, y = ai / norm_scale, aj / norm_scale
                gap = (y - x) * (y + x)
                twice_cross = 2 * rho * x * y
                if twice_cross == 0:
                    continue
                t = np.copysign(1.0, gap) * twice_cross / (
                    abs(gap) + np.hypot(gap, twice_cross)
                )
                c = 1.0 / np.hypot(1.0, t)
                s = c * t
                for factor in (b, v):
                    left = factor[:, i].copy()
                    right = factor[:, j].copy()
                    factor[:, i] = c * left - s * right
                    factor[:, j] = s * left + c * right
                ai = _column_norm(b[:, i])
                if ai < np.finfo(float).tiny:
                    rotated = True
                    break
                rotated = True
        if not rotated:
            break
    else:
        raise np.linalg.LinAlgError("Вращения Якоби не сошлись за заданное число проходов")

    values = np.array([_column_norm(b[:, j]) for j in range(n)])
    order = np.argsort(-values, kind="stable")
    values = values[order]
    keep = int(np.count_nonzero(values >= np.finfo(float).tiny))
    u = np.empty((m, n))
    u[:, :keep] = b[:, order[:keep]] / values[:keep]
    if keep < n:
        # Выбираем недостающие столбцы из ортогонального дополнения.
        q, _ = np.linalg.qr(u[:, :keep], mode="complete")
        u[:, keep:] = q[:, keep:n]
        values[keep:] = 0.0
    return u, values * scale, v[:, order].T
