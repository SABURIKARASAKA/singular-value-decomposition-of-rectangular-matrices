import numpy as np


def randomized_svd(
    A: np.ndarray,
    k: int,
    oversampling: int = 10,
    n_power_iter: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычисляет приближённое усечённое SVD ранга k: A ≈ U @ diag(S) @ Vt.

    Параметры:
        A: входная матрица (m, n)
        k: целевой ранг
        oversampling: запас p (обычно 5–10) для точности случайного подпространства
        n_power_iter: число степенных итераций q (критично при медленном убывании спектра)
    """
    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape
    if not (1 <= k <= min(m, n)):
        raise ValueError(f"k={k} должно быть в диапазоне [1, {min(m, n)}]")

    # Если матрица широкая (m << n), быстрее разложить A.T и развернуть результат обратно
    transposed = False
    if m < n:
        A = A.T
        m, n = n, m
        transposed = True

    l = min(k + oversampling, n)
    rng = np.random.default_rng(seed)

    # Стадия A: поиск ортонормированного базиса Q (m x l) для образа A
    Omega = rng.standard_normal((n, l))
    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")

    # Стабилизированные степенные итерации (Subspace Iteration)
    for _ in range(n_power_iter):
        Z = A.T @ Q
        Q_z, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Q_z
        Q, _ = np.linalg.qr(Y, mode="reduced")

    # Стадия B: проекция на малое подпространство и точное SVD маленькой матрицы B (l x n)
    B = Q.T @ A
    U_hat, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_hat

    U_k, S_k, Vt_k = U[:, :k], S[:k], Vt[:k, :]
    if transposed:
        return Vt_k.T, S_k, U_k.T
    return U_k, S_k, Vt_k