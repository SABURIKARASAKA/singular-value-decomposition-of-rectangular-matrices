import numpy as np


def _random_orthonormal(m: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Генерирует случайную матрицу с ортонормированными столбцами (m x k, m >= k)."""
    G = rng.standard_normal((m, k))
    Q, R = np.linalg.qr(G, mode="reduced")
    # Коррекция знаков диагонали R для равномерного распределения (мера Хаара)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def make_prescribed_svd(
    m: int,
    n: int,
    singular_values: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Собирает матрицу A (m x n) с точно заданными сингулярными числами."""
    r = min(m, n)
    s = np.asarray(singular_values, dtype=np.float64)
    if s.shape != (r,):
        raise ValueError(f"Ожидалось {r} сингулярных чисел, получено {s.shape}")

    rng = np.random.default_rng(seed)
    U = _random_orthonormal(m, r, rng)
    V = _random_orthonormal(n, r, rng)
    A = (U * s) @ V.T
    return A, s


def make_ill_conditioned(
    m: int,
    n: int,
    cond: float = 1e10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Плохо обусловленная матрица с геометрическим убыванием спектра от 1 до 1/cond."""
    r = min(m, n)
    s = np.geomspace(1.0, 1.0 / cond, num=r)
    return make_prescribed_svd(m, n, s, seed=seed)


def make_low_rank_noisy(
    m: int,
    n: int,
    rank: int,
    noise_level: float = 1e-3,
    decay: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Вытянутая (m >> n) или широкая (m << n) матрица с эффективным рангом rank + шум.
    Основной полигон для Randomized SVD и экспериментов по Эккарту — Янгу — Мирскому.
    """
    r = min(m, n)
    if rank > r:
        raise ValueError(f"rank={rank} не может превышать min(m, n)={r}")

    rng = np.random.default_rng(seed)
    s_signal = np.zeros(r, dtype=np.float64)
    s_signal[:rank] = decay ** np.arange(rank)

    A_clean, _ = make_prescribed_svd(m, n, s_signal, seed=seed)
    noise = rng.standard_normal((m, n))
    noise = noise * (noise_level * np.linalg.norm(A_clean, "fro") / np.linalg.norm(noise, "fro"))
    return A_clean + noise, s_signal


def make_hilbert(m: int, n: int) -> np.ndarray:
    """Прямоугольная матрица Гильберта H[i, j] = 1 / (i + j + 1) — экстремальная обусловленность."""
    i = np.arange(m, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    return 1.0 / (i + j + 1.0)