import time
import numpy as np
from matrix_generations import (
    make_hilbert,
    make_ill_conditioned,
    make_low_rank_noisy,
)
from randomized_svd import randomized_svd


def check_solver(name: str, A: np.ndarray, k: int, q: int = 2) -> None:
    t0 = time.perf_counter()
    U_r, S_r, Vt_r = randomized_svd(A, k=k, oversampling=10, n_power_iter=q)
    t_rsvd = time.perf_counter() - t0

    t0 = time.perf_counter()
    U_ref, S_ref, Vt_ref = np.linalg.svd(A, full_matrices=False)
    t_np = time.perf_counter() - t0

    # Ошибка восстановления vs идеальный теоретический предел (Эккарт — Янг — Мирский)
    A_approx = (U_r * S_r) @ Vt_r
    norm_A = np.linalg.norm(A, "fro")
    err_rsvd = np.linalg.norm(A - A_approx, "fro") / norm_A
    err_opt = np.linalg.norm(S_ref[k:]) / norm_A

    # Потеря ортогональности и ошибка по старшим сингулярным числам
    orth_U = np.linalg.norm(U_r.T @ U_r - np.eye(k), "fro")
    orth_V = np.linalg.norm(Vt_r @ Vt_r.T - np.eye(k), "fro")
    rel_s_err = np.max(np.abs(S_r - S_ref[:k]) / np.maximum(S_ref[:k], 1e-15))

    print(f"=== {name} {A.shape}, k={k}, q={q} ===")
    print(f"  Время: rSVD={t_rsvd*1000:.1f} мс | np.svd={t_np*1000:.1f} мс")
    print(f"  Отн. ошибка ||A - A_k||_F: rSVD={err_rsvd:.3e} | оптимум={err_opt:.3e}")
    print(f"  Макс. отн. ошибка сингулярных чисел: {rel_s_err:.3e}")
    print(f"  Потеря ортогональности: U={orth_U:.2e}, V={orth_V:.2e}\n")


if __name__ == "__main__":
    # 1. Вытянутая матрица (m >> n) с эффективным рангом 15
    A_tall, _ = make_low_rank_noisy(m=2000, n=100, rank=15, noise_level=1e-2)
    check_solver("Tall low-rank + noise", A_tall, k=15, q=2)

    # 2. Широкая матрица (m << n)
    A_wide, _ = make_low_rank_noisy(m=100, n=2000, rank=15, noise_level=1e-2)
    check_solver("Wide low-rank + noise", A_wide, k=15, q=2)

    # 3. Плохо обусловленная (cond = 1e10) — проверь разницу между q=0 и q=2
    A_ill, _ = make_ill_conditioned(m=500, n=200, cond=1e10)
    check_solver("Ill-conditioned (q=0)", A_ill, k=20, q=0)
    check_solver("Ill-conditioned (q=2)", A_ill, k=20, q=2)

    # 4. Матрица Гильберта (быстрое экспоненциальное убывание спектра)
    A_hilb = make_hilbert(m=200, n=100)
    check_solver("Hilbert", A_hilb, k=12, q=2)