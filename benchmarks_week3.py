import time
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import numpy as np
import matplotlib.pyplot as plt
from matrix_generations import make_ill_conditioned, make_prescribed_svd
from randomized_svd import randomized_svd


def measure_median(fn, repeats: int = 5) -> float:
    """Прогрев + медиана времени работы (в миллисекундах)."""
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def benchmark_vs_size() -> None:
    """График 1: Время работы от размера матрицы (m = 2n, фиксированный ранг k=20)."""
    ns = [200, 400, 600, 800, 1000, 1200]
    k = 20
    t_exact, t_rsvd = [], []

    print("=== Бенчмарк 1: Время vs Размер (m = 2n, k = 20) ===")
    for n in ns:
        m = 2 * n
        A = np.random.default_rng(42).standard_normal((m, n))

        te = measure_median(lambda: np.linalg.svd(A, full_matrices=False), repeats=3)
        tr = measure_median(lambda: randomized_svd(A, k=k, oversampling=10, n_power_iter=2), repeats=3)
        t_exact.append(te)
        t_rsvd.append(tr)
        print(f"  {m:4d}x{n:<4d} | Exact: {te:7.1f} мс | rSVD: {tr:6.1f} мс | Ускорение: {te / tr:5.2f}x")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ns, t_exact, "o-", label="Exact SVD (LAPACK)", lw=2)
    axes[0].plot(ns, t_rsvd, "s-", label="Randomized SVD (k=20, q=2)", lw=2)
    axes[0].set_xlabel("Ширина матрицы n (при m = 2n)")
    axes[0].set_ylabel("Время (мс)")
    axes[0].set_title("Масштабируемость по размеру матрицы")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    speedups = [e / r for e, r in zip(t_exact, t_rsvd)]
    axes[1].plot(ns, speedups, "D-", color="#55A868", lw=2)
    axes[1].set_xlabel("Ширина матрицы n (при m = 2n)")
    axes[1].set_ylabel("Ускорение (раз)")
    axes[1].set_title("Относительное ускорение rSVD")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("bench_size.png", dpi=150)
    print("Сохранено: bench_size.png\n")


def benchmark_vs_rank() -> None:
    """График 2: Время работы от ранга k при фиксированном размере (1200 x 800)."""
    m, n = 1200, 800
    ks = [5, 15, 30, 60, 120, 200, 320]
    A = np.random.default_rng(42).standard_normal((m, n))

    t_exact_const = measure_median(lambda: np.linalg.svd(A, full_matrices=False), repeats=3)
    t_rsvd_q0, t_rsvd_q2 = [], []

    print(f"=== Бенчмарк 2: Время vs Ранг k ({m}x{n}) ===")
    for k in ks:
        t0 = measure_median(lambda: randomized_svd(A, k=k, oversampling=10, n_power_iter=0), repeats=3)
        t2 = measure_median(lambda: randomized_svd(A, k=k, oversampling=10, n_power_iter=2), repeats=3)
        t_rsvd_q0.append(t0)
        t_rsvd_q2.append(t2)
        print(f"  k={k:3d} | Exact: {t_exact_const:6.1f} мс | rSVD(q=0): {t0:6.1f} мс | rSVD(q=2): {t2:6.1f} мс")

    plt.figure(figsize=(7.5, 4.5))
    plt.axhline(t_exact_const, color="#4C72B0", ls="--", lw=2, label=f"Exact SVD ({t_exact_const:.0f} мс)")
    plt.plot(ks, t_rsvd_q0, "o-", label="Randomized SVD (q=0)", lw=2)
    plt.plot(ks, t_rsvd_q2, "s-", label="Randomized SVD (q=2)", lw=2)
    plt.xlabel("Целевой ранг k")
    plt.ylabel("Время (мс)")
    plt.title(f"Зависимость времени от ранга k (матрица {m}×{n})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bench_rank.png", dpi=150)
    print("Сохранено: bench_rank.png\n")


def benchmark_error_vs_rank() -> None:
    """График 3: Ошибка Фробениуса vs ранг k и сравнение с теоремой Эккарта — Янга."""
    m, n = 500, 300
    ks = [5, 10, 20, 35, 50, 75, 100]

    # Матрица 1: медленное полиномиальное убывание спектра (сложный случай для rSVD)
    s_poly = 1.0 / (np.arange(1, n + 1, dtype=np.float64) ** 1.0)
    A_poly, _ = make_prescribed_svd(m, n, s_poly, seed=42)

    # Матрица 2: плохо обусловленная с экспоненциальным убыванием (cond = 1e10)
    A_ill, s_ill = make_ill_conditioned(m, n, cond=1e10, seed=42)

    cases = [
        ("Медленное убывание (σ_i = 1/i)", A_poly, s_poly, False),
        ("Плохо обусловленная (cond = 1e10)", A_ill, s_ill, True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    print("=== Бенчмарк 3: Ошибка Фробениуса vs Ранг k ===")

    for ax, (title, A, s_true, log_y) in zip(axes, cases):
        norm_A = np.linalg.norm(A, "fro")
        err_opt = [np.linalg.norm(s_true[k:]) / norm_A for k in ks]

        ax.plot(ks, err_opt, "k-", lw=2.5, label="Теор. оптимум (Эккарт — Янг)")
        for q, style in [(0, "o--"), (1, "s-."), (2, "^:")]:
            errs = []
            for k in ks:
                U, S, Vt = randomized_svd(A, k=k, oversampling=10, n_power_iter=q, seed=42)
                err = np.linalg.norm(A - (U * S) @ Vt, "fro") / norm_A
                errs.append(err)
            ax.plot(ks, errs, style, lw=1.8, label=f"rSVD (q={q})")
            if k == ks[-1]:
                print(f"  {title} | q={q} | k={ks[-1]}: rSVD={errs[-1]:.3e}, оптимум={err_opt[-1]:.3e}")

        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Ранг приближения k")
        ax.set_ylabel("Отн. ошибка ||A - A_k||_F / ||A||_F")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig("bench_error_vs_rank.png", dpi=150)
    print("Сохранено: bench_error_vs_rank.png")


if __name__ == "__main__":
    benchmark_vs_size()
    benchmark_vs_rank()
    benchmark_error_vs_rank()