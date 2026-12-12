"""Эксперименты: python course_experiments.py --out results."""

import argparse
import csv
import os
from pathlib import Path
import time

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "4"
os.environ["MKL_DYNAMIC"] = "FALSE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from householder_svd import bidiagonalize, householder_svd
from jacobi_svd import jacobi_svd
from matrix_completion import make_rating_dataset, rmse, soft_impute
from matrix_generations import make_hilbert, make_ill_conditioned, make_low_rank_noisy, make_prescribed_svd
from randomized_svd import randomized_svd


SOLVERS = {"Якоби": jacobi_svd, "Хаусхолдер + NumPy": householder_svd, "NumPy": np.linalg.svd}
COLORS = ("#1F5E89", "#A74C2C", "#37806B", "#595959")
MARKERS = ("o", "s", "^", "D")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "axes.grid": True, "grid.alpha": 0.22,
                     "legend.frameon": False})


def exact(a):
    return np.linalg.svd(a, full_matrices=False)


def approx(a, k, q=2):
    return randomized_svd(a, k=k, oversampling=10, n_power_iter=q, seed=42)


def error(a, factors):
    u, s, vt = factors
    return np.linalg.norm(a - (u * s) @ vt, "fro") / np.linalg.norm(a, "fro")


def median_ms(fn, repeats=5):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(1000 * (time.perf_counter() - start))
    return float(np.median(samples))


def write_rows(dest, name, rows):
    with (dest / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(dest, name, fig):
    fig.tight_layout(pad=0.8, w_pad=1.5)
    fig.savefig(dest / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def line(ax, x, y, label, index, **kwargs):
    ax.plot(x, y, label=label, color=COLORS[index], marker=MARKERS[index],
            linewidth=1.6, markersize=4.5, **kwargs)


def base_checks(dest):
    rng = np.random.default_rng(42)
    rows = []
    cases = {
        "Вытянутая": rng.standard_normal((60, 20)),
        "Широкая": rng.standard_normal((20, 60)),
        "Плохо обусловленная": make_ill_conditioned(48, 16)[0],
        "Гильберт": make_hilbert(32, 16),
    }
    for name, a in cases.items():
        s_ref = exact(a)[1]
        for label, fn in (("Якоби", jacobi_svd), ("Хаусхолдер + NumPy", householder_svd)):
            u, s, vt = fn(a)
            eye = np.eye(len(s))
            rows.append(dict(case=name, m=a.shape[0], n=a.shape[1], method=label,
                             reconstruction=error(a, (u, s, vt)),
                             spectrum_max_scaled=np.max(abs(s - s_ref)) / s_ref[0],
                             orth_u=np.linalg.norm(u.T @ u - eye, "fro"),
                             orth_v=np.linalg.norm(vt @ vt.T - eye, "fro")))
        q, b, pt = bidiagonalize(a)
        i, j = np.indices(b.shape)
        direction = 1 if a.shape[0] >= a.shape[1] else -1
        assert not np.any(b[(i != j) & (j - i != direction)])
        assert np.linalg.norm(a - q @ b @ pt, "fro") / np.linalg.norm(a, "fro") < 1e-12
    write_rows(dest, "deterministic", rows)

    tall = make_low_rank_noisy(2000, 100, rank=15, noise_level=1e-2)[0]
    ill = make_ill_conditioned(500, 200)[0]
    cases = ((tall, 15, 2), (tall.T, 15, 2), (ill, 20, 0), (ill, 20, 2))
    rows = []
    for a, k, q in cases:
        ref = exact(a)[1]
        u, s, vt = approx(a, k, q)
        rows.append(dict(m=a.shape[0], n=a.shape[1], k=k, q=q,
                         error=error(a, (u, s, vt)), optimal=np.linalg.norm(ref[k:]) / np.linalg.norm(a, "fro"),
                         spectrum_relative=np.max(abs(s - ref[:k]) / ref[:k])))
    write_rows(dest, "rsvd_checks", rows)


def hilbert_study(dest):
    rows = []
    ns = [4, 8, 12, 16, 20, 24, 32]
    for n in ns:
        a = make_hilbert(2 * n, n)
        # Эталон для математической матрицы 1/(i+j+1), до округления в float64.
        with mp.workdps(80):
            high_precision = mp.matrix(2 * n, n)
            for i in range(2 * n):
                for j in range(n):
                    high_precision[i, j] = mp.mpf(1) / (i + j + 1)
            ref = np.array([float(value) for value in mp.svd(high_precision, compute_uv=False)])
        stable_part = ref >= 1e-12 * ref[0]
        for label, solver in SOLVERS.items():
            u, s, vt = exact(a) if solver is np.linalg.svd else solver(a)
            rel = np.abs(s - ref) / ref
            rows.append(dict(n=n, method=label, reconstruction=error(a, (u, s, vt)),
                             stable_count=int(stable_part.sum()), orth_u=np.linalg.norm(u.T @ u - np.eye(n), "fro"),
                             orth_v=np.linalg.norm(vt @ vt.T - np.eye(n), "fro"),
                             rel_resolved=np.max(rel[stable_part]), rel_full=np.max(rel),
                             sigma_min_reference=ref[-1], sigma_min=s[-1]))
    write_rows(dest, "hilbert", rows)

    charts = {
        "hilbert_orth": (("orth_u", "Левые векторы", "‖UᵀU − I‖ (норма Фробениуса)"),
                         ("orth_v", "Правые векторы", "‖VᵀV − I‖ (норма Фробениуса)")),
        "hilbert_accuracy": (("rel_resolved", "Числа ≥ 10⁻¹² σ₁", "Макс. относительная ошибка"),
                             ("rel_full", "Весь спектр", "Макс. относительная ошибка")),
    }
    for filename, panels in charts.items():
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
        for ax, (key, title, ylabel) in zip(axes, panels):
            for i, method in enumerate(SOLVERS):
                subset = [row for row in rows if row["method"] == method]
                line(ax, ns, [row[key] for row in subset], method, i)
            ax.set(title=title, xlabel="Ширина n при m = 2n", ylabel=ylabel, yscale="log", xticks=ns)
        axes[0].legend(fontsize=8, loc="best")
        save(dest, filename, fig)


def scale_study(dest):
    sizes = [200, 400, 600, 800, 1000, 1200]
    rows = []
    for n in sizes:
        a = np.random.default_rng(42).standard_normal((2*n, n))
        te = median_ms(lambda: exact(a))
        tr = median_ms(lambda: approx(a, 20))
        s = exact(a)[1]
        rows.append(dict(m=2*n, n=n, k=20, exact_ms=te, randomized_ms=tr,
                         speedup=te/tr, error=error(a, approx(a, 20)),
                         optimal=np.linalg.norm(s[20:]) / np.linalg.norm(a, "fro")))
    write_rows(dest, "size", rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for i, (key, label) in enumerate((("exact_ms", "NumPy SVD"), ("randomized_ms", "rSVD (q = 2)"))):
        line(axes[0], sizes, [r[key] for r in rows], label, i)
    for i, (key, label) in enumerate((("optimal", "Теоретический минимум"), ("error", "rSVD (q = 2)"))):
        line(axes[1], sizes, [r[key] for r in rows], label, i)
    for ax, ylabel in zip(axes, ("Медиана времени, мс", "Относительная ошибка Фробениуса")):
        ax.set(xlabel="Ширина n при m = 2n", ylabel=ylabel)
        ax.legend(fontsize=8)
    axes[0].set_yscale("log")
    save(dest, "rsvd_size", fig)

    a = np.random.default_rng(42).standard_normal((1200, 800))
    ks = [5, 15, 30, 60, 120, 200, 320]
    te = median_ms(lambda: exact(a))
    rows = [dict(k=k, exact_ms=te, q0_ms=median_ms(lambda: approx(a, k, 0)),
                 q2_ms=median_ms(lambda: approx(a, k, 2))) for k in ks]
    write_rows(dest, "rank_time", rows)
    fig, ax = plt.subplots(figsize=(7.1, 3.5))
    ax.axhline(te, color=COLORS[3], linestyle="--", label="NumPy SVD")
    for i, (key, label) in enumerate((("q0_ms", "rSVD (q = 0)"), ("q2_ms", "rSVD (q = 2)"))):
        line(ax, ks, [r[key] for r in rows], label, i)
    ax.set(xlabel="Целевой ранг k", ylabel="Медиана времени, мс", yscale="log")
    ax.legend(fontsize=9)
    save(dest, "rsvd_rank_time", fig)

    ks = [5, 10, 20, 35, 50, 75, 100]
    polynomial = make_prescribed_svd(500, 300, 1 / np.arange(1, 301, dtype=float))
    geometric = make_ill_conditioned(500, 300)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, (case, (a, s)) in zip(axes, (("1/i", polynomial), ("κ = 10¹⁰", geometric))):
        subset = [dict(case=case, k=k, optimal=np.linalg.norm(s[k:]) / np.linalg.norm(a, "fro"),
                       **{f"q{q}": error(a, approx(a, k, q)) for q in (0, 1, 2)}) for k in ks]
        rows.extend(subset)
        for i, (key, label) in enumerate((("q0", "q = 0"), ("q1", "q = 1"), ("q2", "q = 2"))):
            line(ax, ks, [r[key] for r in subset], label, i)
        ax.plot(ks, [r["optimal"] for r in subset], color="#222222", linestyle="--", label="Минимум")
        ax.set(xlabel="Целевой ранг k", ylabel="Относительная ошибка Фробениуса",
               title=("Медленный спад σᵢ = 1/i" if case == "1/i" else "Геометрический спад, κ = 10¹⁰"),
               yscale="log")
    axes[0].legend(fontsize=8)
    save(dest, "rsvd_rank_error", fig)
    write_rows(dest, "rank_error", rows)


def completion_study(dest):
    data = make_rating_dataset(m=800, n=500, true_rank=8, obs_frac=0.20, test_frac=0.10)
    obs, train, truth, test = (data[key] for key in ("R_obs", "train_mask", "R_true", "test_mask"))
    baseline = np.full_like(truth, np.mean(obs[train]))
    rows = [dict(method="Среднее", train_rmse=rmse(baseline, obs, train),
                 test_rmse=rmse(baseline, truth, test), rank="", iters=0, seconds="",
                 train_cells=int(train.sum()), test_cells=int(test.sum()))]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    history = []
    for i, (method, lam, solver) in enumerate((("Soft-Impute, NumPy", 12.0, "exact"),
                                               ("Soft-Impute, rSVD", 12.0, "rsvd"),
                                               ("Hard-Impute, rSVD", 0.0, "rsvd"))):
        config = dict(lam=lam, solver=solver, k_max=20)
        soft_impute(obs, train, truth, test, max_iter=1, **config)
        runs = [soft_impute(obs, train, truth, test, **config) for _ in range(3)]
        res = runs[-1]
        rows.append(dict(method=method, train_rmse=res["train_rmse"][-1], test_rmse=res["test_rmse"][-1],
                         rank=res["eff_rank"][-1], iters=res["iters"],
                         seconds=np.median([r["time_sec"] for r in runs]),
                         train_cells=int(train.sum()), test_cells=int(test.sum())))
        for j, (train_rmse, test_rmse, rank) in enumerate(
            zip(res["train_rmse"], res["test_rmse"], res["eff_rank"]), 1
        ):
            history.append(dict(method=method, iter=j, train_rmse=train_rmse, test_rmse=test_rmse, rank=rank))
        ax.plot(range(1, 1 + res["iters"]), res["test_rmse"], color=COLORS[i], lw=1.8,
                linestyle=("-", "--", ":")[i], label=method)
    ax.axhline(rows[0]["test_rmse"], color=COLORS[3], ls="-.", lw=1.3, label="Средний рейтинг")
    ax.set(xlabel="Итерация", ylabel="RMSE на скрытых рейтингах")
    ax.legend(fontsize=8)
    save(dest, "completion", fig)
    write_rows(dest, "completion", rows)
    write_rows(dest, "completion_history", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for study in (base_checks, hilbert_study, scale_study, completion_study):
        print(study.__name__, flush=True)
        study(args.out)


if __name__ == "__main__":
    main()
