import time
import numpy as np
import matplotlib.pyplot as plt
from randomized_svd import randomized_svd


def make_rating_dataset(
    m: int = 800,
    n: int = 500,
    true_rank: int = 8,
    obs_frac: float = 0.10,
    test_frac: float = 0.10,
    noise_std: float = 0.50,
    seed: int = 42,
) -> dict:
    """
    Генерирует синтетическую матрицу рейтингов (1..5) с малоранговой структурой.
    Возвращает истинную матрицу, зашумлённые наблюдения и маски train/test.
    """
    rng = np.random.default_rng(seed)

    # Формируем ортонормированные факторы пользователей и объектов
    U, _ = np.linalg.qr(rng.standard_normal((m, true_rank)), mode="reduced")
    V, _ = np.linalg.qr(rng.standard_normal((n, true_rank)), mode="reduced")

    # Спектр с плавным убыванием, нормированный под реалистичный разброс оценок
    raw_s = np.linspace(1.0, 0.35, true_rank)
    signal = (U * raw_s) @ V.T
    signal = signal * (0.85 / np.std(signal))

    R_true = np.clip(3.5 + signal, 1.0, 5.0)
    R_noisy = np.clip(R_true + rng.normal(0.0, noise_std, size=(m, n)), 1.0, 5.0)

    # Разбиение ячеек: train (видим), test (скрыты для оценки качества), остальные пустые
    probs = rng.random((m, n))
    train_mask = probs < obs_frac
    test_mask = (probs >= obs_frac) & (probs < obs_frac + test_frac)

    return {
        "R_true": R_true,
        "R_obs": np.where(train_mask, R_noisy, 0.0),
        "train_mask": train_mask,
        "test_mask": test_mask,
        "true_rank": true_rank,
    }


def rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    diff = pred[mask] - target[mask]
    return float(np.sqrt(np.mean(diff ** 2)))


def soft_impute(
    R_obs: np.ndarray,
    train_mask: np.ndarray,
    R_true: np.ndarray,
    test_mask: np.ndarray,
    lam: float = 4.0,
    max_iter: int = 40,
    tol: float = 1e-4,
    solver: str = "rsvd",
    k_max: int = 30,
    n_power_iter: int = 2,
    seed: int = 42,
) -> dict:
    """
    Итеративный Soft-Impute (при lam=0 вырождается в Hard-Impute / Эккарт — Янг).
    """
    global_mean = float(np.mean(R_obs[train_mask]))
    X_centered = np.where(train_mask, R_obs - global_mean, 0.0)
    Z = np.zeros_like(X_centered)

    train_hist, test_hist, rank_hist = [], [], []
    t0 = time.perf_counter()

    for it in range(max_iter):
        # Шаг 1: подставляем известные рейтинги, пропуски берём из прошлого приближения
        M = np.where(train_mask, X_centered, Z)

        # Шаг 2: SVD (полное или рандомизированное)
        if solver == "exact":
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
        elif solver == "rsvd":
            U, S, Vt = randomized_svd(
                M,
                k=k_max,
                oversampling=10,
                n_power_iter=n_power_iter,
                seed=seed + it,
            )
        else:
            raise ValueError(f"Неизвестный солвер: {solver}")

        # Шаг 3: мягкое пороговое сжатие сингулярных чисел (soft-thresholding)
        S_shrunk = np.maximum(S - lam, 0.0)
        eff_rank = int(np.sum(S_shrunk > 1e-12))
        Z_new = (U[:, :eff_rank] * S_shrunk[:eff_rank]) @ Vt[:eff_rank, :]

        # Метрики качества в исходной шкале рейтингов
        pred = np.clip(Z_new + global_mean, 1.0, 5.0)
        train_hist.append(rmse(pred, R_obs, train_mask))
        test_hist.append(rmse(pred, R_true, test_mask))
        rank_hist.append(eff_rank)

        rel_change = np.linalg.norm(Z_new - Z, "fro") / (np.linalg.norm(Z, "fro") + 1e-12)
        Z = Z_new
        if rel_change < tol:
            break

    elapsed = time.perf_counter() - t0
    return {
        "pred": np.clip(Z + global_mean, 1.0, 5.0),
        "train_rmse": train_hist,
        "test_rmse": test_hist,
        "eff_rank": rank_hist,
        "time_sec": elapsed,
        "iters": len(test_hist),
    }


def plot_results(res_exact: dict, res_rsvd: dict, res_hard: dict, baseline_rmse: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Левый график: сходимость Test RMSE по итерациям
    ax = axes[0]
    ax.plot(res_exact["test_rmse"], label="Soft-Impute (Exact SVD)", lw=2.5)
    ax.plot(res_rsvd["test_rmse"], "--", label="Soft-Impute (Randomized SVD)", lw=2.0)
    ax.plot(res_hard["test_rmse"], ":", label="Hard-Impute (rSVD, lam=0, k=20)", lw=2.0)
    ax.axhline(baseline_rmse, color="gray", ls="-.", label=f"Baseline (mean) = {baseline_rmse:.3f}")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Test RMSE (скрытые рейтинги)")
    ax.set_title("Восстановление матрицы (90% пропусков)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Правый график: время работы
    ax = axes[1]
    labels = ["Exact SVD\n(Soft-Impute)", "Randomized SVD\n(Soft-Impute)"]
    times = [res_exact["time_sec"], res_rsvd["time_sec"]]
    bars = ax.bar(labels, times, color=["#4C72B0", "#55A868"], width=0.5)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, t, f"{t:.2f} с", ha="center", va="bottom")
    speedup = res_exact["time_sec"] / res_rsvd["time_sec"]
    ax.set_ylabel("Время работы (секунды)")
    ax.set_title(f"Ускорение Randomized SVD: {speedup:.1f}x")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("matrix_completion_results.png", dpi=150)
    print("График сохранён в matrix_completion_results.png")


if __name__ == "__main__":
    data = make_rating_dataset(m=800, n=500, true_rank=8, obs_frac=0.20, test_frac=0.10)
    R_true, R_obs = data["R_true"], data["R_obs"]
    train_mask, test_mask = data["train_mask"], data["test_mask"]

    # Простой бейзлайн: всем пропускам ставим среднюю оценку
    mean_pred = np.full_like(R_true, np.mean(R_obs[train_mask]))
    base_rmse = rmse(mean_pred, R_true, test_mask)

    # Прогрев BLAS перед замером времени
    _ = np.linalg.svd(np.random.default_rng(0).standard_normal((50, 50)), full_matrices=False)

    res_exact = soft_impute(R_obs, train_mask, R_true, test_mask, lam=12.0, solver="exact")
    res_rsvd = soft_impute(R_obs, train_mask, R_true, test_mask, lam=12.0, solver="rsvd", k_max=20)
    res_hard = soft_impute(R_obs, train_mask, R_true, test_mask, lam=0.0, solver="rsvd", k_max=20)

    print(f"Baseline (среднее)    | Test RMSE: {base_rmse:.4f}")
    for name, res in [
        ("Soft-Impute (Exact)", res_exact),
        ("Soft-Impute (rSVD) ", res_rsvd),
        ("Hard-Impute (lam=0)", res_hard),
    ]:
        print(
            f"{name}   | Test RMSE: {res['test_rmse'][-1]:.4f} | "
            f"Train RMSE: {res['train_rmse'][-1]:.4f} | "
            f"Эфф. ранг: {res['eff_rank'][-1]:2d} | "
            f"Итераций: {res['iters']:2d} | "
            f"Время: {res['time_sec']:.2f} с"
        )

    speedup = res_exact["time_sec"] / res_rsvd["time_sec"]
    print(f"\nУскорение rSVD относительно Exact SVD: {speedup:.2f}x")

    plot_results(res_exact, res_rsvd, res_hard, base_rmse)