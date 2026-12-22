import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy.stats import (
    friedmanchisquare,
    wilcoxon,
    spearmanr,
    ConstantInputWarning,
)

H_GRID = [1, 2, 3, 5, 10, 20, 50]
SCENARIOS = ["low", "high"]
WM_SEEDS = [0, 1, 2]
N_BOOT = 1000

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

closed = pd.read_csv("results/closed_loop_metrics.csv")
mse = pd.read_csv("results/prediction_mse_summary.csv")

closed["crashed"] = closed["crashed"].astype(int)
cem = closed[closed["policy"] == "cem"].copy()
rnd = closed[closed["policy"] == "random"].copy()


def bootstrap_ci(values, n_boot=N_BOOT, ci=95, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    v = np.asarray(values, dtype=float)
    n = len(v)

    if n == 0:
        return np.nan, np.nan

    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(v, size=n, replace=True).mean()
    low = np.percentile(means, (100 - ci) / 2)
    high = np.percentile(means, 100 - (100 - ci) / 2)
    return float(low), float(high)


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) == 0 or len(y) == 0:
        return np.nan

    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    n = len(x) * len(y)
    return float((gt - lt) / n)


table_per_wm_seed = (
    cem.groupby(["scenario", "wm_seed", "H"])
    .agg(
        n=("crashed", "size"),
        crash_rate=("crashed", "mean"),
        length_mean=("length", "mean"),
        reward_mean=("cumulative_reward", "mean"),
        reward_std=("cumulative_reward", "std"),
        jerk_mean=("jerk", "mean"),
        jerk_std=("jerk", "std"),
        time_median=("time", "median"),
    )
    .reset_index()
)
table_per_wm_seed.to_csv(
    "results/tables/table_closed_loop_per_wm_seed.csv", index=False
)

ci_rows = []
rng = np.random.default_rng(42)
for (scenario, h), g in cem.groupby(["scenario", "H"]):
    row = {"scenario": scenario, "H": h, "n": len(g)}

    for metric in ["crashed", "length", "cumulative_reward", "jerk"]:
        values = g[metric].values
        low, high = bootstrap_ci(values, rng=rng)

        row[f"{metric}_mean"] = float(np.mean(values))
        row[f"{metric}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        )
        row[f"{metric}_ci_low"] = low
        row[f"{metric}_ci_high"] = high

    ci_rows.append(row)

table_per_scenario_ci = pd.DataFrame(ci_rows).sort_values(["scenario", "H"])
table_per_scenario_ci.to_csv(
    "results/tables/table_closed_loop_per_scenario_CI.csv", index=False
)

table_random_baseline = (
    rnd.groupby("scenario")
    .agg(
        n=("crashed", "size"),
        crash_rate=("crashed", "mean"),
        reward_mean=("cumulative_reward", "mean"),
        reward_std=("cumulative_reward", "std"),
        jerk_mean=("jerk", "mean"),
        jerk_std=("jerk", "std"),
    )
    .reset_index()
)
table_random_baseline.to_csv("results/tables/table_random_baseline.csv", index=False)

friedman_rows = []
for scenario in SCENARIOS:
    for wm_seed in WM_SEEDS:
        sub = cem[(cem["scenario"] == scenario) & (cem["wm_seed"] == wm_seed)]
        for metric in ["crashed", "cumulative_reward", "jerk"]:
            pivot = sub.pivot(index="env_seed", columns="H", values=metric).dropna()
            if pivot.shape[0] < 3:
                friedman_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "metric": metric,
                        "chi2": np.nan,
                        "p": np.nan,
                        "message": "too few rows",
                    }
                )
                continue
            if np.all(pivot.values == pivot.values.flat[0]):
                friedman_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "metric": metric,
                        "chi2": 0.0,
                        "p": 1.0,
                        "message": "all values are equal",
                    }
                )
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConstantInputWarning)
                    chi2, p = friedmanchisquare(
                        *[pivot[h].values for h in pivot.columns]
                    )
                friedman_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "metric": metric,
                        "chi2": float(chi2),
                        "p": float(p),
                        "message": "",
                    }
                )
            except Exception as error:
                friedman_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "metric": metric,
                        "chi2": np.nan,
                        "p": np.nan,
                        "message": f"error: {error}",
                    }
                )
table_friedman = pd.DataFrame(friedman_rows)
table_friedman.to_csv("results/tables/table_friedman.csv", index=False)

wilcoxon_rows = []
for scenario in SCENARIOS:
    for wm_seed in WM_SEEDS:
        sub = cem[(cem["scenario"] == scenario) & (cem["wm_seed"] == wm_seed)]
        ref = sub[sub["H"] == 1][["env_seed", "crashed", "cumulative_reward", "jerk"]]
        for h in H_GRID[1:]:
            current = sub[sub["H"] == h][
                ["env_seed", "crashed", "cumulative_reward", "jerk"]
            ]
            merged = pd.merge(
                ref, current, on="env_seed", suffixes=("_ref", "_current")
            )
            for metric in ["crashed", "cumulative_reward", "jerk"]:
                a = merged[f"{metric}_current"].values
                b = merged[f"{metric}_ref"].values
                try:
                    if np.allclose(a, b):
                        stat, p = 0.0, 1.0
                    else:
                        stat, p = wilcoxon(a, b)
                except Exception as error:
                    stat, p = np.nan, np.nan
                d = cliffs_delta(a, b)
                wilcoxon_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "H": h,
                        "metric": metric,
                        "stat": float(stat),
                        "p": float(p),
                        "n_pairs": len(a),
                        "mean_diff": float(np.mean(a - b)) if len(a) else np.nan,
                        "cliffs_delta": d,
                    }
                )
table_wilcoxon = pd.DataFrame(wilcoxon_rows)
table_wilcoxon.to_csv("results/tables/table_wilcoxon_vs_H1.csv", index=False)

spearman_rows = []
for scenario in SCENARIOS:
    for wm_seed in WM_SEEDS:
        mse_sub = mse[
            (mse["scenario"] == scenario) & (mse["seed"] == wm_seed)
        ].set_index("H")
        closed_sub = cem[(cem["scenario"] == scenario) & (cem["wm_seed"] == wm_seed)]
        mse_per_h = mse_sub["mse_mean"].reindex(H_GRID)

        crash = closed_sub.groupby("H")["crashed"].mean().reindex(H_GRID)
        reward = closed_sub.groupby("H")["cumulative_reward"].mean().reindex(H_GRID)
        jerk = closed_sub.groupby("H")["jerk"].mean().reindex(H_GRID)

        for metric, series in [
            ("crash_rate", crash),
            ("cumulative_reward", reward),
            ("jerk", jerk),
        ]:
            mask = ~(mse_per_h.isna() | series.isna())
            x = mse_per_h[mask].values
            y = series[mask].values

            if len(x) < 3:
                spearman_rows.append(
                    {
                        "scenario": scenario,
                        "wm_seed": wm_seed,
                        "metric": metric,
                        "rho": np.nan,
                        "p": np.nan,
                        "n": len(x),
                    }
                )
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConstantInputWarning)
                rho, p = spearmanr(x, y)
            spearman_rows.append(
                {
                    "scenario": scenario,
                    "wm_seed": wm_seed,
                    "metric": metric,
                    "rho": float(rho),
                    "p": float(p),
                    "n": int(mask.sum()),
                }
            )
table_spearman = pd.DataFrame(spearman_rows)
table_spearman.to_csv(
    "results/tables/table_spearman_mse_vs_closed_loop.csv", index=False
)

pooled_spearman_rows = []
for scenario in SCENARIOS:
    mse_sub = mse[mse["scenario"] == scenario]
    closed_sub = cem[cem["scenario"] == scenario]
    mse_per_h = mse_sub.groupby("H")["mse_mean"].mean().reindex(H_GRID)
    for metric in ["crashed", "cumulative_reward", "jerk"]:
        series = closed_sub.groupby("H")[metric].mean().reindex(H_GRID)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConstantInputWarning)
            rho, p = spearmanr(mse_per_h.values, series.values)
        pooled_spearman_rows.append(
            {
                "scenario": scenario,
                "metric": metric,
                "rho": float(rho),
                "p": float(p),
            }
        )
table_spearman_pooled = pd.DataFrame(pooled_spearman_rows)
table_spearman_pooled.to_csv("results/tables/table_spearman_pooled.csv", index=False)

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

fig, ax = plt.subplots(figsize=(8, 5))
for scenario, color in [("low", "tab:blue"), ("high", "tab:orange")]:
    for wm_seed in WM_SEEDS:
        sub = mse[(mse["scenario"] == scenario) & (mse["seed"] == wm_seed)].sort_values(
            "H"
        )
        ax.plot(
            sub["H"],
            sub["mse_mean"],
            marker="o",
            color=color,
            alpha=0.45 + 0.2 * wm_seed,
            label=f"{scenario}_seed_{wm_seed}",
        )

ax.set_xscale("log")
ax.set_xticks(H_GRID)
ax.set_xticklabels([str(h) for h in H_GRID])
ax.set_xlabel("Horizon H")
ax.set_ylabel("Prediction MSE (mean k=1..H)")

ax.set_title("MSE vs H")
ax.legend()
ax.grid(visible=True)

plt.tight_layout()
plt.savefig("results/figures/1_MSE_vs_H.png")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (metric, y_label) in zip(
    axes,
    [
        ("crashed", "Crash rate"),
        ("cumulative_reward", "Cumulative reward"),
        ("jerk", "Mean jerk"),
    ],
):
    for scenario, color in [("low", "tab:blue"), ("high", "tab:orange")]:
        sub = cem[cem["scenario"] == scenario]
        g = sub.groupby("H")[metric].agg(["mean", "std"]).reindex(H_GRID)
        ax.errorbar(
            g.index,
            g["mean"],
            yerr=g["std"],
            marker="o",
            capsize=3,
            color=color,
            label=scenario,
        )

    ax.set_xscale("log")
    ax.set_xticks(H_GRID)
    ax.set_xticklabels([str(h) for h in H_GRID])
    ax.set_xlabel("Horizon H")
    ax.set_ylabel(y_label)

    ax.set_title(f"{y_label} vs H")
    ax.legend()
    ax.grid(visible=True)

plt.tight_layout()
plt.savefig("results/figures/2_closed_loop_vs_H.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (metric, y_label) in zip(
    axes,
    [
        ("crashed", "Crash rate"),
        ("jerk", "Mean jerk"),
    ],
):
    for scenario, color in [("low", "tab:blue"), ("high", "tab:orange")]:
        for wm_seed in WM_SEEDS:
            mse_sub = mse[
                (mse["scenario"] == scenario) & (mse["seed"] == wm_seed)
            ].set_index("H")
            closed_sub = cem[
                (cem["scenario"] == scenario) & (cem["wm_seed"] == wm_seed)
            ]
            metric_per_h = closed_sub.groupby("H")[metric].mean()

            x = mse_sub.reindex(H_GRID)["mse_mean"].values
            y = metric_per_h.reindex(H_GRID).values
            ax.scatter(
                x,
                y,
                s=55,
                color=color,
                alpha=0.6,
                label=f"{scenario}_seed_{wm_seed}",
            )
    ax.set_xlabel("Prediction MSE (mean k=1..H)")
    ax.set_ylabel(y_label)

    ax.set_title(f"MSE vs {y_label}")
    ax.legend()
    ax.grid(visible=True)

plt.tight_layout()
plt.savefig("results/figures/3_MSE_vs_closed_loop.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, scenario in zip(axes, SCENARIOS):
    sub = cem[cem["scenario"] == scenario]
    sns.boxplot(
        data=sub,
        x="H",
        y="jerk",
        ax=ax,
        order=H_GRID,
    )

    ax.set_xlabel("Horizon H")
    ax.set_ylabel("jerk")

    ax.set_title(f"{scenario} scenario: jerk by horizon")

plt.tight_layout()
plt.savefig("results/figures/4_jerk_boxplot.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (metric, y_label) in zip(
    axes,
    [
        ("cumulative_reward", "cumulative reward"),
        ("jerk", "jerk"),
    ],
):
    for scenario, color in [("low", "tab:blue"), ("high", "tab:orange")]:
        rnd_val = rnd[rnd["scenario"] == scenario][metric].mean()
        cem_h_1 = cem[(cem["scenario"] == scenario) & (cem["H"] == 1)][metric].mean()

        ax.axhline(
            rnd_val,
            ls="--",
            color=color,
            alpha=0.7,
            label=f"random {scenario}",
        )
        ax.axhline(
            cem_h_1,
            ls="-",
            color=color,
            alpha=0.9,
            label=f"CEM H=1 {scenario}",
        )

    ax.set_xticks([])
    ax.set_ylabel(y_label)

    ax.set_title(f"{y_label}: random vs CEM H=1")
    ax.legend()

plt.tight_layout()
plt.savefig("results/figures/5_baselines.png")
plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
for scenario, color in [("low", "tab:blue"), ("high", "tab:orange")]:
    sub = cem[cem["scenario"] == scenario]
    g = sub.groupby("H")["time"].median().reindex(H_GRID)
    ax.plot(
        g.index,
        g.values,
        marker="o",
        color=color,
        label=scenario,
    )

ax.set_xscale("log")
ax.set_xticks(H_GRID)
ax.set_xticklabels([str(h) for h in H_GRID])
ax.set_xlabel("Horizon H")
ax.set_yscale("log")
ax.set_ylabel("Median time per episode (s)")

ax.set_title("Time vs H")
ax.legend()
ax.grid(visible=True)

plt.tight_layout()
plt.savefig("results/figures/6_time_vs_H.png")
plt.close()

print("Tables saved in results/tables/")
print("Figures saved in results/figures/")
