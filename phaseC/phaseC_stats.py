from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy import stats


CSV_PATH = Path("phaseC_calibrated_results/phaseC_calibrated_runs.csv")
OUT_PNG = Path("phaseC_calibrated_results/fig4_phaseC.png")
OUT_PDF = Path("phaseC_calibrated_results/fig4_phaseC.pdf")

TASKS = ["T1_polar_rose", "T2_spiral_k1.3", "T3_chirp_1.5_2.5"]
TASK_TITLES = {
    "T1_polar_rose": "Task 1: 5-Petal Polar Rose (Extrinsic Anchor)",
    "T2_spiral_k1.3": "Task 2: Calibrated Spiral, k=1.3 (Zero-Shot Transfer)",
    "T3_chirp_1.5_2.5": "Task 3: Multi-Freq Chirp, ω∈[1.5, 2.5] (Zero-Shot Transfer)",
}

METHODS = [
    "max_pw_dist",
    "topo_max_b0_norm",
    "topo_max_pers",
    "topo_max_b1_norm",
    "min_grad_norm_oracle",
    "min_grad_norm_T1",
    "random_matched",
]

METHOD_LABELS = {
    "max_pw_dist": "Pairwise\nDist",
    "topo_max_b0_norm": "Betti-0\nNorm",
    "topo_max_pers": "Full\nTopo",
    "topo_max_b1_norm": "Betti-1\nNorm",
    "min_grad_norm_oracle": "Grad\nOracle",
    "min_grad_norm_T1": "Grad\n(T1)",
    "random_matched": "Random",
}


def holm_bonferroni(p_values: list) -> list:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def main():
    df = pd.read_csv(CSV_PATH)
    n_pools = df["pool_id"].nunique()

    print("=" * 100)
    print(f"PHASE C CALIBRATED UNIVERSALITY REPORT ({n_pools} POOLS x 1,000 SEEDS, 3 HARD TASKS x 7 METHODS)")
    print("=" * 100)

    # 1. Per-Task Scoreboards
    for task in TASKS:
        t_df = df[df["task"] == task]
        rows = []
        for m in METHODS:
            sub = t_df[t_df["method"] == m]
            conv = sub[sub["converged"] == True]
            rows.append({
                "Method": m,
                "Conv": f"{len(conv)}/{len(sub)}",
                "Rate%": round(100.0 * len(conv) / len(sub), 1),
                "MeanSteps": round(conv["steps_to_converge"].mean(), 1) if len(conv) else np.nan,
                "MedSteps": round(conv["steps_to_converge"].median(), 1) if len(conv) else np.nan,
                "StdSteps": round(conv["steps_to_converge"].std(), 1) if len(conv) else np.nan,
            })
        board = pd.DataFrame(rows).sort_values("MeanSteps")
        print(f"\n--- SCOREBOARD: {task} ---")
        print(board.to_string(index=False))

    # 2. Zero-Shot Transfer Paired Tests on Tasks 2 & 3 (Holm-Bonferroni Corrected)
    print("\n--- ZERO-SHOT TRANSFER TESTS ON TASKS 2 & 3 (HOLM-BONFERRONI CORRECTED) ---")
    transfer_matchups = [
        ("max_pw_dist", "min_grad_norm_T1"),
        ("max_pw_dist", "random_matched"),
        ("topo_max_b0_norm", "min_grad_norm_T1"),
        ("topo_max_b0_norm", "random_matched"),
        ("topo_max_pers", "min_grad_norm_T1"),
        ("topo_max_pers", "random_matched"),
        ("topo_max_b1_norm", "min_grad_norm_T1"),
        ("min_grad_norm_T1", "random_matched"),
        ("min_grad_norm_T1", "min_grad_norm_oracle"),
    ]

    for task in ["T2_spiral_k1.3", "T3_chirp_1.5_2.5"]:
        t_df = df[df["task"] == task]
        piv_s = t_df.pivot(index="pool_id", columns="method", values="steps_to_converge")
        piv_c = t_df.pivot(index="pool_id", columns="method", values="converged")

        recs = []
        for a, b in transfer_matchups:
            both = (piv_c[a] == True) & (piv_c[b] == True)
            sa = piv_s.loc[both, a].astype(float)
            sb = piv_s.loc[both, b].astype(float)
            diff = sa - sb
            wins = int((sa < sb).sum())
            losses = int((sa > sb).sum())
            ties = int((sa == sb).sum())
            if len(sa) < 2 or np.allclose(diff, 0.0):
                t_p, w_p = 1.0, 1.0
            else:
                _, t_p = stats.ttest_rel(sa, sb)
                _, w_p = stats.wilcoxon(sa, sb)
            pct = 100.0 * (sb.mean() - sa.mean()) / sb.mean()
            recs.append({
                "Matchup (A vs B)": f"{a} vs {b}",
                "n": int(both.sum()),
                "A_mean": round(sa.mean(), 1),
                "B_mean": round(sb.mean(), 1),
                "Speedup%": f"{pct:+.2f}%",
                "W/L/T": f"{wins}/{losses}/{ties}",
                "wilcox_p": w_p,
                "ttest_p": t_p,
            })

        adj_w = holm_bonferroni([r["wilcox_p"] for r in recs])
        adj_t = holm_bonferroni([r["ttest_p"] for r in recs])
        for r, aw, at in zip(recs, adj_w, adj_t):
            r["w_raw"] = f"{r.pop('wilcox_p'):.3e}"
            r["w_holm"] = f"{aw:.3e}"
            r["t_holm"] = f"{at:.3e}"
            r["Sig"] = "YES" if aw < 0.05 else "no"

        print(f"\n[{task}]")
        print(pd.DataFrame(recs).to_string(index=False))

    # 3. Publication-Grade 2-Top / 1-Bottom Centered Layout
    fig = plt.figure(figsize=(13.5, 9.4), dpi=180)
    gs = GridSpec(2, 4, figure=fig, hspace=0.42, wspace=0.45)
    axes = [
        fig.add_subplot(gs[0, 0:2]),  # Top-left: Task 1
        fig.add_subplot(gs[0, 2:4]),  # Top-right: Task 2
        fig.add_subplot(gs[1, 1:3]),  # Bottom-center: Task 3
    ]

    palette = ["#1F77B4", "#2CA02C", "#17BECF", "#9467BD", "#FF7F0E", "#D62728", "#7F7F7F"]

    for idx, (ax, task) in enumerate(zip(axes, TASKS)):
        t_df = df[df["task"] == task]
        plot_data = [
            t_df[(t_df["method"] == m) & (t_df["converged"] == True)]["steps_to_converge"].values
            for m in METHODS
        ]
        labels = [
            f"{METHOD_LABELS[m]}\n({len(vals)}/{n_pools})"
            for m, vals in zip(METHODS, plot_data)
        ]

        bp = ax.boxplot(
            plot_data,
            tick_labels=labels,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            meanline=True,
            widths=0.55,
            medianprops={"color": "black", "linestyle": "-", "linewidth": 1.8},
            meanprops={"color": "#002060", "linestyle": "--", "linewidth": 1.8},
        )
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.70)

        rand_med = np.median(plot_data[-1]) if len(plot_data[-1]) else np.nan
        if np.isfinite(rand_med):
            ax.axhline(
                rand_med,
                color="#444444",
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                label=f"Random Median ({rand_med:.0f})",
            )
            ax.legend(loc="upper right", fontsize=8.5, frameon=True)

        ax.set_title(TASK_TITLES[task], fontsize=11, fontweight="bold", pad=10)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="y", alpha=0.25)

        if idx in (0, 2):
            ax.set_ylabel("Steps to Converge (MSE < 1e-4)", fontsize=10, fontweight="bold")

    legend_handles = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="Median"),
        Line2D([0], [0], color="#002060", linestyle="--", linewidth=1.8, label="Mean"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        f"Phase C (Calibrated): Zero-Label Universality Across 3 Feature-Learning Tasks\n({n_pools} Matched Pools × 1,000 Seeds — Lower Is Faster)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.07, right=0.97)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.15)
    print(f"\nSaved 600-DPI PNG to: {OUT_PNG}")
    print(f"Saved Vector PDF to:  {OUT_PDF}")
    plt.close(fig)


if __name__ == "__main__":
    main()