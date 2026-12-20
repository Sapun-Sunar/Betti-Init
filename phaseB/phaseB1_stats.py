from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CSV_PATH = Path("phaseB1_results/phaseB1_matched_runs.csv")
OUT_PNG = Path("phaseB1_results/fig2_phaseB1.png")
OUT_PDF = Path("phaseB1_results/fig2_phaseB1.pdf")

METHODS = [
    "random_matched",
    "min_init_loss",
    "min_grad_norm",
    "topo_max_pers",
    "topo_max_b0_norm",
    "topo_max_b1_norm",
    "max_pw_dist",
    "max_act_var",
    "hybrid_oracle",
]

METHOD_LABELS = {
    "hybrid_oracle": "Hybrid\nOracle",
    "min_grad_norm": "Min Grad\nNorm",
    "max_pw_dist": "Pairwise\nDist",
    "max_act_var": "Activation\nVar",
    "topo_max_b0_norm": "Betti-0\nNorm",
    "topo_max_pers": "Full\nTopo",
    "topo_max_b1_norm": "Betti-1\nNorm",
    "random_matched": "Random\nMatched",
    "min_init_loss": "Min Init\nLoss",
}

METHOD_COLORS = {
    "hybrid_oracle": "#E377C2",
    "min_grad_norm": "#D62728",
    "max_pw_dist": "#1F77B4",
    "max_act_var": "#8C564B",
    "topo_max_b0_norm": "#2CA02C",
    "topo_max_pers": "#17BECF",
    "topo_max_b1_norm": "#9467BD",
    "random_matched": "#7F7F7F",
    "min_init_loss": "#FF7F0E",
}


def main():
    df = pd.read_csv(CSV_PATH)
    n_pools = df["pool_id"].nunique()

    # Order competitors from fastest to slowest mean converged steps
    means = {}
    for m in METHODS:
        conv = df[(df["method"] == m) & (df["converged"] == True)]["steps_to_converge"]
        means[m] = conv.mean() if len(conv) else np.inf
    ordered_methods = sorted(METHODS, key=lambda m: means[m])

    plot_data = [
        df[(df["method"] == m) & (df["converged"] == True)]["steps_to_converge"].values
        for m in ordered_methods
    ]
    labels = [
        f"{METHOD_LABELS[m]}\n({len(vals)}/{n_pools})"
        for m, vals in zip(ordered_methods, plot_data)
    ]
    colors = [METHOD_COLORS[m] for m in ordered_methods]

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=180)
    bp = ax.boxplot(
        plot_data,
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanline=True,
        widths=0.56,
        medianprops={"color": "black", "linestyle": "-", "linewidth": 1.9},
        meanprops={"color": "#002060", "linestyle": "--", "linewidth": 1.8},
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.70)

    legend_handles = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=1.9, label="Median"),
        Line2D([0], [0], color="#002060", linestyle="--", linewidth=1.8, label="Mean"),
    ]

    rand_vals = df[(df["method"] == "random_matched") & (df["converged"] == True)]["steps_to_converge"].values
    if len(rand_vals):
        rand_med = float(np.median(rand_vals))
        ax.axhline(rand_med, color="#444444", linestyle="--", linewidth=1.25, alpha=0.85)
        legend_handles.append(
            Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.25, label=f"Random Median ({rand_med:.0f})")
        )

    ax.set_title(
        f"Phase B1: Confounder Ablation & Betti Isolation on T1 ({n_pools} Matched Pools × 1,000 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Steps to Converge (MSE < 1e-4) — Lower Is Faster", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    main()