from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


CSV_PATH = Path("phaseA_results/phaseA_750seeds_80trained.csv")
OUT_PNG = Path("phaseA_results/fig1_phaseA.png")
OUT_PDF = Path("phaseA_results/fig1_phaseA.pdf")


def main():
    df = pd.read_csv(CSV_PATH)
    n_total = len(df)
    trained_df = df[df["trained"] == True].copy()

    # 1. Core Orthogonality Proof: Full-distribution Spearman rank correlation (N = 750)
    rho, p_val = stats.spearmanr(df["grad_norm"], df["topo_score"])
    r_pearson, p_pearson = stats.pearsonr(df["grad_norm"], df["topo_score"])

    print("=" * 72)
    print(f"PHASE A ORTHOGONALITY REPORT (N = {n_total} RAW SEEDS)")
    print("=" * 72)
    print(f"Spearman rank correlation (grad_norm vs topo_score): rho = {rho:+.4f}, p = {p_val:.4e}")
    print(f"Pearson linear correlation (grad_norm vs topo_score): r   = {r_pearson:+.4f}, p = {p_pearson:.4e}")

    print("\n--- Sub-Component & Confounder Correlations with grad_norm (N = 750) ---")
    for col in [
        "h1_norm_pers", "h2_norm_pers",
        "h1_b0_pers", "h1_b1_pers", "h2_b0_pers", "h2_b1_pers",
        "h1_act_var", "h2_act_var", "h1_mean_pw_dist", "h2_mean_pw_dist", "init_loss",
    ]:
        r_c, p_c = stats.spearmanr(df["grad_norm"], df[col])
        print(f"  grad_norm vs {col:<16}: rho = {r_c:+.4f} (p = {p_c:.3e})")

    # 2. Quadrant Convergence Summary (80 Trained Seeds = 20 per Quadrant)
    print("\n--- 4-QUADRANT CONVERGENCE SUMMARY (80 RANDOMLY SAMPLED SEEDS) ---")
    quad_order = [
        "Q1_HighTopo_LowGrad",
        "Q2_HighTopo_HighGrad",
        "Q3_LowTopo_LowGrad",
        "Q4_LowTopo_HighGrad",
    ]
    for q in quad_order:
        q_df = trained_df[trained_df["quadrant"] == q]
        conv = q_df[q_df["converged"] == True]
        rate = 100.0 * len(conv) / len(q_df) if len(q_df) else 0.0
        mean_s = conv["steps_to_converge"].mean() if len(conv) else float("nan")
        med_s = conv["steps_to_converge"].median() if len(conv) else float("nan")
        print(
            f"  {q:<22} | Conv: {len(conv):2d}/{len(q_df):2d} ({rate:5.1f}%) | "
            f"Mean steps(conv): {mean_s:6.1f} | Median: {med_s:6.1f}"
        )

    # 3. 2D Phase Diagram (grad_norm vs topo_score)
    med_grad = df["grad_norm"].median()
    med_topo = df["topo_score"].median()

    fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=180)

    # Background cloud: all 750 raw seeds
    ax.scatter(
        df["grad_norm"],
        df["topo_score"],
        color="#B0B8C4",
        alpha=0.45,
        s=26,
        edgecolors="none",
        label=f"All {n_total} untrained seeds",
        zorder=1,
    )

    # Median quadrant dividers
    ax.axvline(med_grad, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)
    ax.axhline(med_topo, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    # Overlay converged trained seeds color-coded by steps_to_converge
    conv_trained = trained_df[trained_df["converged"] == True]
    non_conv_trained = trained_df[trained_df["converged"] == False]

    sc = ax.scatter(
        conv_trained["grad_norm"],
        conv_trained["topo_score"],
        c=conv_trained["steps_to_converge"],
        cmap="viridis_r",
        s=95,
        edgecolors="black",
        linewidths=0.8,
        label=f"Converged trained seeds (n={len(conv_trained)})",
        zorder=4,
    )
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Steps to Converge (MSE < 1e-4) — Brighter = Faster", fontsize=10)

    # Overlay non-converged trained seeds as red X
    if len(non_conv_trained) > 0:
        ax.scatter(
            non_conv_trained["grad_norm"],
            non_conv_trained["topo_score"],
            color="#D62728",
            marker="X",
            s=120,
            edgecolors="black",
            linewidths=0.8,
            label=f"Did not converge (n={len(non_conv_trained)})",
            zorder=5,
        )

    # Quadrant corner annotations
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    ax.text(x_min + 0.02 * (x_max - x_min), y_max - 0.04 * (y_max - y_min),
            "Q1: High Topo + Low Grad\n(Hybrid Sweet Spot)", fontsize=9, fontweight="bold", va="top")
    ax.text(x_max - 0.02 * (x_max - x_min), y_max - 0.04 * (y_max - y_min),
            "Q2: High Topo + High Grad\n(Intrinsic Only)", fontsize=9, fontweight="bold", va="top", ha="right")
    ax.text(x_min + 0.02 * (x_max - x_min), y_min + 0.04 * (y_max - y_min),
            "Q3: Low Topo + Low Grad\n(Extrinsic Only)", fontsize=9, fontweight="bold", va="bottom")
    ax.text(x_max - 0.02 * (x_max - x_min), y_min + 0.04 * (y_max - y_min),
            "Q4: Low Topo + High Grad\n(Double Trap)", fontsize=9, fontweight="bold", va="bottom", ha="right")

    ax.set_xlabel("Extrinsic Initial Gradient Norm  ||∇L(θ₀)||₂", fontsize=11, fontweight="bold")
    ax.set_ylabel("Intrinsic Per-Layer Normalized Persistence  (topo_score)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Phase A: Intrinsic Topology vs. Extrinsic Gradient Norm (N={n_total} Seeds)\n"
        f"Spearman ρ = {rho:+.4f} (p = {p_val:.3e})  |  80 Random Stratified Trainings (20/Quadrant)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True, fontsize=9)
    ax.grid(alpha=0.2)

    fig.subplots_adjust(top=0.88, bottom=0.14)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.15)
    print(f"\nSaved 600-DPI PNG to: {OUT_PNG}")
    print(f"Saved Vector PDF to:  {OUT_PDF}")
    plt.close(fig)


if __name__ == "__main__":
    main()