from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats


CSV_PATH = Path("phaseB2_results/phaseB2_bidirectional_runs.csv")
OUT_PNG = Path("phaseB2_results/fig3_phaseB2.png")
OUT_PDF = Path("phaseB2_results/fig3_phaseB2.pdf")

MIRROR_PAIRS = [
    ("Pairwise Dist", "max_pw_dist", "min_pw_dist"),
    ("Act Variance", "max_act_var", "min_act_var"),
    ("Full Topo", "topo_max_pers", "topo_min_pers"),
    ("Betti-0 Norm", "topo_max_b0_norm", "topo_min_b0_norm"),
    ("Betti-1 Norm", "topo_max_b1_norm", "topo_min_b1_norm"),
    ("Grad Norm", "min_grad_norm", "max_grad_norm"),
    ("Init Loss", "min_init_loss", "max_init_loss"),
    ("Hybrid Rank", "hybrid_oracle", "anti_hybrid_oracle"),
]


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
    all_methods = df["method"].unique().tolist()

    print("=" * 96)
    print(f"PHASE B2 BIDIRECTIONAL SYMMETRY REPORT ({n_pools} POOLS x 500 SEEDS, 17 COMPETITORS)")
    print("=" * 96)

    # 1. Full 17-Way Scoreboard
    rows = []
    for m in all_methods:
        sub = df[df["method"] == m]
        conv = sub[sub["converged"] == True]
        rows.append({
            "Method": m,
            "Conv": f"{len(conv)}/{len(sub)}",
            "Rate%": round(100.0 * len(conv) / len(sub), 1),
            "MeanSteps": round(conv["steps_to_converge"].mean(), 1) if len(conv) else np.nan,
            "MedSteps": round(conv["steps_to_converge"].median(), 1) if len(conv) else np.nan,
            "StdSteps": round(conv["steps_to_converge"].std(), 1) if len(conv) else np.nan,
            "Screen(s)": round(sub["screen_elapsed_sec"].mean(), 3),
            "Train(s)": round(sub["train_elapsed_sec"].mean(), 3),
        })
    board = pd.DataFrame(rows).sort_values("MeanSteps")
    print("\n--- 1. 17-WAY SCOREBOARD (RANKED BY MEAN CONVERGED STEPS) ---")
    print(board.to_string(index=False))

    # 2. Paired Mirror Tests (Asymmetry Swing)
    piv_steps = df.pivot(index="pool_id", columns="method", values="steps_to_converge")
    piv_conv = df.pivot(index="pool_id", columns="method", values="converged")

    mirror_rows = []
    for label, m_good, m_bad in MIRROR_PAIRS:
        both = (piv_conv[m_good] == True) & (piv_conv[m_bad] == True)
        sa = piv_steps.loc[both, m_good].astype(float)
        sb = piv_steps.loc[both, m_bad].astype(float)
        conv_a = int((piv_conv[m_good] == True).sum())
        conv_b = int((piv_conv[m_bad] == True).sum())

        diff = sb - sa  # positive => m_good is faster than m_bad
        wins = int((sa < sb).sum())
        losses = int((sa > sb).sum())
        ties = int((sa == sb).sum())

        if len(sa) < 2 or np.allclose(diff, 0.0):
            t_p, w_p = 1.0, 1.0
        else:
            _, t_p = stats.ttest_rel(sa, sb)
            _, w_p = stats.wilcoxon(sa, sb)

        mirror_rows.append({
            "Metric": label,
            "Good vs Bad": f"{m_good} vs {m_bad}",
            "Conv(G/B)": f"{conv_a}/{conv_b}",
            "n_both": int(both.sum()),
            "Good_Mean": round(sa.mean(), 1),
            "Bad_Mean": round(sb.mean(), 1),
            "Swing(B-G)": round(diff.mean(), 1),
            "W/L/T": f"{wins}/{losses}/{ties}",
            "wilcox_p": w_p,
            "ttest_p": t_p,
        })

    adj_w = holm_bonferroni([r["wilcox_p"] for r in mirror_rows])
    adj_t = holm_bonferroni([r["ttest_p"] for r in mirror_rows])
    for r, aw, at in zip(mirror_rows, adj_w, adj_t):
        r["wilcox_raw"] = f"{r.pop('wilcox_p'):.3e}"
        r["wilcox_holm"] = f"{aw:.3e}"
        r["ttest_holm"] = f"{at:.3e}"
        r["Sig(0.05)"] = "YES" if aw < 0.05 else "no"

    mirror_df = pd.DataFrame(mirror_rows).sort_values("Swing(B-G)", ascending=False)
    print("\n--- 2. BIDIRECTIONAL MIRROR TESTS (RANKED BY ASYMMETRY SWING, HOLM-BONFERRONI) ---")
    print(mirror_df.to_string(index=False))

    # 3. Paired Bidirectional Boxplot
    fig, ax = plt.subplots(figsize=(14, 7), dpi=180)
    positions = []
    plot_data = []
    colors = []
    tick_positions = []
    tick_labels = []

    pos = 1.0
    for label, m_good, m_bad in MIRROR_PAIRS:
        g_vals = df[(df["method"] == m_good) & (df["converged"] == True)]["steps_to_converge"].values
        b_vals = df[(df["method"] == m_bad) & (df["converged"] == True)]["steps_to_converge"].values
        g_conv = len(g_vals)
        b_conv = len(b_vals)

        positions.extend([pos, pos + 0.75])
        plot_data.extend([g_vals, b_vals])
        colors.extend(["#2CA02C", "#D62728"])  # Green = Favorable Extreme, Red = Opposite Extreme
        tick_positions.append(pos + 0.375)
        tick_labels.append(f"{label}\n({g_conv}/{n_pools} vs {b_conv}/{n_pools})")
        pos += 2.3

    # Add random_matched baseline at the end
    r_vals = df[(df["method"] == "random_matched") & (df["converged"] == True)]["steps_to_converge"].values
    positions.append(pos + 0.2)
    plot_data.append(r_vals)
    colors.append("#7F7F7F")
    tick_positions.append(pos + 0.2)
    tick_labels.append(f"Random\n({len(r_vals)}/{n_pools})")

    bp = ax.boxplot(
        plot_data,
        positions=positions,
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanline=True,
        medianprops={"color": "black", "linestyle": "-", "linewidth": 1.8},
        meanprops={"color": "#002060", "linestyle": "--", "linewidth": 1.8},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.62)

    rand_med = float(np.median(r_vals))
    ax.axhline(rand_med, color="#444444", linestyle="--", linewidth=1.2, alpha=0.85)

    legend_handles = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="Median"),
        Line2D([0], [0], color="#002060", linestyle="--", linewidth=1.8, label="Mean"),
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.2, label=f"Random Median ({rand_med:.0f})"),
    ]

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=9, fontweight="bold")
    ax.set_ylabel("Steps to Converge (MSE < 1e-4) — Lower Is Faster", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Phase B2: Bidirectional Symmetry Ablation ({n_pools} Pools × 500 Seeds, 17 Competitors)\n"
        f"Green = Favorable Extreme (Max Intrinsic / Min Extrinsic)  |  Red = Opposite Extreme",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.15)
    print(f"\nSaved 600-DPI PNG to: {OUT_PNG}")
    print(f"Saved Vector PDF to:  {OUT_PDF}")
    plt.show()


if __name__ == "__main__":
    main()