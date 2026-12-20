from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats


CSV_PATH = Path("phaseD_scaleup_results/phaseD_scaleup_runs.csv")
OUT_CHART1_PNG = Path("phaseD_scaleup_results/fig5_phaseD.png")
OUT_CHART1_PDF = Path("phaseD_scaleup_results/fig5_phaseD.pdf")
OUT_CHART2_PNG = Path("phaseD_scaleup_results/fig6_phaseD.png")
OUT_CHART2_PDF = Path("phaseD_scaleup_results/fig6_phaseD.pdf")

FULL_NET_METHODS = [
    ("max_pw_dist_all", "Pairwise Dist\n(h1+h2+h3)"),
    ("topo_max_b0_norm_all", "Betti-0 Norm\n(h1+h2+h3)"),
    ("topo_max_pers_all", "Full Topo\n(h1+h2+h3)"),
    ("topo_max_b1_norm_all", "Betti-1 Norm\n(h1+h2+h3)"),
    ("min_grad_norm", "Min Grad Norm\n(Extrinsic)"),
    ("random_matched", "Random\n(Control)"),
]

INTRINSIC_FAMILIES = [
    ("max_pw_dist", "Pairwise Distance"),
    ("topo_max_b0_norm", "Betti-0 Norm"),
    ("topo_max_pers", "Full Topology (b0+b1)"),
    ("topo_max_b1_norm", "Betti-1 Norm"),
]

SCOPES = ["h1", "h2", "h3", "all"]
SCOPE_LABELS = ["h1 only", "h2 only", "h3 only", "h1+h2+h3"]

MEAN_LINE_STYLE = {"color": "#B22222", "linestyle": "--", "linewidth": 1.8}
MEDIAN_LINE_STYLE = {"color": "black", "linestyle": "-", "linewidth": 2.0}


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


def paired_table(df: pd.DataFrame, matchups: list) -> pd.DataFrame:
    piv_s = df.pivot(index="pool_id", columns="method", values="steps_to_converge")
    piv_c = df.pivot(index="pool_id", columns="method", values="converged")
    recs = []
    for a, b in matchups:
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
    return pd.DataFrame(recs)


def main():
    df = pd.read_csv(CSV_PATH)
    n_pools = df["pool_id"].nunique()

    print("=" * 102)
    print(f"PHASE D SCALE-UP & LAYER ABLATION REPORT ({n_pools} POOLS x 1,000 SEEDS | 2->64->64->64->1 | JuliaLog8_w2.8)")
    print("=" * 102)

    # 1. Full 18-Competitor Scoreboard
    rows = []
    for m, sub in df.groupby("method"):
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
    print("\n--- COMPLETE 18-COMPETITOR SCOREBOARD ---")
    print(board.to_string(index=False))

    # 2. Holm-Bonferroni Paired Tests: Full-Network Competitors vs Random & Pairwise Dist
    print("\n--- FULL-NETWORK (h1+h2+h3) PAIRED TESTS (HOLM-BONFERRONI) ---")
    full_matchups = [
        ("topo_max_pers_all", "random_matched"),
        ("topo_max_b0_norm_all", "random_matched"),
        ("topo_max_b1_norm_all", "random_matched"),
        ("max_pw_dist_all", "random_matched"),
        ("min_grad_norm", "random_matched"),
        ("topo_max_pers_all", "max_pw_dist_all"),
        ("topo_max_b0_norm_all", "max_pw_dist_all"),
        ("topo_max_pers_all", "min_grad_norm"),
    ]
    print(paired_table(df, full_matchups).to_string(index=False))

    # 3. Holm-Bonferroni Paired Tests: Layer-by-Layer Depth Isolation (h1 vs h2 vs h3 vs all)
    print("\n--- LAYER-BY-LAYER DEPTH ABLATION vs RANDOM (HOLM-BONFERRONI) ---")
    layer_matchups = [
        (f"{fam}_{sc}", "random_matched")
        for fam, _ in INTRINSIC_FAMILIES
        for sc in ["h1", "h2", "h3"]
    ]
    print(paired_table(df, layer_matchups).to_string(index=False))

    # ------------------------------------------------------------------
    # CHART 1: Full-Network (h1+h2+h3) 6-Way Competitor Comparison
    # ------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(11, 6.2), dpi=180)
    palette1 = ["#1F77B4", "#2CA02C", "#17BECF", "#9467BD", "#FF7F0E", "#7F7F7F"]

    plot_data1 = [
        df[(df["method"] == m) & (df["converged"] == True)]["steps_to_converge"].values
        for m, _ in FULL_NET_METHODS
    ]
    labels1 = [
        f"{lbl}\n({len(vals)}/{n_pools})"
        for (_, lbl), vals in zip(FULL_NET_METHODS, plot_data1)
    ]

    bp1 = ax1.boxplot(
        plot_data1,
        tick_labels=labels1,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanline=True,
        widths=0.52,
        medianprops=MEDIAN_LINE_STYLE,
        meanprops=MEAN_LINE_STYLE,
    )
    for patch, color in zip(bp1["boxes"], palette1):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    rand_med = float(np.median(plot_data1[-1]))
    ax1.axhline(rand_med, color="#444444", linestyle="--", linewidth=1.2, alpha=0.85)

    legend_handles1 = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=2.0, label="Median"),
        Line2D([0], [0], color="#B22222", linestyle="--", linewidth=1.8, label="Mean"),
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.2, label=f"Random Median ({rand_med:.0f})"),
    ]
    ax1.set_ylabel("Steps to Converge (MSE < 1e-4) — Lower Is Faster", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"Phase D (Chart 1): Full-Network Competitors on 2->64->64->64->1 Fractal INR\n({n_pools} Pools x 1,000 Seeds, 128x128 JuliaLog8_w2.8)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax1.tick_params(axis="x", labelsize=9.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(handles=legend_handles1, loc="upper right", frameon=True, fontsize=9.5)
    fig1.tight_layout()
    fig1.savefig(OUT_CHART1_PNG, dpi=600, bbox_inches="tight", pad_inches=0.12)
    fig1.savefig(OUT_CHART1_PDF, bbox_inches="tight", pad_inches=0.12)
    print(f"\nSaved Chart 1 (600-DPI PNG) to: {OUT_CHART1_PNG}")
    print(f"Saved Chart 1 (Vector PDF)  to: {OUT_CHART1_PDF}")

    # ------------------------------------------------------------------
    # CHART 2: Layer-by-Layer Depth Ablation (h1 vs h2 vs h3 vs h1+h2+h3)
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, sharey=True)
    layer_colors = ["#6BAED6", "#3182BD", "#08519C", "#2CA02C"]

    for ax, (fam, title) in zip(axes2.flat, INTRINSIC_FAMILIES):
        data_fam = [
            df[(df["method"] == f"{fam}_{sc}") & (df["converged"] == True)]["steps_to_converge"].values
            for sc in SCOPES
        ]
        lbls_fam = [f"{sl}\n({len(v)}/{n_pools})" for sl, v in zip(SCOPE_LABELS, data_fam)]

        bp = ax.boxplot(
            data_fam,
            tick_labels=lbls_fam,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            meanline=True,
            widths=0.52,
            medianprops={"color": "black", "linestyle": "-", "linewidth": 1.8},
            meanprops={"color": "#B22222", "linestyle": "--", "linewidth": 1.7},
        )
        for patch, color in zip(bp["boxes"], layer_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.axhline(rand_med, color="#444444", linestyle="--", linewidth=1.1, alpha=0.85)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=9.5)

    for ax in axes2[:, 0]:
        ax.set_ylabel("Steps to Converge (MSE < 1e-4)", fontsize=10.5, fontweight="bold")

    legend_handles2 = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="Median"),
        Line2D([0], [0], color="#B22222", linestyle="--", linewidth=1.7, label="Mean"),
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.1, label=f"Random Median ({rand_med:.0f})"),
    ]
    fig2.legend(
        handles=legend_handles2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    fig2.suptitle(
        f"Phase D (Chart 2): Layer-by-Layer Depth Ablation (h1 vs h2 vs h3 vs h1+h2+h3)\n({n_pools} Pools x 1,000 Seeds, 128x128 JuliaLog8_w2.8)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.89])
    fig2.savefig(OUT_CHART2_PNG, dpi=600, bbox_inches="tight", pad_inches=0.12)
    fig2.savefig(OUT_CHART2_PDF, bbox_inches="tight", pad_inches=0.12)
    print(f"Saved Chart 2 (600-DPI PNG) to: {OUT_CHART2_PNG}")
    print(f"Saved Chart 2 (Vector PDF)  to: {OUT_CHART2_PDF}")
    plt.show()


if __name__ == "__main__":
    main()