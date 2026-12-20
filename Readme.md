# Betti-Init: Intrinsic Manifold Topology Governs Nonlinear Convergence in Sinusoidal Implicit Neural Representations

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Ripser](https://img.shields.io/badge/TDA-Ripser.py-2CA02C.svg)](https://ripser.scikit-tda.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code, datasets, and reproducible experimental pipeline for the undergraduate research manuscript:

> **Intrinsic Manifold Topology Governs Nonlinear Convergence in Sinusoidal Implicit Neural Representations**  
> *Sapun Sunar* — Department of Physics and Mathematics, Arkansas State University  
> *Prepared for submission to SIAM Undergraduate Research Online (SIURO)*

---

## Overview

Weight initialization critically governs convergence in sinusoidal Implicit Neural Representations (SIRENs). Existing screening heuristics either rely on **extrinsic** target labels and backpropagation (e.g., initial gradient norm $\Vert{}\nabla_\theta \mathcal{L}\Vert{}_2$) or **intrinsic** Euclidean activation dispersion (which can be fooled by low-rank stretching in higher-dimensional hidden spaces).

Across **155,000+ candidate initializations** evaluated in matched-seed competition pools with **Holm–Bonferroni** family-wise error corrections, this repository investigates **scale-normalized Vietoris–Rips persistent homology** ($\tilde{\beta}_0$ connected components and $\tilde{\beta}_1$ 1-dimensional loops) as a target-blind, zero-backpropagation characterization of untrained hidden manifolds:

$$\tilde{\beta}_k^{(\ell)} = \frac{L_k^{(\ell)}}{\bar{d}^{(\ell)} + \varepsilon}, \qquad \mathcal{T}^{(\ell)} = \tilde{\beta}_0^{(\ell)} + \tilde{\beta}_1^{(\ell)}$$

### Core Discoveries
1. **Statistical Orthogonality (Phase A):** Scale-normalized persistence is **97.63% statistically independent** of extrinsic initial gradient norm ($\rho = -0.1539$, $p = 2.30 \times 10^{-5}$) and stacks additively with it to cut convergence steps by **18.13%**.
2. **Bidirectional Physical Symmetry (Phase B):** Mirror-pair ablations prove strict global monotonicity across 7 geometric selectors ($p \le 1.91 \times 10^{-5}$), isolate $\tilde{\beta}_0$ as the primary topological driver, and **refute initial loss** ($p = 0.461$) as a directional heuristic.
3. **Regime Phase Transition & Zero-Label Universality (Phase C):** High persistence penalizes convergence in the **lazy/NTK regime** ($<200$ steps, $\sim 13\%$ penalty) but accelerates **nonlinear feature learning** ($>3{,}000$ steps) by an average of **19.35%** across three distinct targets—outperforming both raw Euclidean spread and task-specific gradient oracles.
4. **7.2× Scale-Up & The Middle-Layer Bottleneck (Phase D):** Scaling to a 3-hidden-layer fractal INR ($2 \to 64 \to 64 \to 64 \to 1$, $128 \times 128$ grid), all 12 topological selectors outperform all 4 Euclidean selectors ($p = 9.56 \times 10^{-3}$), statistically tie the labeled gradient oracle with **0/50 seed overlap**, and obey a universal depth hierarchy (**$h_2 > h_3 > h_1$**)—enabling a **3× screening speedup** ($\approx 4.9\text{s}$ per 1,000 seeds) via $h_2$-only probing.

---

## Experimental Results & Figures

### Phase A: Statistical Orthogonality & Additive Stacking
*750 raw initializations + 80 stratified trainings ($2 \to 32 \to 32 \to 1$, 5-Petal Polar Rose $T_1$).*

<p align="center">
  <img src="phaseA/phaseA_results/fig1_phaseA.png" alt="Phase A Orthogonality and Quadrant Stratification" width="88%">
</p>

---

### Phase B1: Confounder Ablation & $\beta_0$ Dominance
*50 matched pools × 1,000 seeds = 50,000 candidates (9 competitors). $\tilde{\beta}_0$ outperforms $\tilde{\beta}_1$ by +9.90% and matches full topology in 43/50 pools; `min_init_loss` finishes last.*

<p align="center">
  <img src="phaseB/phaseB1_results/fig2_phaseB1.png" alt="Phase B1 Confounder Ablation and Betti Isolation" width="88%">
</p>

---

### Phase B2: Bidirectional Physical Symmetry
*50 matched pools × 500 seeds = 25,000 candidates (8 mirror pairs + random control). Compressing any topological complexity degrades convergence by 1,000+ steps, while `init_loss` shows zero directional signal ($p = 0.461$).*

<p align="center">
  <img src="phaseB/phaseB2_results/fig3_phaseB2.png" alt="Phase B2 Bidirectional Physical Symmetry" width="88%">
</p>

---

### Phase C: Calibrated Three-Task Zero-Label Universality
*30 matched pools × 1,000 seeds = 30,000 candidates across Polar Rose ($T_1$), Logarithmic Spiral ($T_2$), and Multi-Frequency Chirp ($T_3$). Raw Euclidean spread collapses on $T_3$, while target-blind persistence stays uniform across all three symmetries.*

| Initialization Selector | $T_1$ (Rose) | $T_2$ (Spiral) | $T_3$ (Chirp) | 3-Task Mean | vs. Random |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `min_grad_norm_T1` | **4,343.6** | 3,196.4 | **2,476.7** | **3,338.9** | +19.42% |
| `topo_max_pers` (Zero-Label) | 4,662.5 | 2,807.2 | 2,555.5 | **3,341.7** | +19.35% |
| `topo_max_b0_norm` (Zero-Label) | 4,661.8 | **2,805.9** | 2,562.2 | **3,343.3** | +19.32% |
| `min_grad_norm_oracle` | 4,343.6 | 3,548.0 | 2,806.4 | 3,566.0 | +13.94% |
| `max_pw_dist` | 4,742.3 | 2,882.9 | 3,086.4 | 3,570.5 | +13.83% |
| `topo_max_b1_norm` | 5,029.1 | 3,140.3 | 2,789.9 | 3,653.1 | +11.84% |
| `random_matched` | 5,511.1 | 3,685.1 | 3,235.0 | 4,143.7 | 0.00% |

<p align="center">
  <img src="phaseC/phaseC_calibrated_results/fig4_phaseC.png" alt="Phase C Calibrated 3-Task Universality" width="90%">
</p>

---

### Phase D: 7.2× Scale-Up & Middle-Layer Bottleneck ($h_2 > h_3 > h_1$)
*50 matched pools × 1,000 seeds = 50,000 candidates on a 3-hidden-layer fractal INR ($2 \to 64 \to 64 \to 64 \to 1$, $128 \times 128$ anti-aliased Julia fractal, 100% convergence across 900 trained models).*

<p align="center">
  <img src="phaseD/phaseD_scaleup_results/fig5_phaseD.png" alt="Phase D Full-Network Competitor Comparison" width="88%">
</p>

<p align="center">
  <img src="phaseD/phaseD_scaleup_results/fig6_phaseD.png" alt="Phase D Layer-by-Layer Depth Ablation" width="90%">
</p>

---

## Repository Structure

```text
Betti-Init/
├── phaseA/
│   ├── phaseA.py                        # 750-seed orthogonality & 80-seed quadrant runner
│   ├── phaseA_stats.py                  # Spearman/Pearson tests & Figure 1 generator
│   └── phaseA_results/                  # Raw CSV, metadata JSON, fig1_phaseA.{png,pdf}
├── phaseB/
│   ├── phaseB1.py                       # 50 pools x 1,000 seeds (9-way confounder ablation)
│   ├── phaseB1_stats.py                 # Figure 2 generator
│   ├── phaseB1_results/                 # Raw CSV, summary JSON, fig2_phaseB1.{png,pdf}
│   ├── phaseB2.py                       # 50 pools x 500 seeds (17-way mirror-pair symmetry)
│   ├── phaseB2_stats.py                 # Holm-Bonferroni mirror tests & Figure 3 generator
│   └── phaseB2_results/                 # Raw CSV, summary JSON, fig3_phaseB2.{png,pdf}
├── phaseC/
│   ├── phaseC.py                        # 30 pools x 1,000 seeds (3-task calibrated transfer)
│   ├── phaseC_stats.py                  # Paired transfer tests & Figure 4 generator
│   └── phaseC_calibrated_results/       # Raw CSV, summary JSON, fig4_phaseC.{png,pdf}
└── phaseD/
    ├── phaseD.py                        # 50 pools x 1,000 seeds (7.2x scale-up & layer ablation)
    ├── phaseD_stats.py                  # 18-way scoreboard, Holm tests, Figures 5 & 6
    └── phaseD_scaleup_results/          # Raw CSV, summary JSON, fig5_phaseD & fig6_phaseD.{png,pdf}
```

---

## Installation & Reproducibility

### 1. Environment Setup
All experiments were executed in Python using PyTorch (Apple Silicon MPS / CUDA / CPU) and `ripser.py` for multi-core CPU Vietoris–Rips persistent homology.

```bash
git clone [https://github.com/sapun-sunar/Betti-Init.git](https://github.com/sapun-sunar/Betti-Init.git)
cd Betti-Init

python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas scipy matplotlib ripser
```

### 2. Regenerating Manuscript Figures & Statistical Reports (Fast — Uses Saved CSVs)
Every figure (600-DPI `.png` + vector `.pdf`) and Holm–Bonferroni statistical table can be reproduced directly from the included CSV datasets in seconds:

```bash
(cd phaseA && python3 phaseA_stats.py)
(cd phaseB && python3 phaseB1_stats.py && python3 phaseB2_stats.py)
(cd phaseC && python3 phaseC_stats.py)
(cd phaseD && python3 phaseD_stats.py)
```

### 3. Re-Running Full Seed-Screening & Training Experiments from Scratch
> **Note:** Full runs screen 25,000–50,000 candidate seeds per phase and overwrite the corresponding CSVs in `*_results/`.

```bash
(cd phaseA && python3 phaseA.py)
(cd phaseB && python3 phaseB1.py && python3 phaseB2.py)
(cd phaseC && python3 phaseC.py)
(cd phaseD && python3 phaseD.py)
```

---

## Citation

If you use this code or data in your research, please cite:

```bibtex
@unpublished{sunar2026bettiinit,
  title  = {Intrinsic Manifold Topology Governs Nonlinear Convergence in Sinusoidal Implicit Neural Representations},
  author = {Sunar, Sapun},
  year   = {2026},
  note   = {Department of Physics and Mathematics, Arkansas State University. Code: \url{[https://github.com/sapun-sunar/Betti-Init](https://github.com/sapun-sunar/Betti-Init)}}
}
```

---

## Acknowledgments

This work was supported by an undergraduate research grant from the **Arkansas State University Honors College**, which funded the computational hardware used for all experiments. The author thanks **Dr. Johnson** (Department of Physics and Mathematics, Arkansas State University) for serving as faculty mentor and sponsor. Computational implementation, debugging, and manuscript typesetting were assisted by Google Gemini. All experimental designs, empirical verification, and scientific conclusions remain the sole responsibility of the author.