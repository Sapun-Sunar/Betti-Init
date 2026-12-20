### Phase C (Uncalibrated) — Regime Dependence (Lazy vs. Feature-Learning):
When Tasks 2 and 3 were 30–45x too easy (< 200 steps), the network stayed in the lazy/NTK regime and high-persistence manifolds hurt by ~13% while calm low-gradient seeds won. Initialization geometry is regime-dependent.

### Phase C (Calibrated) — Zero-Label Universality (30,000 seeds across 3 hard tasks):
Once all three tasks lived in the nonlinear feature-learning regime (3,000–5,500 steps), target-blind topo_max_pers (+19.35%) and topo_max_b0_norm (+19.32%) held steady across all three symmetry groups—beating both max_pw_dist (+13.83%, which collapsed to +4.59% on Task 3) and the task-specific min_grad_norm_oracle (+13.94%), and standing as the only Holm-significant winners over random on the calibrated spiral.