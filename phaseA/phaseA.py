import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from ripser import ripser


# ==============================================================================
# 1. PHASE A CONFIGURATION (750 RAW SEEDS, 4 QUADRANTS x 20 RANDOM TRAININGS = 80)
# ==============================================================================
CONFIG = {
    "grid_size": 64,                 # 64 x 64 = 4,096 spatial coordinates
    "domain_min": -1.0,
    "domain_max": 1.0,
    "petal_a": 0.5,                  # R(phi) = a + b * cos(k * phi)
    "petal_b": 0.25,
    "petal_k": 5,
    "radial_sharpness": 25.0,        # I(x, y) = exp(-25 * (r - R(phi))^2)
    "hidden_dim": 32,                # Architecture: 2 -> 32 -> 32 -> 1
    "omega_0": 15.0,                 # Frequency multiplier for sine layers
    "learning_rate": 1e-3,           # Adam optimizer learning rate
    "target_loss": 1e-4,             # Convergence threshold: MSE < 1e-4
    "max_steps": 8000,               # Maximum optimizer steps per run
    "num_raw_seeds": 750,            # Full distribution for Spearman orthogonality
    "base_seed": 20000,              # Disjoint from Phase 2 (10000..14999)
    "seeds_per_quadrant": 20,        # 4 quadrants x 20 = 80 trained seeds
    "sampling_rng_seed": 42,         # Reproducible random-within-quadrant draw
    "probe_points": 256,             # Subsampled grid points for Vietoris-Rips
    "eps_floor": 1e-8,               # Numerical guard against zero division
    "num_workers": max(1, (os.cpu_count() or 2) - 1),
    "output_dir": "phaseA_results",
}


# ==============================================================================
# 2. DEVICE & DATASET SETUP
# ==============================================================================
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def set_all_seeds(seed: int, device: torch.device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def build_polar_petal_dataset(cfg: dict, device: torch.device):
    coords_1d = torch.linspace(cfg["domain_min"], cfg["domain_max"], cfg["grid_size"], device=device)
    grid_x, grid_y = torch.meshgrid(coords_1d, coords_1d, indexing="xy")
    xy = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    r = torch.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    phi = torch.atan2(xy[:, 1], xy[:, 0])
    r_petal = cfg["petal_a"] + cfg["petal_b"] * torch.cos(cfg["petal_k"] * phi)
    intensity = torch.exp(-cfg["radial_sharpness"] * (r - r_petal) ** 2).unsqueeze(-1)

    total_pts = xy.shape[0]
    probe_idx = torch.linspace(0, total_pts - 1, cfg["probe_points"], dtype=torch.long, device=device)
    xy_probe_np = xy[probe_idx].detach().cpu().numpy().astype(np.float32)

    return xy, intensity, xy_probe_np


# ==============================================================================
# 3. SINUSOIDAL INR ARCHITECTURE (2 -> 32 -> 32 -> 1)
# ==============================================================================
class SineLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, omega_0: float, is_first: bool = False):
        super().__init__()
        self.in_features = in_features
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = math.sqrt(6.0 / self.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class PolarPetalINR(nn.Module):
    def __init__(self, hidden_dim: int = 32, omega_0: float = 15.0):
        super().__init__()
        self.layer1 = SineLayer(2, hidden_dim, omega_0=omega_0, is_first=True)
        self.layer2 = SineLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False)
        self.output_layer = nn.Linear(hidden_dim, 1)

        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            self.output_layer.weight.uniform_(-bound, bound)
            self.output_layer.bias.zero_()

    def forward_with_layers(self, x: torch.Tensor):
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        out = self.output_layer(h2)
        return out, h1, h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_layers(x)
        return out


# ==============================================================================
# 4. CPU WORKER POOL FOR PARALLEL PER-LAYER PERSISTENT HOMOLOGY
# ==============================================================================
_WORKER_XY_PROBE = None
_WORKER_CFG = None


def _init_topo_worker(xy_probe_np: np.ndarray, cfg: dict):
    global _WORKER_XY_PROBE, _WORKER_CFG
    torch.set_num_threads(1)
    _WORKER_XY_PROBE = torch.from_numpy(xy_probe_np)
    _WORKER_CFG = cfg


def _analyze_single_layer_cloud(cloud: torch.Tensor, eps_floor: float) -> dict:
    act_var = float(torch.var(cloud, dim=0, unbiased=False).mean().item())
    pw_dists = torch.cdist(cloud, cloud, p=2).numpy().astype(np.float64)
    n_pts = pw_dists.shape[0]
    triu_idx = np.triu_indices(n_pts, k=1)
    mean_pw_dist = float(np.mean(pw_dists[triu_idx])) if triu_idx[0].size > 0 else 0.0

    diagrams = ripser(pw_dists, maxdim=1, distance_matrix=True)["dgms"]

    def _stats(dgm: np.ndarray):
        if dgm.size == 0:
            return 0.0, 0
        finite_mask = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
        finite_dgm = dgm[finite_mask]
        if finite_dgm.size == 0:
            return 0.0, 0
        lifetimes = np.maximum(0.0, finite_dgm[:, 1] - finite_dgm[:, 0])
        return float(np.sum(lifetimes)), int(finite_dgm.shape[0])

    b0_pers, b0_count = _stats(diagrams[0])
    b1_pers, b1_count = _stats(diagrams[1])
    total_pers = b0_pers + b1_pers
    norm_pers = total_pers / (mean_pw_dist + eps_floor)

    return {
        "b0_pers": b0_pers,
        "b1_pers": b1_pers,
        "total_pers": total_pers,
        "b0_count": b0_count,
        "b1_count": b1_count,
        "act_var": act_var,
        "mean_pw_dist": mean_pw_dist,
        "norm_pers": norm_pers,
    }


def _worker_evaluate_seed_topology(candidate_seed: int) -> dict:
    torch.manual_seed(candidate_seed)
    np.random.seed(candidate_seed)

    model = PolarPetalINR(
        hidden_dim=_WORKER_CFG["hidden_dim"],
        omega_0=_WORKER_CFG["omega_0"],
    )
    model.eval()
    with torch.no_grad():
        _, h1, h2 = model.forward_with_layers(_WORKER_XY_PROBE)

    m1 = _analyze_single_layer_cloud(h1, _WORKER_CFG["eps_floor"])
    m2 = _analyze_single_layer_cloud(h2, _WORKER_CFG["eps_floor"])
    joint_norm_score = m1["norm_pers"] + m2["norm_pers"]

    return {
        "seed": candidate_seed,
        "topo_score": joint_norm_score,
        "h1": m1,
        "h2": m2,
    }


# ==============================================================================
# 5. EXTRINSIC SCREENING & 1-PASS-PER-STEP TRAINING ON MPS/GPU
# ==============================================================================
def evaluate_seed_init_loss_and_grad(
    candidate_seed: int, xy: torch.Tensor, target: torch.Tensor, cfg: dict, device: torch.device
) -> dict:
    set_all_seeds(candidate_seed, device)
    model = PolarPetalINR(hidden_dim=cfg["hidden_dim"], omega_0=cfg["omega_0"]).to(device)
    criterion = nn.MSELoss()

    model.zero_grad(set_to_none=True)
    pred = model(xy)
    loss = criterion(pred, target)
    init_loss = float(loss.item())
    loss.backward()

    sq_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq_norm += float(torch.sum(p.grad.detach() ** 2).item())
    grad_norm = math.sqrt(sq_norm)

    return {
        "seed": candidate_seed,
        "init_loss": init_loss,
        "grad_norm": grad_norm,
    }


def train_from_seed(seed: int, xy: torch.Tensor, target: torch.Tensor, cfg: dict, device: torch.device) -> dict:
    sync_device(device)
    t_train_start = time.perf_counter()

    set_all_seeds(seed, device)
    model = PolarPetalINR(hidden_dim=cfg["hidden_dim"], omega_0=cfg["omega_0"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.MSELoss()

    loss = criterion(model(xy), target)
    init_loss = float(loss.item())
    final_loss = init_loss

    converged = False
    steps_to_converge = None

    if init_loss < cfg["target_loss"]:
        converged = True
        steps_to_converge = 0
    else:
        for step in range(1, cfg["max_steps"] + 1):
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss = criterion(model(xy), target)
            post_loss = float(loss.item())
            final_loss = post_loss

            if post_loss < cfg["target_loss"]:
                converged = True
                steps_to_converge = step
                break

    sync_device(device)
    t_train_end = time.perf_counter()

    return {
        "final_loss": final_loss,
        "converged": converged,
        "steps_to_converge": steps_to_converge,
        "train_elapsed_sec": t_train_end - t_train_start,
    }


# ==============================================================================
# 6. MAIN EXECUTION: 750-SEED SCAN + 4-QUADRANT RANDOM SAMPLING (80 TRAININGS)
# ==============================================================================
def main():
    device = get_device()
    print(
        f"Phase A Orthogonality Collector | Raw seeds: {CONFIG['num_raw_seeds']} | "
        f"Trained: {4 * CONFIG['seeds_per_quadrant']} (20/quadrant) | "
        f"Device: {device} | CPU workers: {CONFIG['num_workers']}"
    )
    xy, target, xy_probe_np = build_polar_petal_dataset(CONFIG, device)

    # Warmup GPU/MPS
    warmup_model = PolarPetalINR(CONFIG["hidden_dim"], CONFIG["omega_0"]).to(device)
    _ = warmup_model(xy).sum().backward()
    sync_device(device)

    all_seeds = list(range(CONFIG["base_seed"], CONFIG["base_seed"] + CONFIG["num_raw_seeds"]))

    # Step 1: Extrinsic scan (init_loss & grad_norm) across all 750 seeds
    print("1/3 Scanning extrinsic init_loss and grad_norm across 750 seeds...")
    sync_device(device)
    t0 = time.perf_counter()
    lg_records = [evaluate_seed_init_loss_and_grad(s, xy, target, CONFIG, device) for s in all_seeds]
    sync_device(device)
    lg_sec = time.perf_counter() - t0
    print(f"    Done in {lg_sec:.2f}s.")

    # Step 2: Intrinsic topology scan in parallel across CPU cores
    print("2/3 Scanning intrinsic per-layer topology across 750 seeds in parallel...")
    t1 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=CONFIG["num_workers"],
        initializer=_init_topo_worker,
        initargs=(xy_probe_np, CONFIG),
    ) as executor:
        topo_records = list(executor.map(_worker_evaluate_seed_topology, all_seeds))
    topo_records.sort(key=lambda x: x["seed"])
    topo_sec = time.perf_counter() - t1
    print(f"    Done in {topo_sec:.2f}s.")

    # Merge records and compute median split for the 4 quadrants
    grad_vals = np.array([r["grad_norm"] for r in lg_records], dtype=np.float64)
    topo_vals = np.array([r["topo_score"] for r in topo_records], dtype=np.float64)
    med_grad = float(np.median(grad_vals))
    med_topo = float(np.median(topo_vals))

    rows_by_seed = {}
    quadrant_buckets = {
        "Q1_HighTopo_LowGrad": [],
        "Q2_HighTopo_HighGrad": [],
        "Q3_LowTopo_LowGrad": [],
        "Q4_LowTopo_HighGrad": [],
    }

    for lg, tp in zip(lg_records, topo_records):
        seed = lg["seed"]
        high_topo = tp["topo_score"] >= med_topo
        low_grad = lg["grad_norm"] < med_grad

        if high_topo and low_grad:
            quad = "Q1_HighTopo_LowGrad"
        elif high_topo and not low_grad:
            quad = "Q2_HighTopo_HighGrad"
        elif not high_topo and low_grad:
            quad = "Q3_LowTopo_LowGrad"
        else:
            quad = "Q4_LowTopo_HighGrad"

        quadrant_buckets[quad].append(seed)
        h1, h2 = tp["h1"], tp["h2"]

        rows_by_seed[seed] = {
            "seed": seed,
            "quadrant": quad,
            "trained": False,
            "init_loss": lg["init_loss"],
            "grad_norm": lg["grad_norm"],
            "topo_score": round(tp["topo_score"], 6),
            "h1_norm_pers": round(h1["norm_pers"], 6),
            "h2_norm_pers": round(h2["norm_pers"], 6),
            "h1_b0_pers": round(h1["b0_pers"], 6),
            "h1_b1_pers": round(h1["b1_pers"], 6),
            "h2_b0_pers": round(h2["b0_pers"], 6),
            "h2_b1_pers": round(h2["b1_pers"], 6),
            "h1_b0_count": h1["b0_count"],
            "h1_b1_count": h1["b1_count"],
            "h2_b0_count": h2["b0_count"],
            "h2_b1_count": h2["b1_count"],
            "h1_act_var": round(h1["act_var"], 6),
            "h2_act_var": round(h2["act_var"], 6),
            "h1_mean_pw_dist": round(h1["mean_pw_dist"], 6),
            "h2_mean_pw_dist": round(h2["mean_pw_dist"], 6),
            "converged": None,
            "steps_to_converge": None,
            "final_loss": None,
            "train_elapsed_sec": None,
        }

    # Step 3: Randomly sample 20 seeds per quadrant (80 total) and train
    rng = np.random.default_rng(CONFIG["sampling_rng_seed"])
    selected_to_train = []
    for quad, seeds_in_q in quadrant_buckets.items():
        k = min(CONFIG["seeds_per_quadrant"], len(seeds_in_q))
        chosen = rng.choice(seeds_in_q, size=k, replace=False).tolist()
        selected_to_train.extend((quad, int(s)) for s in chosen)

    print(f"3/3 Training {len(selected_to_train)} stratified random seeds (20 per quadrant)...")
    t_train_all = time.perf_counter()
    for idx, (quad, seed) in enumerate(selected_to_train, start=1):
        res = train_from_seed(seed, xy, target, CONFIG, device)
        row = rows_by_seed[seed]
        row["trained"] = True
        row["converged"] = res["converged"]
        row["steps_to_converge"] = res["steps_to_converge"]
        row["final_loss"] = res["final_loss"]
        row["train_elapsed_sec"] = round(res["train_elapsed_sec"], 6)

        status = f"{res['steps_to_converge']:4d} steps" if res["converged"] else "NO_CONV   "
        print(
            f"    [{idx:02d}/{len(selected_to_train)}] {quad:<20} | Seed {seed} | "
            f"{status} | Time: {res['train_elapsed_sec']:.2f}s"
        )

    total_train_sec = time.perf_counter() - t_train_all

    # Save CSV and metadata JSON
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phaseA_750seeds_80trained.csv"
    ordered_rows = [rows_by_seed[s] for s in all_seeds]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ordered_rows)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "config": CONFIG,
        "median_grad_norm": med_grad,
        "median_topo_score": med_topo,
        "quadrant_counts_all_750": {q: len(v) for q, v in quadrant_buckets.items()},
        "timing_sec": {
            "extrinsic_scan_750": round(lg_sec, 3),
            "intrinsic_topo_scan_750": round(topo_sec, 3),
            "training_80_seeds": round(total_train_sec, 3),
        },
    }
    meta_path = out_dir / "phaseA_metadata.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved 750-seed dataset to: {csv_path}")
    print(f"Saved metadata to:         {meta_path}")


if __name__ == "__main__":
    main()