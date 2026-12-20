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
# 1. PHASE D CONFIGURATION (50 POOLS x 1,000 SEEDS, 2->64->64->64->1, 18 METHODS)
# ==============================================================================
CONFIG = {
    "grid_size": 128,                # 128 x 128 = 16,384 points (N > P = 8,577)
    "domain_min": -1.0,
    "domain_max": 1.0,
    "hidden_dim": 64,                # 2 -> 64 -> 64 -> 64 -> 1 (8,577 params)
    "omega_0": 15.0,                 # Frequency multiplier for sine layers
    "learning_rate": 1e-3,           # Adam optimizer learning rate
    "target_loss": 1e-4,             # Convergence threshold: MSE < 1e-4
    "max_steps": 10000,              # Hard step ceiling
    "num_pools": 50,                 # 50 matched pools (journal validation)
    "pool_size": 1000,               # 1,000 candidate seeds per pool (top 0.1%)
    "base_seed": 200000,             # Fresh disjoint range (200000..249999)
    "probe_points": 256,             # Subsampled grid points for Vietoris-Rips
    "eps_floor": 1e-8,               # Numerical guard against zero division
    "julia_c": complex(-0.4, 0.6),   # Calibrated JuliaLog8_w2.8 target
    "julia_max_iter": 8,
    "julia_zoom": 1.15,
    "julia_w_band": 2.8,
    "num_workers": max(1, (os.cpu_count() or 2) - 1),
    "worker_chunksize": 25,
    "output_dir": "phaseD_scaleup_results",
}

INTRINSIC_METRICS = [
    ("max_pw_dist", "pw_dist"),
    ("topo_max_pers", "topo"),
    ("topo_max_b0_norm", "b0_norm"),
    ("topo_max_b1_norm", "b1_norm"),
]

LAYER_SCOPES = ["all", "h1", "h2", "h3"]


# ==============================================================================
# 2. DEVICE & CALIBRATED FRACTAL DATASET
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


def build_julia_target(cfg: dict, device: torch.device):
    coords_1d = torch.linspace(cfg["domain_min"], cfg["domain_max"], cfg["grid_size"], device=device)
    grid_x, grid_y = torch.meshgrid(coords_1d, coords_1d, indexing="xy")
    xy = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    x_np = xy[:, 0].detach().cpu().numpy()
    y_np = xy[:, 1].detach().cpu().numpy()

    z = (cfg["julia_zoom"] * x_np) + 1j * (cfg["julia_zoom"] * y_np)
    nu = np.full(z.shape, float(cfg["julia_max_iter"]), dtype=np.float64)
    active = np.ones(z.shape, dtype=bool)
    escape_radius = 4.0

    for n in range(cfg["julia_max_iter"]):
        z[active] = z[active] ** 2 + cfg["julia_c"]
        abs_z = np.abs(z)
        escaped = active & (abs_z > escape_radius)
        if np.any(escaped):
            nu[escaped] = n + 1.0 - np.log2(np.log2(np.maximum(abs_z[escaped], 1.0 + 1e-12)))
            active[escaped] = False
        if not np.any(active):
            break

    log_nu = np.log1p(np.maximum(nu, 0.0))
    field_np = (0.5 + 0.5 * np.sin(cfg["julia_w_band"] * log_nu)).astype(np.float32)
    target = torch.from_numpy(field_np).unsqueeze(-1).to(device)

    total_pts = xy.shape[0]
    probe_idx = torch.linspace(0, total_pts - 1, cfg["probe_points"], dtype=torch.long, device=device)
    xy_probe_np = xy[probe_idx].detach().cpu().numpy().astype(np.float32)

    return xy, target, xy_probe_np


# ==============================================================================
# 3. SCALED-UP 3-HIDDEN-LAYER SINUSOIDAL INR (2 -> 64 -> 64 -> 64 -> 1)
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


class DeepFractalINR(nn.Module):
    def __init__(self, hidden_dim: int = 64, omega_0: float = 15.0):
        super().__init__()
        self.layer1 = SineLayer(2, hidden_dim, omega_0=omega_0, is_first=True)
        self.layer2 = SineLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False)
        self.layer3 = SineLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False)
        self.output_layer = nn.Linear(hidden_dim, 1)

        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            self.output_layer.weight.uniform_(-bound, bound)
            self.output_layer.bias.zero_()

    def forward_with_layers(self, x: torch.Tensor):
        h1 = self.layer1(x)
        h2 = self.layer2(h1)
        h3 = self.layer3(h2)
        out = self.output_layer(h3)
        return out, h1, h2, h3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_with_layers(x)
        return out


# ==============================================================================
# 4. CPU WORKER POOL FOR PARALLEL 3-LAYER TOPOLOGY (h1, h2, h3, all)
# ==============================================================================
_WORKER_XY_PROBE = None
_WORKER_CFG = None


def _init_topo_worker(xy_probe_np: np.ndarray, cfg: dict):
    global _WORKER_XY_PROBE, _WORKER_CFG
    torch.set_num_threads(1)
    _WORKER_XY_PROBE = torch.from_numpy(xy_probe_np)
    _WORKER_CFG = cfg


def _analyze_single_layer_cloud(cloud: torch.Tensor, eps_floor: float) -> dict:
    pw_dists = torch.cdist(cloud, cloud, p=2).numpy().astype(np.float64)
    n_pts = pw_dists.shape[0]
    triu_idx = np.triu_indices(n_pts, k=1)
    mean_pw_dist = float(np.mean(pw_dists[triu_idx])) if triu_idx[0].size > 0 else 0.0

    diagrams = ripser(pw_dists, maxdim=1, distance_matrix=True)["dgms"]

    def _pers(dgm: np.ndarray) -> float:
        if dgm.size == 0:
            return 0.0
        finite_mask = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
        finite_dgm = dgm[finite_mask]
        if finite_dgm.size == 0:
            return 0.0
        return float(np.sum(np.maximum(0.0, finite_dgm[:, 1] - finite_dgm[:, 0])))

    b0_pers = _pers(diagrams[0])
    b1_pers = _pers(diagrams[1])
    denom = mean_pw_dist + eps_floor
    b0_norm = b0_pers / denom
    b1_norm = b1_pers / denom

    return {
        "pw_dist": mean_pw_dist,
        "b0_norm": b0_norm,
        "b1_norm": b1_norm,
        "topo": b0_norm + b1_norm,
    }


def _worker_evaluate_seed_topology(candidate_seed: int) -> dict:
    torch.manual_seed(candidate_seed)
    np.random.seed(candidate_seed)

    model = DeepFractalINR(
        hidden_dim=_WORKER_CFG["hidden_dim"],
        omega_0=_WORKER_CFG["omega_0"],
    )
    model.eval()
    with torch.no_grad():
        _, h1, h2, h3 = model.forward_with_layers(_WORKER_XY_PROBE)

    m1 = _analyze_single_layer_cloud(h1, _WORKER_CFG["eps_floor"])
    m2 = _analyze_single_layer_cloud(h2, _WORKER_CFG["eps_floor"])
    m3 = _analyze_single_layer_cloud(h3, _WORKER_CFG["eps_floor"])

    rec = {"seed": candidate_seed}
    for key in ["pw_dist", "topo", "b0_norm", "b1_norm"]:
        rec[f"{key}_h1"] = m1[key]
        rec[f"{key}_h2"] = m2[key]
        rec[f"{key}_h3"] = m3[key]
        rec[f"{key}_all"] = m1[key] + m2[key] + m3[key]
    return rec


# ==============================================================================
# 5. MPS GRADIENT SCREENING & 1-PASS-PER-STEP TRAINING
# ==============================================================================
def evaluate_seed_grad_norm(
    candidate_seed: int, xy: torch.Tensor, target: torch.Tensor, cfg: dict, device: torch.device
) -> dict:
    set_all_seeds(candidate_seed, device)
    model = DeepFractalINR(hidden_dim=cfg["hidden_dim"], omega_0=cfg["omega_0"]).to(device)
    criterion = nn.MSELoss()

    model.zero_grad(set_to_none=True)
    loss = criterion(model(xy), target)
    init_loss = float(loss.item())
    loss.backward()

    sq_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq_norm += float(torch.sum(p.grad.detach() ** 2).item())
    return {
        "seed": candidate_seed,
        "init_loss": init_loss,
        "grad_norm": math.sqrt(sq_norm),
    }


def train_from_seed(seed: int, xy: torch.Tensor, target: torch.Tensor, cfg: dict, device: torch.device) -> dict:
    sync_device(device)
    t_start = time.perf_counter()

    set_all_seeds(seed, device)
    model = DeepFractalINR(hidden_dim=cfg["hidden_dim"], omega_0=cfg["omega_0"]).to(device)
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
    return {
        "init_loss": init_loss,
        "final_loss": final_loss,
        "converged": converged,
        "steps_to_converge": steps_to_converge,
        "train_elapsed_sec": time.perf_counter() - t_start,
    }


# ==============================================================================
# 6. MATCHED POOL EXECUTION (18 COMPETITORS WITH PER-POOL TRAINING CACHE)
# ==============================================================================
def run_matched_pool(
    pool_id: int,
    candidate_seeds: list,
    xy: torch.Tensor,
    target: torch.Tensor,
    executor: ProcessPoolExecutor,
    cfg: dict,
    device: torch.device,
) -> list:
    rng = np.random.default_rng(cfg["base_seed"] + pool_id * 997)
    random_seed = int(rng.choice(candidate_seeds))

    # 1. Parallel CPU 3-layer topological screening
    t_topo = time.perf_counter()
    topo_records = list(
        executor.map(_worker_evaluate_seed_topology, candidate_seeds, chunksize=cfg["worker_chunksize"])
    )
    topo_screen_sec = time.perf_counter() - t_topo
    topo_by_seed = {r["seed"]: r for r in topo_records}

    # 2. Extrinsic gradient norm screening on MPS
    sync_device(device)
    t_grad = time.perf_counter()
    grad_records = [evaluate_seed_grad_norm(s, xy, target, cfg, device) for s in candidate_seeds]
    sync_device(device)
    grad_screen_sec = time.perf_counter() - t_grad
    grad_by_seed = {r["seed"]: r for r in grad_records}
    min_grad_seed = min(grad_records, key=lambda x: x["grad_norm"])["seed"]

    # 3. Assemble 18 competitors
    selections = [
        ("random_matched", "none", "random_matched", random_seed, 0.0),
        ("min_grad_norm", "all", "min_grad_norm", min_grad_seed, grad_screen_sec),
    ]
    for metric_name, col_prefix in INTRINSIC_METRICS:
        for scope in LAYER_SCOPES:
            col = f"{col_prefix}_{scope}"
            best_seed = max(topo_records, key=lambda x: x[col])["seed"]
            full_name = f"{metric_name}_{scope}"
            selections.append((metric_name, scope, full_name, best_seed, topo_screen_sec))

    # 4. Train unique seeds once per pool
    train_cache = {}
    pool_rows = []
    for metric_family, layer_scope, method_name, chosen_seed, screen_sec in selections:
        cache_hit = chosen_seed in train_cache
        if not cache_hit:
            train_cache[chosen_seed] = train_from_seed(chosen_seed, xy, target, cfg, device)
        tr = train_cache[chosen_seed]
        tp = topo_by_seed[chosen_seed]
        gr = grad_by_seed[chosen_seed]

        pool_rows.append({
            "pool_id": pool_id,
            "method": method_name,
            "metric_family": metric_family,
            "layer_scope": layer_scope,
            "selected_seed": chosen_seed,
            "cache_hit": cache_hit,
            "screen_elapsed_sec": round(screen_sec, 4),
            "train_elapsed_sec": round(tr["train_elapsed_sec"], 4),
            "converged": tr["converged"],
            "steps_to_converge": tr["steps_to_converge"],
            "init_loss": round(gr["init_loss"], 6),
            "grad_norm": round(gr["grad_norm"], 6),
            "final_loss": round(tr["final_loss"], 8),
            "topo_all": round(tp["topo_all"], 6),
            "b0_norm_all": round(tp["b0_norm_all"], 6),
            "b1_norm_all": round(tp["b1_norm_all"], 6),
            "pw_dist_all": round(tp["pw_dist_all"], 6),
        })

    return pool_rows


# ==============================================================================
# 7. MAIN EXECUTION WITH INCREMENTAL CSV CHECKPOINTING
# ==============================================================================
def main():
    device = get_device()
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phaseD_scaleup_runs.csv"
    json_path = out_dir / "phaseD_summary.json"

    probe_model = DeepFractalINR(CONFIG["hidden_dim"], CONFIG["omega_0"])
    n_params = sum(p.numel() for p in probe_model.parameters())

    print(
        f"Phase D Scale-Up & Layer Ablation | 2->64->64->64->1 ({n_params:,} params) | "
        f"128x128 JuliaLog8_w2.8 | {CONFIG['num_pools']} Pools x {CONFIG['pool_size']} Seeds | "
        f"18 Competitors | Train: {device} | CPU Ripser workers: {CONFIG['num_workers']}"
    )
    xy, target, xy_probe_np = build_julia_target(CONFIG, device)

    warmup = DeepFractalINR(CONFIG["hidden_dim"], CONFIG["omega_0"]).to(device)
    _ = warmup(xy).sum().backward()
    sync_device(device)

    t_global = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=CONFIG["num_workers"],
        initializer=_init_topo_worker,
        initargs=(xy_probe_np, CONFIG),
    ) as executor:
        _ = list(executor.map(_worker_evaluate_seed_topology, [0] * CONFIG["num_workers"]))

        for pool_id in range(CONFIG["num_pools"]):
            start_s = CONFIG["base_seed"] + pool_id * CONFIG["pool_size"]
            pool_seeds = list(range(start_s, start_s + CONFIG["pool_size"]))

            t_pool = time.perf_counter()
            pool_rows = run_matched_pool(pool_id, pool_seeds, xy, target, executor, CONFIG, device)
            pool_sec = time.perf_counter() - t_pool

            write_header = pool_id == 0
            with csv_path.open("w" if write_header else "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(pool_rows[0].keys()))
                if write_header:
                    writer.writeheader()
                writer.writerows(pool_rows)

            unique_trained = sum(1 for r in pool_rows if not r["cache_hit"])
            by_m = {r["method"]: r["steps_to_converge"] if r["converged"] else "NO_C" for r in pool_rows}

            print(
                f"Pool {pool_id:02d} ({pool_sec:5.1f}s, {unique_trained:2d}/18 trained) | "
                f"Rand:{str(by_m['random_matched']):>5} | Grad:{str(by_m['min_grad_norm']):>5} | "
                f"PW_all:{str(by_m['max_pw_dist_all']):>5} | Topo_all:{str(by_m['topo_max_pers_all']):>5} | "
                f"b0(h1/h2/h3):{by_m['topo_max_b0_norm_h1']}/{by_m['topo_max_b0_norm_h2']}/{by_m['topo_max_b0_norm_h3']}"
            )

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_min": round((time.perf_counter() - t_global) / 60.0, 2),
        "n_params": n_params,
        "config": {k: (str(v) if isinstance(v, complex) else v) for k, v in CONFIG.items()},
    }
    with json_path.open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nPhase D completed in {meta['total_wall_min']:.2f} minutes.")
    print(f"Saved dataset to: {csv_path}")
    print("Now run: python3 phaseD_stats.py")


if __name__ == "__main__":
    main()