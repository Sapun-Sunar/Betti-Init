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
# 1. PHASE B2 CONFIGURATION (50 POOLS x 500 SEEDS = 25,000 CANDIDATES, 17 METHODS)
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
    "num_pools": 50,                 # 50 matched pools
    "pool_size": 500,                # 500 candidate seeds per pool (top/bottom 0.2%)
    "base_seed": 80000,              # Disjoint from Phase 2, Phase A, and Phase B1
    "probe_points": 256,             # Subsampled grid points for Vietoris-Rips
    "eps_floor": 1e-8,               # Numerical guard against zero division
    "num_workers": max(1, (os.cpu_count() or 2) - 1),
    "worker_chunksize": 25,          # Batch seeds per IPC call
    "output_dir": "phaseB2_bidirectional_results",
}

METHODS = [
    "random_matched",
    "max_pw_dist",
    "min_pw_dist",
    "max_act_var",
    "min_act_var",
    "topo_max_pers",
    "topo_min_pers",
    "topo_max_b0_norm",
    "topo_min_b0_norm",
    "topo_max_b1_norm",
    "topo_min_b1_norm",
    "min_grad_norm",
    "max_grad_norm",
    "min_init_loss",
    "max_init_loss",
    "hybrid_oracle",
    "anti_hybrid_oracle",
]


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
    xy_probe_dev = xy[probe_idx]
    xy_probe_np = xy_probe_dev.detach().cpu().numpy().astype(np.float32)

    return xy, intensity, xy_probe_dev, xy_probe_np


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
    denom = mean_pw_dist + eps_floor
    b0_norm = b0_pers / denom
    b1_norm = b1_pers / denom
    norm_pers = b0_norm + b1_norm

    return {
        "b0_pers": b0_pers,
        "b1_pers": b1_pers,
        "b0_norm": b0_norm,
        "b1_norm": b1_norm,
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

    return {
        "seed": candidate_seed,
        "topo_score": m1["norm_pers"] + m2["norm_pers"],
        "b0_norm_score": m1["b0_norm"] + m2["b0_norm"],
        "b1_norm_score": m1["b1_norm"] + m2["b1_norm"],
        "pw_dist_score": m1["mean_pw_dist"] + m2["mean_pw_dist"],
        "act_var_score": m1["act_var"] + m2["act_var"],
        "h1": m1,
        "h2": m2,
    }


# ==============================================================================
# 5. MPS/GPU SCREENING & 1-PASS-PER-STEP TRAINING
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


def benchmark_spread_only_screen(
    candidate_seeds: list, xy_probe_dev: torch.Tensor, cfg: dict, device: torch.device
) -> float:
    n_pts = xy_probe_dev.shape[0]
    triu_mask = torch.triu(torch.ones((n_pts, n_pts), dtype=torch.bool, device=device), diagonal=1)

    sync_device(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in candidate_seeds:
            set_all_seeds(s, device)
            model = PolarPetalINR(hidden_dim=cfg["hidden_dim"], omega_0=cfg["omega_0"]).to(device)
            _, h1, h2 = model.forward_with_layers(xy_probe_dev)
            _ = h1.var(dim=0, unbiased=False).mean() + h2.var(dim=0, unbiased=False).mean()
            _ = torch.cdist(h1, h1, p=2)[triu_mask].mean() + torch.cdist(h2, h2, p=2)[triu_mask].mean()
    sync_device(device)
    return time.perf_counter() - t0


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
        "init_loss": init_loss,
        "final_loss": final_loss,
        "converged": converged,
        "steps_to_converge": steps_to_converge,
        "train_elapsed_sec": t_train_end - t_train_start,
    }


# ==============================================================================
# 6. MATCHED POOL EXECUTION ACROSS ALL 17 COMPETITORS (WITH SEED TRAINING CACHE)
# ==============================================================================
def run_matched_pool(
    pool_id: int,
    candidate_seeds: list,
    xy: torch.Tensor,
    target: torch.Tensor,
    xy_probe_dev: torch.Tensor,
    executor: ProcessPoolExecutor,
    cfg: dict,
    device: torch.device,
) -> list:
    rng = np.random.default_rng(cfg["base_seed"] + pool_id * 997)
    random_seed = int(rng.choice(candidate_seeds))

    # Extrinsic scan (init_loss & grad_norm)
    sync_device(device)
    t_lg = time.perf_counter()
    lg_records = [evaluate_seed_init_loss_and_grad(s, xy, target, cfg, device) for s in candidate_seeds]
    sync_device(device)
    loss_grad_screen_sec = time.perf_counter() - t_lg

    # Standalone spread confounder timing (zero ripser)
    spread_screen_sec = benchmark_spread_only_screen(candidate_seeds, xy_probe_dev, cfg, device)

    # Parallel intrinsic topology scan
    t_topo = time.perf_counter()
    topo_records = list(
        executor.map(_worker_evaluate_seed_topology, candidate_seeds, chunksize=cfg["worker_chunksize"])
    )
    topo_screen_sec = time.perf_counter() - t_topo

    lg_records.sort(key=lambda x: x["seed"])
    topo_records.sort(key=lambda x: x["seed"])
    lg_by_seed = {r["seed"]: r for r in lg_records}
    topo_by_seed = {r["seed"]: r for r in topo_records}

    # Hybrid vs Anti-Hybrid rank scores
    n = len(candidate_seeds)
    topo_arr = np.array([r["topo_score"] for r in topo_records], dtype=np.float64)
    grad_arr = np.array([r["grad_norm"] for r in lg_records], dtype=np.float64)

    topo_ranks = np.empty(n, dtype=np.int64)
    topo_ranks[np.argsort(topo_arr, kind="mergesort")] = np.arange(n)

    neg_grad_ranks = np.empty(n, dtype=np.int64)
    neg_grad_ranks[np.argsort(-grad_arr, kind="mergesort")] = np.arange(n)

    joint_ranks = topo_ranks + neg_grad_ranks
    hybrid_seed = topo_records[int(np.argmax(joint_ranks))]["seed"]
    anti_hybrid_seed = topo_records[int(np.argmin(joint_ranks))]["seed"]

    selections = [
        ("random_matched", random_seed, 0.0),
        ("max_pw_dist", max(topo_records, key=lambda x: x["pw_dist_score"])["seed"], spread_screen_sec),
        ("min_pw_dist", min(topo_records, key=lambda x: x["pw_dist_score"])["seed"], spread_screen_sec),
        ("max_act_var", max(topo_records, key=lambda x: x["act_var_score"])["seed"], spread_screen_sec),
        ("min_act_var", min(topo_records, key=lambda x: x["act_var_score"])["seed"], spread_screen_sec),
        ("topo_max_pers", max(topo_records, key=lambda x: x["topo_score"])["seed"], topo_screen_sec),
        ("topo_min_pers", min(topo_records, key=lambda x: x["topo_score"])["seed"], topo_screen_sec),
        ("topo_max_b0_norm", max(topo_records, key=lambda x: x["b0_norm_score"])["seed"], topo_screen_sec),
        ("topo_min_b0_norm", min(topo_records, key=lambda x: x["b0_norm_score"])["seed"], topo_screen_sec),
        ("topo_max_b1_norm", max(topo_records, key=lambda x: x["b1_norm_score"])["seed"], topo_screen_sec),
        ("topo_min_b1_norm", min(topo_records, key=lambda x: x["b1_norm_score"])["seed"], topo_screen_sec),
        ("min_grad_norm", min(lg_records, key=lambda x: x["grad_norm"])["seed"], loss_grad_screen_sec),
        ("max_grad_norm", max(lg_records, key=lambda x: x["grad_norm"])["seed"], loss_grad_screen_sec),
        ("min_init_loss", min(lg_records, key=lambda x: x["init_loss"])["seed"], loss_grad_screen_sec),
        ("max_init_loss", max(lg_records, key=lambda x: x["init_loss"])["seed"], loss_grad_screen_sec),
        ("hybrid_oracle", hybrid_seed, loss_grad_screen_sec + topo_screen_sec),
        ("anti_hybrid_oracle", anti_hybrid_seed, loss_grad_screen_sec + topo_screen_sec),
    ]

    train_cache = {}
    pool_rows = []

    for method, chosen_seed, screen_sec in selections:
        start_iso = datetime.now(timezone.utc).isoformat()
        cache_hit = chosen_seed in train_cache
        if not cache_hit:
            train_cache[chosen_seed] = train_from_seed(chosen_seed, xy, target, cfg, device)
        train_res = train_cache[chosen_seed]
        end_iso = datetime.now(timezone.utc).isoformat()

        total_elapsed = screen_sec + train_res["train_elapsed_sec"]
        lg_info = lg_by_seed[chosen_seed]
        tp_info = topo_by_seed[chosen_seed]
        h1, h2 = tp_info["h1"], tp_info["h2"]

        pool_rows.append({
            "pool_id": pool_id,
            "method": method,
            "selected_seed": chosen_seed,
            "cache_hit": cache_hit,
            "start_time_utc": start_iso,
            "end_time_utc": end_iso,
            "screen_elapsed_sec": round(screen_sec, 6),
            "train_elapsed_sec": round(train_res["train_elapsed_sec"], 6),
            "elapsed_sec": round(total_elapsed, 6),
            "converged": train_res["converged"],
            "steps_to_converge": train_res["steps_to_converge"],
            "init_loss": lg_info["init_loss"],
            "grad_norm": lg_info["grad_norm"],
            "final_loss": train_res["final_loss"],
            "topo_score": round(tp_info["topo_score"], 6),
            "b0_norm_score": round(tp_info["b0_norm_score"], 6),
            "b1_norm_score": round(tp_info["b1_norm_score"], 6),
            "pw_dist_score": round(tp_info["pw_dist_score"], 6),
            "act_var_score": round(tp_info["act_var_score"], 6),
            "h1_norm_pers": round(h1["norm_pers"], 6),
            "h2_norm_pers": round(h2["norm_pers"], 6),
            "h1_b0_norm": round(h1["b0_norm"], 6),
            "h1_b1_norm": round(h1["b1_norm"], 6),
            "h2_b0_norm": round(h2["b0_norm"], 6),
            "h2_b1_norm": round(h2["b1_norm"], 6),
            "h1_act_var": round(h1["act_var"], 6),
            "h2_act_var": round(h2["act_var"], 6),
            "h1_mean_pw_dist": round(h1["mean_pw_dist"], 6),
            "h2_mean_pw_dist": round(h2["mean_pw_dist"], 6),
        })

    return pool_rows


def summarize_by_method(rows: list) -> dict:
    out = {}
    for m in METHODS:
        m_rows = [r for r in rows if r["method"] == m]
        conv = [r for r in m_rows if r["converged"]]
        conv_steps = [r["steps_to_converge"] for r in conv if r["steps_to_converge"] is not None]
        out[m] = {
            "total_pools": len(m_rows),
            "num_converged": len(conv),
            "convergence_rate": len(conv) / len(m_rows) if m_rows else 0.0,
            "converged_steps_mean": float(np.mean(conv_steps)) if conv_steps else None,
            "converged_steps_median": float(np.median(conv_steps)) if conv_steps else None,
            "converged_steps_std": float(np.std(conv_steps)) if conv_steps else None,
            "screen_time_mean": float(np.mean([r["screen_elapsed_sec"] for r in m_rows])),
            "train_time_mean": float(np.mean([r["train_elapsed_sec"] for r in m_rows])),
            "total_time_mean": float(np.mean([r["elapsed_sec"] for r in m_rows])),
        }
    return out


# ==============================================================================
# 7. MAIN EXECUTION WITH INCREMENTAL CSV CHECKPOINTING
# ==============================================================================
def main():
    device = get_device()
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phaseB2_bidirectional_runs.csv"
    json_path = out_dir / "phaseB2_summary.json"

    print(
        f"Phase B2 Bidirectional Symmetry Test | 50 Pools x 500 Seeds | 17 Competitors | "
        f"Train: {device} | CPU Ripser workers: {CONFIG['num_workers']}"
    )
    xy, target, xy_probe_dev, xy_probe_np = build_polar_petal_dataset(CONFIG, device)

    warmup_model = PolarPetalINR(CONFIG["hidden_dim"], CONFIG["omega_0"]).to(device)
    _ = warmup_model(xy).sum().backward()
    sync_device(device)

    all_rows = []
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
            pool_rows = run_matched_pool(
                pool_id, pool_seeds, xy, target, xy_probe_dev, executor, CONFIG, device
            )
            pool_sec = time.perf_counter() - t_pool
            all_rows.extend(pool_rows)

            write_header = pool_id == 0
            mode = "w" if write_header else "a"
            with csv_path.open(mode, newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(pool_rows[0].keys()))
                if write_header:
                    writer.writeheader()
                writer.writerows(pool_rows)

            by_m = {r["method"]: r for r in pool_rows}
            unique_trained = sum(1 for r in pool_rows if not r["cache_hit"])

            def _fmt(m):
                r = by_m[m]
                return f"{r['steps_to_converge']:4d}" if r["converged"] else "NO_C"

            print(
                f"Pool {pool_id:02d} ({pool_sec:5.1f}s, {unique_trained:2d}/17 trained) | "
                f"PW:{_fmt('max_pw_dist')}/{_fmt('min_pw_dist')} | "
                f"Topo:{_fmt('topo_max_pers')}/{_fmt('topo_min_pers')} | "
                f"b1:{_fmt('topo_max_b1_norm')}/{_fmt('topo_min_b1_norm')} | "
                f"Grad:{_fmt('min_grad_norm')}/{_fmt('max_grad_norm')} | "
                f"Hyb:{_fmt('hybrid_oracle')}/{_fmt('anti_hybrid_oracle')}"
            )

    summary = summarize_by_method(all_rows)
    with json_path.open("w") as f:
        json.dump(
            {
                "config": CONFIG,
                "total_wall_sec": round(time.perf_counter() - t_global, 2),
                "summary_by_method": summary,
            },
            f,
            indent=2,
        )

    print(f"\nCompleted in {(time.perf_counter() - t_global)/60.0:.2f} minutes.")
    print(f"Saved dataset to: {csv_path}")
    print("Now run: python3 phaseB2_stats.py")


if __name__ == "__main__":
    main()