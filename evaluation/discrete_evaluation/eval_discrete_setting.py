import copy
import csv
import os
import re
import sys

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf


REPO_DIR = "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from bridge.data.metrics import compute_distance_boundary_metrics
from bridge.runners.config_getters import get_train_and_test_datasets
from bridge.trainer_tsbm import TSBM_Spline


# -------------------------------------------------------------------------
# The saved files look like: net_f_005_0010000.ckpt
# Here, n=5 and step=10000.
# -------------------------------------------------------------------------

RUNS = {
    "tsbm_gaussian_sb": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_discrete_toy_tsbm_T1_no_anneal/gaussian_sb_tsbm_T1p0_coststd0p05_noanneal",
    "gsbm_gaussian_sb": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_discrete_toy_gsbm_T1_no_anneal/gaussian_sb_gsbm_T1p0_coststd0p05_noanneal",
    "tsbm_gaussian_gen": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_discrete_gaussian_gen_T2/gaussian_generalized_tsbm_T2p0_sigma2p0_coststd0p05_noanneal",
    "gsbm_gaussian_gen": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_discrete_gaussian_gen_T2/gaussian_generalized_gsbm_T2p0_sigma2p0_coststd0p05_noanneal_nowd",
    "tsbm_gaussian_gen_1imf": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_discrete_gaussian_gen_T2/gaussian_generalized_tsbm_T2p0_sigma2p0_coststd0p05_noanneal",
    "tsbm_gaussian_gen_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gaussian_gen_new_sigma_0p2/gaussian_gen_fb_no_cv",
}

CHOSEN_CKPTS = {
    "tsbm_gaussian_sb": {"f": 4, "b": 4},
    "gsbm_gaussian_sb": {"f": 4, "b": 5},
    "tsbm_gaussian_gen": {"f": 4, "b": 5},
    "gsbm_gaussian_gen": {"f": 4, "b": 5},
    "tsbm_gaussian_gen_1imf": {"f":1, "b": 1},
    "tsbm_gaussian_gen_no_cv": {"f":1, "b": 1},
}


DEFAULT_CKPT_STEP = 10000
TEST_DATASET_SIZE = 2048
SEED = 0
N_EVAL_SEEDS = 8

SAVE_RESULTS_TO = os.path.join(os.path.dirname(__file__), "discrete_eval_results.csv")
SAVE_SUMMARY_TO = os.path.join(os.path.dirname(__file__), "discrete_eval_summary.csv")

def checkpoint_name(prefix, direction, n, step):
    return f"{prefix}_{direction}_{n:03d}_{step:07d}.ckpt"


def checkpoint_path(run_dir, prefix, direction, n, step):
    return os.path.join(run_dir, "checkpoints", checkpoint_name(prefix, direction, n, step))


def available_checkpoint_pairs(run_dir, direction):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    pattern = re.compile(rf"^net_{direction}_(\d+)_(\d+)\.ckpt$")

    pairs = []
    for name in os.listdir(ckpt_dir):
        match = pattern.match(name)
        if match is not None:
            n = int(match.group(1))
            step = int(match.group(2))
            pairs.append((n, step))

    return sorted(pairs)


def choose_step(run_dir, direction, n, step):
    wanted = checkpoint_path(run_dir, "net", direction, n, step)
    if os.path.exists(wanted):
        return step

    same_n = [pair_step for pair_n, pair_step in available_checkpoint_pairs(run_dir, direction) if pair_n == n]
    if len(same_n) == 0:
        raise FileNotFoundError(
            f"No net_{direction}_{n:03d}_*.ckpt exists in {os.path.join(run_dir, 'checkpoints')}"
        )

    found_step = max(same_n)
    return found_step


def make_config_for_checkpoint(run_dir, direction, n, step):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    cfg = copy.deepcopy(cfg)

    ckpt_dir = os.path.join(run_dir, "checkpoints")

    cfg.start_from_checkpoint = True
    cfg.checkpoint_dir = ckpt_dir
    cfg.checkpoint_pass = direction
    cfg.checkpoint_it = n
    cfg.checkpoint_iter = step
    cfg.device = "cuda"
    cfg.num_workers = 0
    cfg.pin_memory = False
    cfg.LOGGER = "NONE"
    cfg.dataset.test_dataset_size = TEST_DATASET_SIZE
    cfg.plot_trajectories = False
    if "plot" in cfg:
        cfg.plot.plot_trajectories = False

    cfg.spline.nitr = 50
    cfg.spline.nitr_first_it = 500

    cfg.checkpoint_f = None
    cfg.checkpoint_b = None
    cfg.checkpoint_cv_f = None
    cfg.checkpoint_cv_b = None
    cfg.optimizer_checkpoint_f = None
    cfg.optimizer_checkpoint_b = None

    if direction == "f":
        cfg.checkpoint_f = checkpoint_path(run_dir, "net", "f", n, step)
        cfg.optimizer_checkpoint_f = checkpoint_path(run_dir, "optimizer", "f", n, step)
        if cfg.use_control_variate:
            cfg.checkpoint_cv_f = checkpoint_path(run_dir, "cv_net", "f", n, step)
    else:
        cfg.checkpoint_b = checkpoint_path(run_dir, "net", "b", n, step)
        cfg.optimizer_checkpoint_b = checkpoint_path(run_dir, "optimizer", "b", n, step)
        if cfg.use_control_variate:
            cfg.checkpoint_cv_b = checkpoint_path(run_dir, "cv_net", "b", n, step)

    paths_to_check = [cfg.checkpoint_f, cfg.checkpoint_b, cfg.optimizer_checkpoint_f, cfg.optimizer_checkpoint_b]
    if cfg.use_control_variate:
        paths_to_check += [cfg.checkpoint_cv_f, cfg.checkpoint_cv_b]

    for path in paths_to_check:
        if path is not None and not os.path.exists(path):
            raise FileNotFoundError(path)

    return cfg


def load_trainer(run_dir, direction, n, step=DEFAULT_CKPT_STEP):
    step = choose_step(run_dir, direction, n, step)
    cfg = make_config_for_checkpoint(run_dir, direction, n, step)

    accelerator = Accelerator(cpu=cfg.device == "cpu", split_batches=True)
    init_ds, final_ds, test_init_ds, test_final_ds, shape_x = get_train_and_test_datasets(cfg)

    trainer = TSBM_Spline(
        init_ds,
        final_ds,
        test_init_ds,
        test_final_ds,
        shape_x,
        cfg,
        accelerator=accelerator,
    )
    trainer.set_seed(SEED)
    trainer.net.eval()
    trainer.plotter.plot_gpath_2d = lambda *args, **kwargs: None
    return trainer


def first_tensor_from_batch(batch): 
    if torch.is_tensor(batch):
        return batch
    return batch[0]


def simulate_trajectories(trainer, direction, seed):
    start_name = "init" if direction == "f" else "final"
    target_name = "final" if direction == "f" else "init"

    trainer.set_seed(seed)
    start_loader = trainer.save_dls_dict[start_name]
    sample_net = trainer.get_sample_net(direction)
    id_to_log = trainer.plotter.id_to_log.to(trainer.device)

    control_sum = 0.0
    control_count = 0
    state_sum = 0.0
    state_count = 0
    gaussian_kl_sum = 0.0
    gaussian_kl_count = 0
    x_end_batches = []

    for batch in start_loader:
        x_start = first_tensor_from_batch(batch).detach().to(trainer.device)

        with torch.no_grad():
            all_x, all_pred, ts = trainer.langevin.sample_sde(
                x_start,
                sample_net,
                direction,
                trainer.test_sde_ts,
                id_to_log,
                save_pred=True,
            )

            control_values = 0.5 * (all_pred ** 2).sum(dim=-1)

            K = trainer.V.K
            cost_times = trainer.V.y_times
            ts_ = ts.view(ts.shape[0], 1).expand(-1, K)
            cost_indexes = ((ts_ - cost_times).abs()).argmin(dim=0)

            x_eval = all_x[:, cost_indexes]
            state_per_traj = trainer.V(
                x_eval.unsqueeze(1),
                torch.arange(K, device=trainer.device),
            ).squeeze(1).sum(dim=1)

            control_sum += control_values.sum().item()
            control_count += control_values.numel()
            state_sum += state_per_traj.sum().item()
            state_count += state_per_traj.numel()
            x_end_batches.append(all_x[:, -1].detach().cpu())

            if trainer.plotter.path_metric_keys is not None and "gaussian_kl_mean" in trainer.plotter.path_metric_keys:
                path_metrics = trainer.plotter.compute_path_metrics(all_x, all_pred, ts)
                gaussian_kl_sum += float(path_metrics["gaussian_kl_mean"]) * x_start.shape[0]
                gaussian_kl_count += x_start.shape[0]

        del x_start, all_x, all_pred
        torch.cuda.empty_cache()

    control_cost = control_sum / control_count
    state_cost = state_sum / state_count
    total_cost = control_cost + state_cost
    gaussian_kl_mean = gaussian_kl_sum / gaussian_kl_count if gaussian_kl_count > 0 else float("nan")

    x_end = torch.cat(x_end_batches, dim=0).to(trainer.device)
    x_target = trainer.plotter.target_data[direction].to(trainer.device)
    with torch.no_grad():
        boundary_metrics = compute_distance_boundary_metrics(x_end, x_target, target_name)
    sinkhorn = float(boundary_metrics[f"Sinkhorn_{target_name}"])

    del x_end
    torch.cuda.empty_cache()

    return {
        "sinkhorn": sinkhorn,
        "state_cost": state_cost,
        "total_cost": total_cost,
        "control_cost": control_cost,
        "gaussian_kl_mean": gaussian_kl_mean,
    }


def mean_and_std(values):
    values = torch.tensor(values, dtype=torch.float64)
    mean = values.mean().item()

    # Sample std across seeds. If you want population std, set unbiased=False.
    std = values.std(unbiased=True).item() if values.numel() > 1 else 0.0

    return mean, std


def main():
    metric_names = ["sinkhorn", "state_cost", "total_cost", "control_cost", "gaussian_kl_mean"]

    columns = ["run_name", "seed"]
    for direction in ["f", "b"]:
        for metric in metric_names:
            columns.append(f"{direction}_{metric}")

    summary_columns = ["run_name"]
    for direction in ["f", "b"]:
        for metric in metric_names:
            summary_columns.append(f"{direction}_{metric}_mean")
            summary_columns.append(f"{direction}_{metric}_std")

    rows = []
    summary_rows = []

    for run_name, run_dir in RUNS.items():
        rows_by_seed = []
        for seed in range(N_EVAL_SEEDS):
            rows_by_seed.append({
                "run_name": run_name,
                "seed": seed,
            })

        for direction in ["f", "b"]:
            ckpt_n = CHOSEN_CKPTS[run_name][direction]
            trainer = load_trainer(run_dir, direction=direction, n=ckpt_n)

            for seed, row in enumerate(rows_by_seed):
                metrics = simulate_trajectories(trainer, direction, seed)
                for key, value in metrics.items():
                    row[f"{direction}_{key}"] = value

            del trainer
            torch.cuda.empty_cache()

        rows.extend(rows_by_seed)

        summary_row = {"run_name": run_name}
        for direction in ["f", "b"]:
            for metric in metric_names:
                values = [
                    row[f"{direction}_{metric}"]
                    for row in rows_by_seed
                ]
                mean, std = mean_and_std(values)
                summary_row[f"{direction}_{metric}_mean"] = mean
                summary_row[f"{direction}_{metric}_std"] = std

        summary_rows.append(summary_row)

    with open(SAVE_RESULTS_TO, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    with open(SAVE_SUMMARY_TO, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary_rows)



if __name__ == "__main__":
    main()
