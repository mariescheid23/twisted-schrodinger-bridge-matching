import copy
import csv
import os
import re
import statistics
import sys

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf


REPO_DIR = "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from bridge.data.metrics import compute_distance_boundary_metrics
from bridge.models.utils import get_state_dict
from bridge.runners.config_getters import get_train_and_test_datasets
from bridge.trainer_tsbm import TSBM_Spline


# -------------------------------------------------------------------------
# The saved files look like: net_f_005_0010000.ckpt
# Here, n=5 and step=10000.
# -------------------------------------------------------------------------

RUNS = {
    "tsbm_gmm_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/gmm_tsbm",
    "tsbm_stunnel_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/stunnel_tsbm",
    "tsbm_vneck_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/vneck_tsbm",
    "gsbm_gmm_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_gsbm/gmm_gsbm",
    "gsbm_stunnel_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_gsbm/stunnel_gsbm",
    "gsbm_vneck_2d": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_gsbm/vneck_gsbm",
    "tsbm_gmm_1imf": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/gmm_tsbm",
    "tsbm_stunnel_1imf": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/stunnel_tsbm",
    "tsbm_vneck_1imf": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/good_launch_continuous_toy_tsbm/vneck_tsbm",
    "tsbm_gmm_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/no_cv/gmm_tsbm_no_cv",
    "tsbm_stunnel_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/no_cv/stunnel_tsbm_no_cv",
    "tsbm_vneck_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/vneck_new_no_cv/tsbm_vneck_no_cv",
    "tsbm_gmm_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/no_cv/gmm_tsbm_no_cv",
    "tsbm_stunnel_no_cv": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/no_cv/stunnel_tsbm_no_cv",
}

CHOSEN_CKPTS = {
    "tsbm_gmm_2d": {"f": 5, "b": 4},
    "tsbm_stunnel_2d": {"f": 5, "b": 5},
    "tsbm_vneck_2d": {"f": 5, "b": 5},
    "gsbm_gmm_2d": {"f": 5, "b": 4},
    "gsbm_stunnel_2d": {"f": 5, "b": 5},
    "gsbm_vneck_2d": {"f": 5, "b": 5},
    "tsbm_gmm_1imf": {"f": 1, "b": 1},
    "tsbm_stunnel_1imf": {"f": 1, "b": 1},
    "tsbm_vneck_1imf": {"f": 1, "b": 1},
    "tsbm_gmm_no_cv": {"f": 1, "b": 1},
    "tsbm_stunnel_no_cv": {"f": 1, "b": 1},
    "tsbm_vneck_no_cv": {"f": 1, "b": 1},
    "tsbm_gmm_no_cv": {"f": 1, "b":1},
    "tsbm_stunnel_no_cv:": {"f":1, "b":1}
}

DEFAULT_CKPT_STEP = 10000
TEST_DATASET_SIZE = 2048
SEED = 0
N_EVAL_SEEDS = 8

DO_MARKOVIAN_LOSS_N1_F = True
MARKOVIAN_DATASET_SIZE = TEST_DATASET_SIZE
MARKOVIAN_BATCH_SIZE = 512
MARKOVIAN_SEEDS = list(range(5))
MARKOVIAN_NUM_BATCHES = MARKOVIAN_DATASET_SIZE // MARKOVIAN_BATCH_SIZE
MARKOVIAN_NUM_S_PER_T = 32
MARKOVIAN_METRICS = ["markovian_raw", "markovian_target_var", "markovian_excess"]

SAVE_RESULTS_TO = os.path.join(os.path.dirname(__file__), "continuous_eval_results_final.csv")
SAVE_MARKOVIAN_RESULTS_TO = os.path.join(os.path.dirname(__file__), "continuous_markovian_results_final.csv")

SAVE_SUMMARY_TO = os.path.join(os.path.dirname(__file__), "continuous_eval_summary_final.csv")
SAVE_MARKOVIAN_SUMMARY_TO = os.path.join(os.path.dirname(__file__), "continuous_markovian_summary_final.csv")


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

    cfg.start_from_checkpoint = False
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
        if cfg.use_control_variate:
            cfg.checkpoint_cv_f = checkpoint_path(run_dir, "cv_net", "f", n, step)
    else:
        cfg.checkpoint_b = checkpoint_path(run_dir, "net", "b", n, step)
        if cfg.use_control_variate:
            cfg.checkpoint_cv_b = checkpoint_path(run_dir, "cv_net", "b", n, step)

    paths_to_check = [cfg.checkpoint_f, cfg.checkpoint_b]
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
    load_model_checkpoint(trainer.net, trainer, cfg.checkpoint_f if direction == "f" else cfg.checkpoint_b)
    if cfg.use_control_variate:
        cv_path = cfg.checkpoint_cv_f if direction == "f" else cfg.checkpoint_cv_b
        load_model_checkpoint(trainer.cv_net[direction], trainer, cv_path)
    trainer.set_seed(SEED)
    trainer.net.eval()
    trainer.plotter.plot_gpath_2d = lambda *args, **kwargs: None
    return trainer


def load_model_checkpoint(model, trainer, path):
    model = trainer.accelerator.unwrap_model(model)
    state_dict = torch.load(path, map_location=trainer.device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.load_state_dict(get_state_dict(state_dict))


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
            state_values = trainer.V(all_x.unsqueeze(1), ts).squeeze(1)

            control_sum += control_values.sum().item()
            control_count += control_values.numel()
            state_sum += state_values.sum().item()
            state_count += state_values.numel()
            x_end_batches.append(all_x[:, -1].detach().cpu())

        del x_start, all_x, all_pred
        torch.cuda.empty_cache()

    control_cost = control_sum / control_count
    state_cost = state_sum / state_count
    total_cost = control_cost + state_cost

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
    }


def build_tsbm_reference_cache_first_iter_f(tsbm_trainer, seed):
    tsbm_trainer.set_seed(seed)

    if tsbm_trainer.use_bidir:
        tsbm_trainer.build_cache_dataloader(
            "f",
            n=1,
            first_it=True,
            training_stage="pretraining",
        )
        return {"f": tsbm_trainer.cache_dl["f"]}

    tsbm_trainer.build_cache_dataloader("f", n=1, first_it=True)
    return tsbm_trainer.cache_dl


def batch_to_cpu(batch):
    return {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def materialize_reference_cache(reference_cache_dl, fb):
    cache_dl = reference_cache_dl[fb] if isinstance(reference_cache_dl, dict) else reference_cache_dl
    return [batch_to_cpu(next(cache_dl)) for _ in range(MARKOVIAN_NUM_BATCHES)]


def fixed_reference_cache(fixed_batches, fb):
    return {fb: iter(fixed_batches)}


def markovian_seed_row(run_name, seed, raw, target_var, excess):
    return {
        "run_name": run_name,
        "seed": seed,
        "markovian_raw": raw,
        "markovian_target_var": target_var,
        "markovian_excess": excess,
    }


def markovian_avg_row(run_name, seed_rows):
    row = {
        "run_name": f"{run_name}_avg",
        "seed": "avg",
    }
    for metric in MARKOVIAN_METRICS:
        values = [seed_row[metric] for seed_row in seed_rows]
        row[metric], row[f"{metric}_std"] = mean_std(values)

    return row


def configure_markovian_dataset(trainer):
    trainer.init_ds = torch.utils.data.Subset(trainer.test_init_ds, range(MARKOVIAN_DATASET_SIZE))
    trainer.final_ds = torch.utils.data.Subset(trainer.test_final_ds, range(MARKOVIAN_DATASET_SIZE))
    trainer.len_ds = MARKOVIAN_DATASET_SIZE
    trainer.batch_size = MARKOVIAN_BATCH_SIZE
    trainer.cache_batch_size = MARKOVIAN_BATCH_SIZE


def configure_markovian_loss(trainer):
    if hasattr(trainer.V, "num_s_per_t"):
        trainer.V.num_s_per_t = MARKOVIAN_NUM_S_PER_T


def markovian_loss_n1_f(tsbm_name, gsbm_name):
    tsbm = load_trainer(RUNS[tsbm_name], direction="f", n=1)
    gsbm = load_trainer(RUNS[gsbm_name], direction="f", n=1)
    configure_markovian_dataset(tsbm)
    configure_markovian_dataset(gsbm)
    ref_cache = build_tsbm_reference_cache_first_iter_f(tsbm, SEED)
    fixed_ref_batches = materialize_reference_cache(ref_cache, "f")
    configure_markovian_loss(tsbm)
    configure_markovian_loss(gsbm)

    rows_by_name = {
        tsbm_name: [],
        gsbm_name: [],
    }

    for seed in MARKOVIAN_SEEDS:
        m_tsbm = tsbm.estimate_tsbm_markovian_loss_no_cv(
            fb="f",
            num_batches=MARKOVIAN_NUM_BATCHES,
            num_s_per_t=MARKOVIAN_NUM_S_PER_T,
            reference_cache_dl=fixed_reference_cache(fixed_ref_batches, "f"),
            eval_seed=seed,
        )
        m_gsbm = gsbm.estimate_tsbm_markovian_loss_no_cv(
            fb="f",
            num_batches=MARKOVIAN_NUM_BATCHES,
            num_s_per_t=MARKOVIAN_NUM_S_PER_T,
            reference_cache_dl=fixed_reference_cache(fixed_ref_batches, "f"),
            eval_seed=seed,
        )

        rows_by_name[tsbm_name].append(markovian_seed_row(
            tsbm_name,
            seed,
            float(m_tsbm["tsbm_markovian_loss_raw_f"]),
            float(m_tsbm["tsbm_markovian_target_var_f"]),
            float(m_tsbm["tsbm_markovian_loss_diff_f"]),
        ))
        rows_by_name[gsbm_name].append(markovian_seed_row(
            gsbm_name,
            seed,
            float(m_gsbm["tsbm_markovian_loss_raw_f"]),
            float(m_gsbm["tsbm_markovian_target_var_f"]),
            float(m_gsbm["tsbm_markovian_loss_diff_f"]),
        ))

        for run_name in [tsbm_name, gsbm_name]:
            row = rows_by_name[run_name][-1]
            print(
                f"{run_name} markovian seed {seed}: "
                f"raw={row['markovian_raw']}, "
                f"target_var={row['markovian_target_var']}, "
                f"excess={row['markovian_excess']}"
            )

    rows = []
    for run_name in [tsbm_name, gsbm_name]:
        rows.extend(rows_by_name[run_name])
        rows.append(markovian_avg_row(run_name, rows_by_name[run_name]))

    del tsbm
    del gsbm
    torch.cuda.empty_cache()
    return rows


def write_markovian_results():
    columns = ["run_name", "seed"]
    for metric in MARKOVIAN_METRICS:
        columns.append(metric)
        columns.append(f"{metric}_std")

    summary_columns = ["run_name"]
    for metric in MARKOVIAN_METRICS:
        summary_columns.append(f"{metric}_mean")
        summary_columns.append(f"{metric}_std")

    pairs = {
        "gmm_2d": ("tsbm_gmm_2d", "gsbm_gmm_2d"),
        "stunnel_2d": ("tsbm_stunnel_2d", "gsbm_stunnel_2d"),
        "vneck_2d": ("tsbm_vneck_2d", "gsbm_vneck_2d"),
        "gmm_no_cv": ("tsbm_gmm_1imf", "tsbm_gmm_no_cv"),
        "stunnel_no_cv": ("tsbm_stunnel_1imf", "tsbm_stunnel_no_cv"),
        #"vneck_no_cv": ("tsbm_vneck_1imf", "tsbm_vneck_no_cv")
    }

    rows = []
    summary_rows = []
    for _, (tsbm_name, gsbm_name) in pairs.items():
        pair_rows = markovian_loss_n1_f(tsbm_name, gsbm_name)
        rows.extend(pair_rows)

        seed_rows = [row for row in pair_rows if row["seed"] != "avg"]
        for run_name in [tsbm_name, gsbm_name]:
            run_seed_rows = [row for row in seed_rows if row["run_name"] == run_name]
            summary_row = {"run_name": run_name}
            for metric in MARKOVIAN_METRICS:
                values = [row[metric] for row in run_seed_rows]
                mean, std = mean_std(values)
                summary_row[f"{metric}_mean"] = mean
                summary_row[f"{metric}_std"] = std
            summary_rows.append(summary_row)

    with open(SAVE_MARKOVIAN_RESULTS_TO, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    with open(SAVE_MARKOVIAN_SUMMARY_TO, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary_rows)

def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    return mean, std


def main():
    columns = ["run_name", "seed",]
    metric_names = ["sinkhorn", "state_cost", "total_cost", "control_cost"]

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
                values = [row[f"{direction}_{metric}"] for row in rows_by_seed]
                mean, std = mean_std(values)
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

    if DO_MARKOVIAN_LOSS_N1_F:
        write_markovian_results()


if __name__ == "__main__":
    main()
