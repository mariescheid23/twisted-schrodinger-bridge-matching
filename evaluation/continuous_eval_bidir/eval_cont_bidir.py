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
# The saved files look like: net_finetuning.ckpt
# -------------------------------------------------------------------------

RUNS = {
    "tsbm_gmm_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_gmm_bidir_tsbm/gmm_bidir_tsbm",
    "tsbm_stunnel_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/resume_bidir_stunnel_finetune/stunnel_bidir_tsbm_resume_pretrain_ft10000_lr3e_5",
    "tsbm_vneck_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/vneck_bidir_2s/tsbm_dim2",
    "gsbm_gmm_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gmm_gsbm_bidir/gmm_gsbm_bidir",
    "gsbm_stunnel_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_stunnel_bidir_gsbm/stunnel_bidir_gsbm",
    "gsbm_vneck_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/vneck_bidir_2s/gsbm_dim2",
    "tsbm_gmm_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gmm_stunnel_sigma_1/gmm_tsbm_sigma1_bidir",
    "tsbm_stunnel_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gmm_stunnel_sigma_1/stunnel_tsbm_sigma1_bidir",
    "tsbm_vneck_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/vneck_bidir_sigma1_bis/tsbm_dim2",
    "gsbm_gmm_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gmm_stunnel_sigma_1/gmm_gsbm_sigma1_bidir",
    "gsbm_stunnel_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/gmm_stunnel_sigma_1/stunnel_gsbm_sigma1_bidir",
    "gsbm_vneck_sigma_1": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/vneck_bidir_sigma_1_bis/gsbm_dim2"
}

RUN_EVAL_MODES = {
    "tsbm_gmm_2d_bidir": "finetuning",
    "tsbm_stunnel_2d_bidir": "finetuning",
    "gsbm_gmm_2d_bidir": "finetuning",
    "gsbm_stunnel_2d_bidir": "finetuning",
    "tsbm_vneck_2d_bidir": "finetuning",
    "gsbm_vneck_2d_bidir": "finetuning",
    "tsbm_gmm_sigma_1": "pretraining",
    "tsbm_stunnel_sigma_1": "pretraining",
    "tsbm_vneck_sigma_1": "pretraining",
    "gsbm_gmm_sigma_1": "pretraining",
    "gsbm_stunnel_sigma_1": "pretraining",
    "gsbm_vneck_sigma_1": "pretraining",
}

PRETRAINING_RUNS = {
    "tsbm_stunnel_2d_bidir": "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments/launch_stunnel_bidir_tsbm/stunnel_bidir_tsbm",
}

TEST_DATASET_SIZE = 2048
SEED = 0
N_EVAL_SEEDS = 8

DO_MARKOVIAN_LOSS = True
MARKOVIAN_DATASET_SIZE = TEST_DATASET_SIZE
MARKOVIAN_BATCH_SIZE = 512
MARKOVIAN_SEEDS = list(range(5))
MARKOVIAN_NUM_BATCHES = MARKOVIAN_DATASET_SIZE // MARKOVIAN_BATCH_SIZE
MARKOVIAN_NUM_S_PER_T = 32
MARKOVIAN_METRICS = ["markovian_raw", "markovian_target_var", "markovian_excess"]

SAVE_RESULTS_TO = os.path.join(os.path.dirname(__file__), "continuous_bidir_eval_results.csv")
SAVE_MARKOVIAN_RESULTS_TO = os.path.join(os.path.dirname(__file__), "continuous_bidir_markovian_results.csv")
SAVE_SUMMARY_TO = os.path.join(os.path.dirname(__file__), "continuous_bidir_eval_summary.csv")
SAVE_MARKOVIAN_SUMMARY_TO = os.path.join(os.path.dirname(__file__), "continuous_bidir_markovian_summary.csv")

CHECKPOINT_FIELDS = {
    "net": {
        "pretraining": "checkpoint_pretraining",
        "finetuning": "checkpoint_finetuning",
    },
    "cv_net": {
        "pretraining": "checkpoint_cv_pretraining",
        "finetuning": "checkpoint_cv_finetuning",
    },
    "optimizer": {
        "pretraining": "optimizer_checkpoint_pretraining",
        "finetuning": "optimizer_checkpoint_finetuning",
    },
}


def run_eval_mode(run_name):
    return RUN_EVAL_MODES[run_name]


def to_absolute_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(REPO_DIR, path)


def latest_numbered_stage_checkpoint_path(run_dir, prefix, stage):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None

    pattern = re.compile(rf"^{re.escape(prefix)}_{stage}_(\d+)_(\d+)\.ckpt$")
    candidates = []
    for name in os.listdir(ckpt_dir):
        match = pattern.match(name)
        if match is not None:
            n = int(match.group(1))
            step = int(match.group(2))
            candidates.append((n, step, os.path.join(ckpt_dir, name)))

    if len(candidates) == 0:
        return None

    return max(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]


def stage_checkpoint_path(run_dir, cfg, prefix, stage):
    latest_path = latest_numbered_stage_checkpoint_path(run_dir, prefix, stage)
    if latest_path is not None:
        return latest_path

    local_path = os.path.join(run_dir, "checkpoints", f"{prefix}_{stage}.ckpt")
    if os.path.exists(local_path):
        return local_path

    field = CHECKPOINT_FIELDS[prefix][stage]
    configured_path = to_absolute_path(getattr(cfg, field, None))
    if configured_path is not None and os.path.exists(configured_path):
        return configured_path

    raise FileNotFoundError(f"No {prefix}_{stage}.ckpt found for {run_dir}")


def optional_stage_checkpoint_path(run_dir, cfg, prefix, stage):
    try:
        return stage_checkpoint_path(run_dir, cfg, prefix, stage)
    except FileNotFoundError:
        return None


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


def latest_checkpoint_pair(run_dir, direction):
    pairs = available_checkpoint_pairs(run_dir, direction)
    if len(pairs) == 0:
        raise FileNotFoundError(
            f"No net_{direction}_*.ckpt exists in {os.path.join(run_dir, 'checkpoints')}"
        )
    return max(pairs, key=lambda pair: (pair[0], pair[1]))


def make_config_for_stage(run_dir, stage):
    assert stage in ["pretraining", "finetuning"]
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    cfg = copy.deepcopy(cfg)

    ckpt_dir = os.path.join(run_dir, "checkpoints")

    cfg.start_from_checkpoint = False
    cfg.checkpoint_dir = ckpt_dir
    cfg.checkpoint_pass = stage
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
    cfg.checkpoint_pretraining = None
    cfg.checkpoint_finetuning = None
    cfg.checkpoint_cv_pretraining = None
    cfg.checkpoint_cv_finetuning = None
    cfg.optimizer_checkpoint_pretraining = None
    cfg.optimizer_checkpoint_finetuning = None

    if stage == "pretraining":
        cfg.checkpoint_pretraining = stage_checkpoint_path(run_dir, cfg, "net", "pretraining")
        if cfg.use_control_variate:
            cfg.checkpoint_cv_pretraining = optional_stage_checkpoint_path(run_dir, cfg, "cv_net", "pretraining")
            if cfg.checkpoint_cv_pretraining is None:
                cfg.use_control_variate = False
    else:
        cfg.checkpoint_finetuning = stage_checkpoint_path(run_dir, cfg, "net", "finetuning")
        if cfg.use_control_variate:
            cfg.checkpoint_cv_finetuning = optional_stage_checkpoint_path(run_dir, cfg, "cv_net", "finetuning")
            if cfg.checkpoint_cv_finetuning is None:
                cfg.use_control_variate = False

    paths_to_check = [
        getattr(cfg, "checkpoint_pretraining", None),
        getattr(cfg, "checkpoint_finetuning", None),
    ]
    if cfg.use_control_variate:
        paths_to_check += [
            getattr(cfg, "checkpoint_cv_pretraining", None),
            getattr(cfg, "checkpoint_cv_finetuning", None),
        ]

    for path in paths_to_check:
        if path is not None and not os.path.exists(path):
            raise FileNotFoundError(path)

    return cfg


def make_config_for_directional_checkpoint(run_dir, direction):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    cfg = copy.deepcopy(cfg)

    n, step = latest_checkpoint_pair(run_dir, direction)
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
    cfg.checkpoint_pretraining = None
    cfg.checkpoint_finetuning = None
    cfg.checkpoint_cv_pretraining = None
    cfg.checkpoint_cv_finetuning = None
    cfg.optimizer_checkpoint_pretraining = None
    cfg.optimizer_checkpoint_finetuning = None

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


def load_trainer(run_dir, stage):
    cfg = make_config_for_stage(run_dir, stage)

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
    score_path = cfg.checkpoint_pretraining if stage == "pretraining" else cfg.checkpoint_finetuning
    load_model_checkpoint(trainer.net, trainer, score_path)
    if cfg.use_control_variate:
        cv_path = cfg.checkpoint_cv_pretraining if stage == "pretraining" else cfg.checkpoint_cv_finetuning
        load_model_checkpoint(trainer.cv_net, trainer, cv_path)
    trainer.set_seed(SEED)
    trainer.net.eval()
    trainer.plotter.plot_gpath_2d = lambda *args, **kwargs: None
    return trainer


def load_directional_trainer(run_dir, direction):
    cfg = make_config_for_directional_checkpoint(run_dir, direction)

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
    score_path = cfg.checkpoint_f if direction == "f" else cfg.checkpoint_b
    load_model_checkpoint(trainer.net, trainer, score_path)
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


def mean_std(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    return mean, std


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


def build_tsbm_reference_cache_pretraining(tsbm_trainer, seed):
    tsbm_trainer.set_seed(seed)

    tsbm_trainer.build_cache_dataloader(
        "f",
        n=1,
        first_it=True,
        training_stage="pretraining",
    )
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


def markovian_seed_row(run_name, fb, seed, raw, target_var, excess):
    return {
        "run_name": run_name,
        "fb": fb,
        "seed": seed,
        "markovian_raw": raw,
        "markovian_target_var": target_var,
        "markovian_excess": excess,
    }


def markovian_avg_row(run_name, fb, seed_rows):
    row = {
        "run_name": f"{run_name}_avg",
        "fb": fb,
        "seed": "avg",
    }
    for metric in MARKOVIAN_METRICS:
        values = [seed_row[metric] for seed_row in seed_rows]
        row[metric], row[f"{metric}_std"] = mean_std(values)
    return row


def configure_markovian_dataset(trainer):
    if len(trainer.test_init_ds) < MARKOVIAN_DATASET_SIZE or len(trainer.test_final_ds) < MARKOVIAN_DATASET_SIZE:
        raise ValueError(
            f"Need at least {MARKOVIAN_DATASET_SIZE} samples for Markovian eval, got "
            f"{len(trainer.test_init_ds)} test init and {len(trainer.test_final_ds)} test final samples."
        )
    trainer.init_ds = torch.utils.data.Subset(trainer.test_init_ds, range(MARKOVIAN_DATASET_SIZE))
    trainer.final_ds = torch.utils.data.Subset(trainer.test_final_ds, range(MARKOVIAN_DATASET_SIZE))
    trainer.len_ds = MARKOVIAN_DATASET_SIZE
    trainer.batch_size = MARKOVIAN_BATCH_SIZE
    trainer.cache_batch_size = MARKOVIAN_BATCH_SIZE


def configure_markovian_loss(trainer):
    if hasattr(trainer.V, "num_s_per_t"):
        trainer.V.num_s_per_t = MARKOVIAN_NUM_S_PER_T


def pretraining_run_dir(run_name):
    if run_name in PRETRAINING_RUNS:
        return PRETRAINING_RUNS[run_name]
    pretrain_name = run_name.replace("_bidir", "_pretrain")
    return RUNS.get(pretrain_name, RUNS[run_name])


def load_markovian_trainer(run_name, fb):
    if run_eval_mode(run_name) == "directional":
        return load_directional_trainer(RUNS[run_name], fb)
    return load_trainer(pretraining_run_dir(run_name), stage="pretraining")


def markovian_loss_n1_f(tsbm_name, gsbm_name):
    tsbm = load_markovian_trainer(tsbm_name, "f")
    gsbm = load_markovian_trainer(gsbm_name, "f")
    tsbm_fb = "f"
    gsbm_fb = "f"
    configure_markovian_dataset(tsbm)
    configure_markovian_dataset(gsbm)
    ref_cache = build_tsbm_reference_cache_pretraining(tsbm, SEED)
    fixed_ref_batches = materialize_reference_cache(ref_cache, "f")
    configure_markovian_loss(tsbm)
    configure_markovian_loss(gsbm)

    rows_by_key = {}
    for run_name in [tsbm_name, gsbm_name]:
        for fb in ["f", "b"]:
            rows_by_key[(run_name, fb)] = []

    for seed in MARKOVIAN_SEEDS:
        for fb in ["f", "b"]:
            if fb != tsbm_fb and run_eval_mode(tsbm_name) == "directional":
                del tsbm
                torch.cuda.empty_cache()
                tsbm = load_markovian_trainer(tsbm_name, fb)
                tsbm_fb = fb
                configure_markovian_dataset(tsbm)
                configure_markovian_loss(tsbm)
            if fb != gsbm_fb and run_eval_mode(gsbm_name) == "directional":
                del gsbm
                torch.cuda.empty_cache()
                gsbm = load_markovian_trainer(gsbm_name, fb)
                gsbm_fb = fb
                configure_markovian_dataset(gsbm)
                configure_markovian_loss(gsbm)

            m_tsbm = tsbm.estimate_tsbm_markovian_loss_no_cv(
                fb=fb,
                num_batches=MARKOVIAN_NUM_BATCHES,
                num_s_per_t=MARKOVIAN_NUM_S_PER_T,
                reference_cache_dl=fixed_reference_cache(fixed_ref_batches, fb),
                eval_seed=seed,
            )
            m_gsbm = gsbm.estimate_tsbm_markovian_loss_no_cv(
                fb=fb,
                num_batches=MARKOVIAN_NUM_BATCHES,
                num_s_per_t=MARKOVIAN_NUM_S_PER_T,
                reference_cache_dl=fixed_reference_cache(fixed_ref_batches, fb),
                eval_seed=seed,
            )

            rows_by_key[(tsbm_name, fb)].append(markovian_seed_row(
                tsbm_name,
                fb,
                seed,
                float(m_tsbm[f"tsbm_markovian_loss_raw_{fb}"]),
                float(m_tsbm[f"tsbm_markovian_target_var_{fb}"]),
                float(m_tsbm[f"tsbm_markovian_loss_diff_{fb}"]),
            ))
            rows_by_key[(gsbm_name, fb)].append(markovian_seed_row(
                gsbm_name,
                fb,
                seed,
                float(m_gsbm[f"tsbm_markovian_loss_raw_{fb}"]),
                float(m_gsbm[f"tsbm_markovian_target_var_{fb}"]),
                float(m_gsbm[f"tsbm_markovian_loss_diff_{fb}"]),
            ))

            for run_name in [tsbm_name, gsbm_name]:
                row = rows_by_key[(run_name, fb)][-1]
                print(
                    f"{run_name} markovian {fb} seed {seed}: "
                    f"raw={row['markovian_raw']}, "
                    f"target_var={row['markovian_target_var']}, "
                    f"excess={row['markovian_excess']}"
                )

    rows = []
    for run_name in [tsbm_name, gsbm_name]:
        for fb in ["f", "b"]:
            seed_rows = rows_by_key[(run_name, fb)]
            rows.extend(seed_rows)
            rows.append(markovian_avg_row(run_name, fb, seed_rows))

    del tsbm
    del gsbm
    torch.cuda.empty_cache()
    return rows


def write_markovian_results():
    columns = ["run_name", "fb", "seed"]
    for metric in MARKOVIAN_METRICS:
        columns.append(metric)
        columns.append(f"{metric}_std")

    summary_columns = ["run_name", "fb"]
    for metric in MARKOVIAN_METRICS:
        summary_columns.append(f"{metric}_mean")
        summary_columns.append(f"{metric}_std")

    pairs = {
        "gmm_2d": ("tsbm_gmm_2d_bidir", "gsbm_gmm_2d_bidir"),
        "stunnel_2d": ("tsbm_stunnel_2d_bidir", "gsbm_stunnel_2d_bidir"),
        "vneck_2d": ("tsbm_vneck_2d_bidir", "gsbm_vneck_2d_bidir"),
        "gmm_sigma_1": ("tsbm_gmm_sigma_1", "gsbm_gmm_sigma_1"),
        "stunnel_sigma_1": ("tsbm_stunnel_sigma_1","gsbm_stunnel_sigma_1" ),
        "vneck_sigma_1": ("tsbm_vneck_sigma_1", "gsbm_vneck_sigma_1")
    }

    rows = []
    summary_rows = []
    for _, (tsbm_name, gsbm_name) in pairs.items():
        pair_rows = markovian_loss_n1_f(tsbm_name, gsbm_name)
        rows.extend(pair_rows)

        seed_rows = [row for row in pair_rows if row["seed"] != "avg"]
        for run_name in [tsbm_name, gsbm_name]:
            for fb in ["f", "b"]:
                run_seed_rows = [
                    row for row in seed_rows
                    if row["run_name"] == run_name and row["fb"] == fb
                ]
                summary_row = {
                    "run_name": run_name,
                    "fb": fb,
                }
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


def main():
    metric_names = ["sinkhorn", "state_cost", "total_cost", "control_cost"]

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

        mode = run_eval_mode(run_name)
        if mode == "directional":
            for direction in ["f", "b"]:
                trainer = load_directional_trainer(run_dir, direction)
                for seed, row in enumerate(rows_by_seed):
                    metrics = simulate_trajectories(trainer, direction, seed)
                    for key, value in metrics.items():
                        row[f"{direction}_{key}"] = value

                del trainer
                torch.cuda.empty_cache()
        else:
            trainer = load_trainer(run_dir, stage=mode)
            for direction in ["f", "b"]:
                for seed, row in enumerate(rows_by_seed):
                    metrics = simulate_trajectories(trainer, direction, seed)
                    for key, value in metrics.items():
                        row[f"{direction}_{key}"] = value

            del trainer
            torch.cuda.empty_cache()

        for direction in ["f", "b"]:
            for seed, row in enumerate(rows_by_seed):
                for metric in metric_names:
                    if f"{direction}_{metric}" not in row:
                        raise KeyError(f"Missing {direction}_{metric} for {run_name} seed {seed}")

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

    if DO_MARKOVIAN_LOSS:
        write_markovian_results()


if __name__ == "__main__":
    main()
