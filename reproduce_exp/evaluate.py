"""
Evaluate released TSBM/GSBM checkpoints without running a training loop.

Examples
--------
List available checkpoints:
    python reproduce_exp/evaluate.py --list

Evaluate one toy checkpoint:
    python reproduce_exp/evaluate.py --name tsbm_stunnel_2d --direction f

Evaluate all toy checkpoints:
    python reproduce_exp/evaluate.py --all --skip-single-cell

Evaluate single-cell checkpoints:
    python reproduce_exp/evaluate.py --name tsbm_single_cell_beta_100_2d --direction f \
        --single-cell-data-root /path/to/clean_data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

REPO_DIR = Path(__file__).resolve().parents[1]
CONF_DIR = REPO_DIR / "conf"
REPRODUCE_DIR = REPO_DIR / "reproduce_exp"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from bridge.models.utils import get_state_dict
from bridge.runners.config_getters import get_train_and_test_datasets
from bridge.trainer_tsbm import TSBM_Spline


# Each entry describes one released model. The direction is selected at runtime.
# TSBM uses spline.vi_loss=ours
# GSBM uses spline.vi_loss=gsbm
CHECKPOINTS = {
    # 2D continuous, sigma=2.
    "tsbm_stunnel_2d": dict(group="2d_continuous", setting="stunnel", vi_loss="ours", directions=("f", "b")),
    "gsbm_stunnel_2d": dict(group="2d_continuous", setting="stunnel", vi_loss="gsbm", directions=("f", "b")),
    "tsbm_vneck_2d": dict(group="2d_continuous", setting="vneck", vi_loss="ours", directions=("f", "b")),
    "gsbm_vneck_2d": dict(group="2d_continuous", setting="vneck", vi_loss="gsbm", directions=("f", "b")),
    "tsbm_gmm_2d": dict(group="2d_continuous", setting="gmm", vi_loss="ours", directions=("f", "b")),
    "gsbm_gmm_2d": dict(group="2d_continuous", setting="gmm", vi_loss="gsbm", directions=("f", "b")),

    # 2D discrete Gaussian SB / generalized Gaussian SB.
    "tsbm_gaussian_sb": dict(group="2d_discrete", setting="gaussian_sb", vi_loss="ours", directions=("f", "b")),
    "gsbm_gaussian_sb": dict(group="2d_discrete", setting="gaussian_sb", vi_loss="gsbm", directions=("f", "b")),
    "tsbm_gaussian_generalized": dict(group="2d_discrete", setting="gaussian_generalized", vi_loss="ours", directions=("f", "b")),
    "gsbm_gaussian_generalized": dict(group="2d_discrete", setting="gaussian_generalized", vi_loss="gsbm", directions=("f", "b")),

    # Single-cell, beta=100. Only forward checkpoints are released.
    "tsbm_single_cell_beta_100_2d": dict(group="single_cell", setting="traj_net_real_2d", vi_loss="ours", dim=2, directions=("f", "b")),
    "gsbm_single_cell_beta_100_2d": dict(group="single_cell", setting="traj_net_real_2d", vi_loss="gsbm", dim=2, directions=("f", "b")),
    "tsbm_single_cell_beta_100_5d": dict(group="single_cell", setting="traj_net_real_5d", vi_loss="ours", dim=5, directions=("f", "b")),
    "gsbm_single_cell_beta_100_5d": dict(group="single_cell", setting="traj_net_real_5d", vi_loss="gsbm", dim=5, directions=("f", "b")),
    "tsbm_single_cell_beta_100_50d": dict(group="single_cell", setting="traj_net_real_50d", vi_loss="ours", dim=50, directions=("f", "b")),
    "gsbm_single_cell_beta_100_50d": dict(group="single_cell", setting="traj_net_real_50d", vi_loss="gsbm", dim=50, directions=("f", "b")),
}


def checkpoint_path(name: str, direction: str) -> Path:
    spec = CHECKPOINTS[name]

    if spec["group"] == "single_cell":
        filename = f"{name}.ckpt" # for single cell we are in the bidirectional setting
    else:
        filename = f"{name}_{direction}.ckpt"

    clean_path = REPRODUCE_DIR / "checkpoints" / spec["group"] / filename
    if clean_path.exists():
        return clean_path

    raise FileNotFoundError(f"Missing checkpoint: {clean_path}")


def make_config(name: str, args: argparse.Namespace):
    spec = CHECKPOINTS[name]

    overrides = [
        f"setting={spec['setting']}",
        f"spline.vi_loss={spec['vi_loss']}",
        "LOGGER=NONE",
    ]

    if spec["group"] != "single_cell":
        overrides.append("bidir=null")

    with initialize_config_dir(version_base=None, config_dir=str(CONF_DIR)):
        cfg = compose(config_name="config", overrides=overrides)

    with open_dict(cfg):
        cfg.device = args.device
        cfg.num_workers = 0
        cfg.pin_memory = False
        cfg.start_from_checkpoint = False
        cfg.checkpoint_dir = str(args.output_dir / "_unused_checkpoints")
        cfg.use_control_variate = False

        # Lighter defaults for quick checks. Use --full for paper-size plots.
        if not args.full:
            cfg.test_dataset_size = 256
            cfg.dataset.test_dataset_size = 256
            cfg.test_batch_size = 256
            cfg.test_num_steps = 80
            cfg.log_num_times = 80
            cfg.plot_npar = 128
            cfg.plot_num_times = 10
            cfg.make_gif = args.make_gif

        if "plot" in cfg:
            cfg.plot.plot_trajectories = True

        # The released discrete experiments used T=1 and no target annealing.
        if spec["group"] == "2d_discrete":
            cfg.T = 1.0
            cfg.use_target_annealing = False
            cfg.max_ratio_annealing = 1.0

        # Match the released generalized Gaussian setting.
        if spec["setting"] == "gaussian_generalized":
            cfg.dataset.mu_0 = [-10, 0]
            cfg.dataset.mu_1 = [10, 0]
            cfg.dataset.var_0 = 0.5
            cfg.dataset.var_1 = 0.5
            cfg.quad_cost.y_times = [0.33, 0.66]
            cfg.quad_cost.cost_std = 0.05
            cfg.quad_cost.y_cfg.y_centers = [[-5, 10], [5, -10]]
            cfg.plot.lim_y_up = 15
            cfg.plot.lim_y_down = -15

        # Single-cell data are not stored in the checkpoint. Reviewers must
        # provide the released clean_data root containing dim2/dim5/dim50.
        if spec["group"] == "single_cell":
            dim = spec["dim"]
            data_path = Path(args.single_cell_data_root) / f"dim{dim}" / "eb_days.npz"
            if not data_path.exists():
                raise FileNotFoundError(
                    f"Single-cell data not found: {data_path}\n"
                    "Pass --single-cell-data-root /path/to/clean_data"
                )

            cfg.sigma = 0.1
            cfg.dataset.npz_path = str(data_path)
            cfg.traj_net.data_path = str(data_path)
            cfg.traj_net.beta = 100.0
            cfg.traj_net.weight = 10
            cfg.traj_net.h = {2: 0.1, 5: 1, 50: 7}[dim]

    OmegaConf.resolve(cfg)
    return cfg


def load_score_checkpoint(trainer: TSBM_Spline, path: Path, direction: str) -> None:
    state_dict = torch.load(path, map_location=trainer.device)
    score_model = trainer.accelerator.unwrap_model(trainer.net)

    if trainer.use_bidir:
        model = score_model.get_net("f")  # shared f/b net
    else:
        model = score_model.get_net(direction)

    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.load_state_dict(get_state_dict(state_dict))


def build_trainer(cfg) -> TSBM_Spline:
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
    return trainer

def patch_single_cell_path_metrics(trainer: TSBM_Spline) -> None:
    """
    Reproduce-only fix for single-cell plot_and_test.

    The default SparseTimeStateCostPlotter uses compute_kl_path_metric_discrete,
    which passes discrete indexes to the state cost. TrajNetPotential expects
    continuous times, so we compute the same simple path costs directly on the
    simulated trajectory times.
    """
    if trainer.args.cost_name != "traj_net":
        return

    trainer.plotter.path_metric_keys = [
        "control_cost",
        "state_cost",
        "total_cost",
    ]

    def compute_trajnet_path_metrics(all_x, all_pred, ts):
        control_cost = 0.5 * (all_pred ** 2).sum(dim=-1).mean().item()

        # all_x: (B, T, D), ts: (T,)
        # TrajNetPotential expects continuous times, not integer indexes.
        state_values = trainer.V(all_x.unsqueeze(1), ts).squeeze(1)
        state_cost = state_values.mean().item()

        return {
            "control_cost": control_cost,
            "state_cost": state_cost,
            "total_cost": control_cost + state_cost,
        }

    trainer.plotter.compute_path_metrics = compute_trajnet_path_metrics

def evaluate(name: str, direction: str, args: argparse.Namespace) -> dict:
    if name not in CHECKPOINTS:
        raise KeyError(f"Unknown checkpoint name: {name}")

    if direction not in CHECKPOINTS[name]["directions"]:
        raise ValueError(f"{name} is available only for directions {CHECKPOINTS[name]['directions']}")

    run_out = args.output_dir / name / direction
    run_out.mkdir(parents=True, exist_ok=True)

    cfg = make_config(name, args)
    trainer = build_trainer(cfg)
    patch_single_cell_path_metrics(trainer)

    ckpt = checkpoint_path(name, direction)
    load_score_checkpoint(trainer, ckpt, direction)

    trainer.set_seed(args.seed + trainer.accelerator.process_index)
    trainer.net.eval()

    trainer.plotter.im_dir = str(run_out / "im")
    trainer.plotter.gif_dir = str(run_out / "gif")
    Path(trainer.plotter.im_dir).mkdir(parents=True, exist_ok=True)
    Path(trainer.plotter.gif_dir).mkdir(parents=True, exist_ok=True)

    metrics = trainer.plot_and_test_step(i=0, n=1, fb=direction)

    with open(run_out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    print(f"[OK] {name} direction={direction}")
    print(f"     checkpoint: {ckpt}")
    print(f"     outputs:    {run_out}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=sorted(CHECKPOINTS))
    parser.add_argument("--direction", choices=["f", "b"], default="f")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--make-gif", action="store_true", help="Also save trajectory GIFs.")
    parser.add_argument("--skip-single-cell", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="Use full evaluation sizes instead of quick reviewer defaults.")
    parser.add_argument("--output-dir", type=Path, default=REPRODUCE_DIR / "outputs")
    parser.add_argument(
        "--single-cell-data-root",
        type=Path,
        default=REPRODUCE_DIR / "single_cell_data",
        help="Directory containing dim2/eb_days.npz, dim5/eb_days.npz, dim50/eb_days.npz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list:
        for name, spec in CHECKPOINTS.items():
            print(f"{name}: directions={spec['directions']} group={spec['group']}")
        return

    if args.all:
        for name, spec in CHECKPOINTS.items():
            if args.skip_single_cell and spec["group"] == "single_cell":
                continue
            for direction in spec["directions"]:
                evaluate(name, direction, args)
        return

    if args.name is None:
        raise SystemExit("Pass --name NAME, --all, or --list.")

    evaluate(args.name, args.direction, args)


if __name__ == "__main__":
    main()