"""Evaluate released score checkpoints without running training.

Checkpoint names follow {gsb_method}_{setting}.ckpt. An optional
_pretraining or _finetuning suffix records the stage of a
bidirectional run without changing the evaluation interface.

Examples
--------
List released checkpoints::

    python reproduce_exp/evaluate.py --list

Run a quick smoke test::

    python reproduce_exp/evaluate.py --name tsbm_stunnel_2d --num-runs 1

Run the paper-size evaluation (eight metric runs, plots for run 0 only)::

    python reproduce_exp/evaluate.py --name tsbm_stunnel_2d --full --make-gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict


REPO_DIR = Path(__file__).resolve().parents[1]
CONF_DIR = REPO_DIR / "conf"
REPRODUCE_DIR = REPO_DIR / "reproduce_exp"
CHECKPOINTS_DIR = REPRODUCE_DIR / "checkpoints"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from bridge.models.utils import get_state_dict
from bridge.runners.config_getters import get_train_and_test_datasets
from bridge.trainer_tsbm import TSBM_Spline


def checkpoint_names() -> tuple[str, ...]:
    """Return the names of all score checkpoints available for evaluation."""
    return tuple(sorted(path.stem for path in CHECKPOINTS_DIR.rglob("*.ckpt")))


def checkpoint_path(name: str) -> Path:
    """Return the unique released checkpoint matching `name`."""
    matches = list(CHECKPOINTS_DIR.rglob(f"{name}.ckpt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one checkpoint named {name}.ckpt, found: {matches}"
        )
    return matches[0]


def checkpoint_config(name: str) -> tuple[str, str, str | None]:
    """Infer the Hydra method, setting and optional training stage from a name."""
    gsb_method, setting = name.split("_", maxsplit=1)
    stage = None
    for suffix in ("pretraining", "finetuning"):
        if setting.endswith(f"_{suffix}"):
            setting = setting.removesuffix(f"_{suffix}")
            stage = suffix
            break

    if gsb_method not in {"tsbm", "gsbm"}:
        raise ValueError(f"Unknown GSB method in checkpoint name: {name}")

    setting_path = CONF_DIR / "setting" / f"{setting}.yaml"
    if not setting_path.exists():
        raise FileNotFoundError(
            f"No Hydra setting found for {name}: expected {setting_path}"
        )

    return gsb_method, setting, stage


def make_config(
    name: str,
    args: argparse.Namespace,
    seed: int,
    make_plots: bool,
):
    """Compose the experiment config and apply evaluation-only parameters."""
    gsb_method, setting, _ = checkpoint_config(name)
    overrides = [
        f"setting={setting}",
        f"gsb_method={gsb_method}",
        "LOGGER=NONE",
    ]

    with initialize_config_dir(version_base=None, config_dir=str(CONF_DIR)):
        cfg = compose(config_name="config", overrides=overrides)

    with open_dict(cfg):
        # Values for the evaluation process.
        cfg.seed = seed
        cfg.device = args.device
        cfg.num_workers = 0
        cfg.pin_memory = False
        cfg.resume_from_checkpoint = False
        cfg.use_control_variate = False
        cfg.checkpoint_dir = str(args.output_dir / "_unused_checkpoints")
        cfg.make_gif = make_plots and args.make_gif

        # The plotter uses a missing/None plot config as "metrics only" mode.
        if not make_plots:
            cfg.plot = None

        # Quick mode changes only evaluation sizes. --full uses the config as-is.
        if not args.full:
            cfg.dataset.test_dataset_size = 256
            cfg.test_batch_size = 256
            cfg.test_num_steps = 80
            cfg.log_num_times = 80
            cfg.plot_npar = 128
            cfg.plot_num_times = 10

        # Released single-cell data are external to the score checkpoint.
        if cfg.cost_name == "single_cell":
            data_path = (
                Path(args.single_cell_data_root)
                / f"dim{int(cfg.dim)}"
                / "eb_days.npz"
            )
            if not data_path.exists():
                raise FileNotFoundError(
                    f"Single-cell data not found: {data_path}\n"
                    "Pass --single-cell-data-root /path/to/clean_data"
                )
            cfg.dataset.npz_path = str(data_path)
            cfg.single_cell.data_path = str(data_path)

    OmegaConf.resolve(cfg)
    return cfg


def build_trainer(cfg) -> TSBM_Spline:
    """Build the common sampling interface used by every checkpoint."""
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or mps.")
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use --device cpu or cuda.")

    accelerator = Accelerator(cpu=cfg.device == "cpu", split_batches=True)
    if accelerator.device.type != cfg.device:
        raise RuntimeError(
            f"Requested {cfg.device}, but Accelerator selected "
            f"{accelerator.device.type}."
        )

    datasets = get_train_and_test_datasets(cfg)
    init_ds, final_ds, test_init_ds, test_final_ds, shape_x = datasets
    return TSBM_Spline(
        init_ds,
        final_ds,
        test_init_ds,
        test_final_ds,
        shape_x,
        cfg,
        accelerator=accelerator,
    )


def load_score_checkpoint(trainer: TSBM_Spline, path: Path) -> None:
    """Load the score network; optimizer and CV checkpoints are not required."""
    state_dict = torch.load(path, map_location=trainer.device, weights_only=True)
    score_model = trainer.accelerator.unwrap_model(trainer.net)
    try:
        score_model.load_state_dict(state_dict)
    except RuntimeError:
        score_model.load_state_dict(get_state_dict(state_dict))


def patch_single_cell_metrics(trainer: TSBM_Spline) -> None:
    """Use the continuous-time single-cell optimality metric from the paper.
    The generic discrete and continuous cost metric and the single-cell state 
    cost currently expect different kinds of time inputs."""
    if trainer.args.cost_name != "single_cell":
        return

    trainer.plotter.path_metric_keys = [
        "control_cost",
        "state_cost",
        "total_cost",
    ]

    def compute_path_metrics(all_x, all_pred, ts):
        control_cost = 0.5 * (all_pred**2).sum(dim=-1).mean().item()
        state_cost = trainer.V(all_x.unsqueeze(1), ts).squeeze(1).mean().item()
        return {
            "control_cost": control_cost,
            "state_cost": state_cost,
            "total_cost": control_cost + state_cost,
        }

    trainer.plotter.compute_path_metrics = compute_path_metrics


def paper_metrics(metrics: dict, direction: str) -> dict[str, float]:
    """Select and rename only the metrics reported in the main paper."""
    feasibility_key = "Sinkhorn_final" if direction == "f" else "Sinkhorn_init"
    required = {feasibility_key, "total_cost"}
    missing = required.difference(metrics)
    if missing:
        raise KeyError(
            f"Missing paper metrics {sorted(missing)}; available: {sorted(metrics)}"
        )
    return {
        "feasibility": float(metrics[feasibility_key]),
        "optimality": float(metrics["total_cost"]),
    }


def evaluate_direction(
    trainer: TSBM_Spline,
    name: str,
    direction: str,
    run: int,
    seed: int,
    args: argparse.Namespace,
    make_plots: bool,
) -> dict:
    """Sample and compute paper metrics in one direction for one seed."""
    trainer.set_seed(seed + trainer.accelerator.process_index)
    trainer.net.eval()

    if make_plots and trainer.plotter.plot_cfg is not None:
        output_dir = args.output_dir / name / f"run_{run:02d}" / direction
        trainer.plotter.im_dir = str(output_dir / "images")
        trainer.plotter.gif_dir = str(output_dir / "gifs")
        trainer.plotter.make_gif = args.make_gif

    metrics = paper_metrics(
        trainer.plotter(i=0, n=1, fb=direction),
        direction,
    )
    print(
        f"[OK] {name} run={run} seed={seed} direction={direction} "
        f"feasibility={metrics['feasibility']:.6g} "
        f"optimality={metrics['optimality']:.6g}"
    )
    return {
        "experiment": name,
        "run": run,
        "seed": seed,
        "direction": direction,
        **metrics,
    }


def evaluate_experiment(name: str, args: argparse.Namespace) -> pd.DataFrame:
    """Evaluate both directions, save per-run metrics and their mean/std."""
    output_dir = args.output_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_path(name)
    rows = []

    for run in range(args.num_runs):
        seed = args.seed + run
        make_plots = run == args.plot_run
        cfg = make_config(name, args, seed, make_plots)
        trainer = build_trainer(cfg)
        patch_single_cell_metrics(trainer)
        load_score_checkpoint(trainer, checkpoint)

        # Score networks expose both directions regardless of the training mode.
        for direction in ("f", "b"):
            rows.append(
                evaluate_direction(
                    trainer,
                    name,
                    direction,
                    run,
                    seed,
                    args,
                    make_plots,
                )
            )

        trainer.clear()
        if trainer.device.type == "mps":
            torch.mps.empty_cache()

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "metrics_runs.csv", index=False)

    summary = (
        runs.groupby(["experiment", "direction"], as_index=False)
        .agg(
            num_runs=("run", "count"),
            feasibility_mean=("feasibility", "mean"),
            feasibility_std=("feasibility", "std"),
            optimality_mean=("optimality", "mean"),
            optimality_std=("optimality", "std"),
        )
    )
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    print(f"[DONE] {name}: {output_dir}")
    return runs


def parse_args() -> argparse.Namespace:
    """Parse and validate the evaluation command line."""
    names = checkpoint_names()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=names)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--skip-single-cell", action="store_true")
    parser.add_argument("--make-gif", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-runs", type=int, default=8)
    parser.add_argument("--plot-run", type=int, default=0)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use evaluation sizes from the setting config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPRODUCE_DIR / "outputs",
    )
    parser.add_argument(
        "--single-cell-data-root",
        type=Path,
        default=REPRODUCE_DIR / "single_cell_data",
        help="Directory containing dim2/dim5/dim50/eb_days.npz.",
    )
    args = parser.parse_args()

    if args.num_runs < 1:
        parser.error("--num-runs must be at least 1")
    if not 0 <= args.plot_run < args.num_runs:
        parser.error("--plot-run must be between 0 and --num-runs - 1")
    if not (args.list or args.all or args.name):
        parser.error("pass --name NAME, --all, or --list")
    return args


def main() -> None:
    """Run one, all, or a listing of the released evaluations."""
    args = parse_args()
    names = checkpoint_names()

    if args.list:
        for name in names:
            print(name)
        return

    selected = names if args.all else (args.name,)
    if args.skip_single_cell:
        selected = tuple(name for name in selected if "single_cell" not in name)

    for name in selected:
        evaluate_experiment(name, args)


if __name__ == "__main__":
    main()
