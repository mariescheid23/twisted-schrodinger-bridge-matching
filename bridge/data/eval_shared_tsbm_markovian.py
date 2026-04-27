import os
import copy
import torch
from omegaconf import OmegaConf
from accelerate import Accelerator

from bridge.trainer_tsbm import TSBM_Spline
from bridge.runners.config_getters import get_train_and_test_datasets


def latest_ckpt(run_dir, name):
    return os.path.join(run_dir, "checkpoints", name)

import re


def available_steps(run_dir, direction):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    pattern = re.compile(rf"^net_{direction}_001_(\d+)\.ckpt$")

    steps = set()
    for name in os.listdir(ckpt_dir):
        match = pattern.match(name)
        if match is not None:
            steps.add(int(match.group(1)))

    return steps


def common_checkpoint_step(tsbm_run, gsbm_run, direction):
    common = available_steps(tsbm_run, direction) & available_steps(gsbm_run, direction)
    if not common:
        raise FileNotFoundError(
            f"No common net_{direction}_001_*.ckpt checkpoint found for:\n"
            f"  TSBM: {tsbm_run}\n"
            f"  GSBM: {gsbm_run}"
        )

    # "oldest common" = smallest step. If you prefer latest, use max(common).
    return max(common)


def ckpt_name(prefix, direction, step):
    return f"{prefix}_{direction}_001_{step:07d}.ckpt"



def load_trainer(run_dir, direction="f", checkpoint_step=None):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    cfg = copy.deepcopy(cfg)

    cfg.start_from_checkpoint = True
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.num_workers = 0

    ckpt_dir = os.path.join(run_dir, "checkpoints")

    cfg.start_from_checkpoint = True
    cfg.checkpoint_pass = direction
    cfg.checkpoint_it = 1
    if checkpoint_step is None:
        checkpoint_step = max(available_steps(run_dir, direction))

    cfg.checkpoint_iter = checkpoint_step

    ckpt_dir = os.path.join(run_dir, "checkpoints")

    if direction == "f":
        cfg.checkpoint_f = os.path.join(ckpt_dir, ckpt_name("net", "f", checkpoint_step))
        cfg.optimizer_checkpoint_f = os.path.join(ckpt_dir, ckpt_name("optimizer", "f", checkpoint_step))
        if cfg.use_control_variate:
            cfg.checkpoint_cv_f = os.path.join(ckpt_dir, ckpt_name("cv_net", "f", checkpoint_step))

        cfg.checkpoint_b = None
        cfg.optimizer_checkpoint_b = None
        cfg.checkpoint_cv_b = None

    else:
        cfg.checkpoint_b = os.path.join(ckpt_dir, ckpt_name("net", "b", checkpoint_step))
        cfg.optimizer_checkpoint_b = os.path.join(ckpt_dir, ckpt_name("optimizer", "b", checkpoint_step))
        if cfg.use_control_variate:
            cfg.checkpoint_cv_b = os.path.join(ckpt_dir, ckpt_name("cv_net", "b", checkpoint_step))

        cfg.checkpoint_f = None
        cfg.optimizer_checkpoint_f = None
        cfg.checkpoint_cv_f = None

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


def build_tsbm_reference_cache(tsbm_trainer, fb, seed):
    tsbm_trainer.set_seed(seed)

    if tsbm_trainer.use_bidir:
        # independent coupling / pretraining cache
        tsbm_trainer.build_cache_dataloader(
            fb,
            n=1,
            first_it=True,
            training_stage="pretraining",
        )
        return {fb: tsbm_trainer.cache_dl[fb]}

    # non-bidir fallback
    tsbm_trainer.build_cache_dataloader(
        fb,
        n=1,
        first_it=True,
    )
    return tsbm_trainer.cache_dl


def main():
    gsbm_run = "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments3/gaussian_generalized_dim/gsbm_dim3"
    tsbm_run = "/home/labcmap/marie.scheid/projects/TSBM/twisted-schrodinger-bridge-matching/experiments3/gaussian_generalized_dim/tsbm_dim3"

    seeds = [0, 1, 2, 3, 4]
    num_batches = 200
    num_s_per_t = 64

    results = {}

    for fb in ["f", "b"]:
        tsbm = load_trainer(tsbm_run, direction=fb)
        gsbm = load_trainer(gsbm_run, direction=fb)

        tsbm_losses = []
        gsbm_losses = []
        tsbm_target_vars = []
        gsbm_target_vars = []
        tsbm_losses_excess = []
        gsbm_losses_excess = []

        for seed in seeds:
            ref_cache = build_tsbm_reference_cache(tsbm, fb=fb, seed=seed)

            m_tsbm = tsbm.estimate_tsbm_markovian_loss_no_cv(
                fb=fb,
                num_batches=num_batches,
                num_s_per_t=num_s_per_t,
                reference_cache_dl=ref_cache,
                eval_seed=seed,
            )

            m_gsbm = gsbm.estimate_tsbm_markovian_loss_no_cv(
                fb=fb,
                num_batches=num_batches,
                num_s_per_t=num_s_per_t,
                reference_cache_dl=ref_cache,
                eval_seed=seed,
            )

            tsbm_losses.append(float(m_tsbm[f"tsbm_markovian_loss_raw_{fb}"]))
            gsbm_losses.append(float(m_gsbm[f"tsbm_markovian_loss_raw_{fb}"]))

            tsbm_target_vars.append(float(m_tsbm[f"tsbm_markovian_target_var_{fb}"]))
            gsbm_target_vars.append(float(m_gsbm[f"tsbm_markovian_target_var_{fb}"]))

            tsbm_losses_excess.append(float(m_tsbm[f"tsbm_markovian_loss_diff_{fb}"]))
            gsbm_losses_excess.append(float(m_gsbm[f"tsbm_markovian_loss_diff_{fb}"]))

        results[fb] = {
            "tsbm_losses": tsbm_losses,
            "gsbm_losses": gsbm_losses,
            "tsbm_target_vars": tsbm_target_vars,
            "gsbm_target_vars": gsbm_target_vars,
            "tsbm_losses_excess": tsbm_losses_excess,
            "gsbm_losses_excess": gsbm_losses_excess,

        }

    print("\n========== SHARED TSBM MARKOVIAN EVAL ==========")

    for fb in ["f", "b"]:
        r = results[fb]

        tsbm_raw_mean = sum(r["tsbm_losses"]) / len(r["tsbm_losses"])
        gsbm_raw_mean = sum(r["gsbm_losses"]) / len(r["gsbm_losses"])
        tsbm_var_mean = sum(r["tsbm_target_vars"]) / len(r["tsbm_target_vars"])
        gsbm_var_mean = sum(r["gsbm_target_vars"]) / len(r["gsbm_target_vars"])
        tsbm_excess_mean = sum(r["tsbm_losses_excess"]) / len(r["tsbm_losses_excess"])
        gsbm_excess_mean = sum(r["gsbm_losses_excess"]) / len(r["gsbm_losses_excess"])

        print(f"\nDirection {fb}")
        print(f"TSBM raw mean: {tsbm_raw_mean}")
        print(f"GSBM raw mean: {gsbm_raw_mean}")
        print(f"raw gap GSBM - TSBM: {gsbm_raw_mean - tsbm_raw_mean}")

        print(f"TSBM excess losses: {r['tsbm_losses_excess']}")
        print(f"GSBM excess losses: {r['gsbm_losses_excess']}")
        print(f"TSBM excess mean: {tsbm_excess_mean}")
        print(f"GSBM excess mean: {gsbm_excess_mean}")
        print(f"excess gap GSBM - TSBM: {gsbm_excess_mean - tsbm_excess_mean}")

        print(f"TSBM target var mean: {tsbm_var_mean}")
        print(f"GSBM target var mean: {gsbm_var_mean}")
        print(f"target var gap GSBM - TSBM: {gsbm_var_mean - tsbm_var_mean}")

if __name__ == "__main__":
    main()
