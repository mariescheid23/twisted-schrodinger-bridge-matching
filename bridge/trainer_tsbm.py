import os
from collections import OrderedDict

import time
import math
import torch
import numpy as np
import hydra
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from tqdm import trange
import matplotlib.pyplot as plt

from .sde import *
from .data import *
from .data.utils import gather
from .models.utils import get_state_dict
from .sde.diffusion_bridge import get_sde_timesteps
from .spline import ZeroBaseDrift, BrownianBridgeDrift
from .spline import gaussian_path as gpath_lib
from .runners import *
from .runners.config_getters import get_model, get_optimizer, get_plotter, get_logger, get_state_cost
from .runners.plotters import save_fig, plot_conditional_bridge_kl
from .data.metrics import compute_conditional_bridge_kl

DISC_STATE_COSTS = ['quadratic', 'kl_div']  # discrete time state cost names


def _cfg_get(cfg, name, default):
    if cfg is None:
        return default
    try:
        value = getattr(cfg, name)
    except Exception:
        return default
    return default if value is None else value


class DirectionalScoreWrapper(torch.nn.Module):
    def __init__(self, net, fb):
        super().__init__()
        self.net = net
        self.fb = fb

    def forward(self, x, t):
        return self.net(x, t, fb=self.fb)


class TSBM:
    def __init__(self, init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=None):
        self.accelerator = accelerator
        self.device = self.accelerator.device

        self.args = args

        self.init_ds = init_ds
        self.final_ds = final_ds
        self.test_init_ds = test_init_ds
        self.test_final_ds = test_final_ds
        self.shape_x = shape_x
        self.len_ds = len(self.init_ds)
        self.len_test_ds = len(self.test_init_ds)

        # general SB params
        self.T = self.args.T
        self.sigma = self.args.sigma
        self.first_coupling = self.args.first_coupling
        self.n_imf = self.args.outer_iters
        self.starting_direction = self.args.fb_sequence[0]
        assert self.starting_direction in ['f', 'b']

        # train/test params
        self.eps = self.args.eps_train
        self.eps_test = self.args.eps_test
        self.N = int(self.args.train_num_steps)  # (num_steps+1) = number of time-steps on (0,T)
        self.test_N = int(self.args.test_num_steps)
        self.batch_size = int(self.args.batch_size)
        self.loss_scale = self.args.loss_scale
        self.grad_clipping = self.args.grad_clipping
        self.num_epochs = int(self.args.num_epochs)
        self.num_iter = (self.len_ds * self.num_epochs) // self.batch_size
        self.loss_param = self.args.loss_param
        self.use_control_variate = self.args.use_control_variate
        self.use_target_annealing = self.args.use_target_annealing
        self.max_iter_annealing = (self.len_ds * min(int(self.args.max_epoch_annealing),
                                                     self.num_epochs)) // self.batch_size
        self.max_ratio_annealing = self.args.max_ratio_annealing
        assert 0. <= self.max_ratio_annealing <= 1.0, 'The annealing maximum ratio should be set between 0. and 1.'

        # GSBM pretraining
        self.num_iter_gsbm_pretraining = 0

        print('Num SGD iterations per Markovian projection training:', self.num_iter)

        # control points for conditional sampling
        self.N_mean = None

        # need to sample pairs of time-steps
        self.sample_s = True
        self.num_s_per_t = int(self.args.num_s_per_t)

        # Langevin sampler
        self.langevin = None

        # set time discretization for train setting
        self.sde_ts, dt_train = get_sde_timesteps(self.T, self.N, self.eps, self.device)
        assert 2 * self.eps <= dt_train, 'Decrease train_num_steps or eps_train.'

        # set time discretization fo test setting
        self.test_sde_ts, dt_test = get_sde_timesteps(self.T, self.test_N, self.eps_test, self.device)
        assert 2 * self.eps_test <= dt_test, 'Decrease test_num_steps or eps_test.'

        # get state cost
        self.build_state_cost()

        # bidirectional/shared-score options
        self.bidir_cfg = _cfg_get(args, "bidir", None)
        self.use_bidir = self.bidir_cfg is not None
        self.shared_fb_embedding = bool(_cfg_get(args, "shared_fb_embedding", False))
        if self.use_bidir:
            assert self.shared_fb_embedding, (
                "bidir training is only supported with shared_fb_embedding=True. "
                "Use bidir=null for the original alternating training.")
            self.pretrain_epochs = int(_cfg_get(self.bidir_cfg, "pretrain_epochs", max(1, self.num_epochs // 10)))
            self.finetune_epochs = int(_cfg_get(self.bidir_cfg, "finetune_epochs", self.num_epochs))

            self.pretrain_refresh_every = int(
                _cfg_get(self.bidir_cfg, "pretrain_refresh_every", self.pretrain_epochs))
            self.finetune_refresh_every = int(
                _cfg_get(self.bidir_cfg, "finetune_refresh_every", 1))

            self.pretrain_lr = float(_cfg_get(self.bidir_cfg, "pretrain_lr", self.args.sbm_lr))
            self.finetune_lr = float(_cfg_get(self.bidir_cfg, "finetune_lr", self.args.sbm_lr))
            self.pretrain_cv_lr = float(_cfg_get(self.bidir_cfg, "pretrain_cv_lr", self.args.cv_lr))
            self.finetune_cv_lr = float(_cfg_get(self.bidir_cfg, "finetune_cv_lr", self.args.cv_lr))

        # run from checkpoint
        self.ckpt_dir = self.args.checkpoint_dir
        self.build_checkpoints()

        # get models
        self.build_models()

        # get optimizers
        self.build_optimizers()

        # get loggers
        self.logger = self.get_logger('train_logs')
        self.save_logger = self.get_logger('test_logs')

        # get data
        self.build_save_dataloaders()
        self.cache_batch_size = min(int(self.args.cache_batch_size) * self.accelerator.num_processes, self.len_ds)
        # Adjust automatically to num_processes

        self.plot_npar = min(int(self.args.plot_npar), self.len_test_ds)
        self.plotter = self.get_plotter()

        self.stride = self.len_ds * int(self.args.test_epoch_stride) // self.batch_size
        self.stride_log = self.len_ds * int(self.args.log_epoch_stride) // self.batch_size
        self.stride_ckpt = self.len_ds * int(self.args.save_epoch_stride) // self.batch_size

    # Conventions of the paper:
    # - x0 refers to time 0
    # - x1 refers to time T
    # - when sampling from backward SDE 0 ->T, we evaluate the net from T to 0

    def score_forward(self, fb, x, t):
        if self.use_bidir:
            return self.net(x, t, fb=fb)
        return self.net[fb](x, t, fb=fb)

    def set_seed(self, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)

    def clear(self):
        self.accelerator.free_memory()
        torch.cuda.empty_cache()

    def compute_current_step(self, i, n):
        return i + self.num_iter * (n - 1)

    def compute_prev_it(self, forward_or_backward, n):
        if forward_or_backward == 'b':
            prev_direction = 'f'
            prev_n = n - 1 if self.starting_direction == 'b' else n
        else:
            prev_direction = 'b'
            prev_n = n if self.starting_direction == 'b' else n - 1
        return prev_direction, prev_n

    def compute_next_it(self, forward_or_backward, n):
        if forward_or_backward == 'b':
            next_direction = 'f'
            next_n = n if self.starting_direction == 'b' else n + 1
        else:
            next_direction = 'b'
            next_n = n + 1 if self.starting_direction == 'b' else n
        return next_direction, next_n

    def build_state_cost(self):
        """Builds the state cost function:
        - either continuous-time state cost (including zero state cost)
        - or discrete-time state cost"""
        self.V = get_state_cost(self.args)

        # The following attributes are only used for discrete time state costs
        self.disc_cost_times = None
        self.K = None
        self.discrete_cfg = None

        if self.args.cost_name in DISC_STATE_COSTS:
            self.disc_cost_times = self.V.y_times
            self.K = self.V.K
            self.discrete_cfg = {'cost_times': self.disc_cost_times, 'num_cost_times': self.K}
            print('cfg', self.discrete_cfg)
            self.V.get_num_cost_times_per_t = self.get_num_cost_times_per_t

            # TODO (discrete time cost): add specific cost times into sde_ts if there are not already comprised


    def build_control_times(self):
        """Build the times for mean control points (including boundaries 0 and T).
            - control_point_indexes: (N_mean,) : indexes associated with self.sde_ts."""
        # uniform spacing between 0 and T, taken in 'f' direction -> first index : time 0, last index : time T
        self.control_point_indexes = torch.linspace(0, self.N, self.N_mean).long()

        # TODO (discrete time cost): add control point indexes corresponding to cost times

    def get_num_cost_times_per_t(self, t, fb='f'):
        """ Returns the number of cost times strictly greater than t ('f') or strictly lower than t ('b).
        This is only used with discrete-time state cost.

        - t (B,1)
        - fb: 'f' or 'b'

        -> num: (B,1) with values in {0, ..., self.K}"""
        assert self.disc_cost_times is not None, "This function is only supported for discrete time cost function."
        if fb == 'f':
            start = torch.searchsorted(self.disc_cost_times, t.contiguous(), right=True)  # (B,1)
            num = self.K - start  # in [0, ..., K]
        else:
            end = torch.searchsorted(self.disc_cost_times, t.contiguous(), right=False)  # (B,1)
            num = end  # in [0, ..., K]
        return num

    def build_checkpoints(self):
        self.ckpt_prefixes = ["net_b", "cv_net_b", "optimizer_b", "net_f", "cv_net_f", "optimizer_f"]
        if self.use_bidir:
            self.ckpt_prefixes += [
                "net_pretraining",
                "net_finetuning",
                "optimizer_pretraining",
                "optimizer_finetuning",]

        self.cache_dir = './cache/'
        if self.accelerator.is_main_process:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            os.makedirs(self.cache_dir, exist_ok=True)

        self.resume = self.args.start_from_checkpoint

        if not self.resume:
            self.checkpoint_it = 1
            self.checkpoint_pass = self.starting_direction
            self.step = 1
            print("Starting training from scratch.")
            return

        self.checkpoint_it = self.args.checkpoint_it
        self.checkpoint_pass = self.args.checkpoint_pass
        self.step = self.args.checkpoint_iter

        if self.use_bidir:
            assert self.checkpoint_pass in ["pretraining", "finetuning"]
            self.bidir_cache_was_built = True

            if self.checkpoint_pass == "pretraining":
                assert self.args.checkpoint_pretraining is not None
                self.checkpoint_pretraining = hydra.utils.to_absolute_path(self.args.checkpoint_pretraining)
                self.optimizer_checkpoint_pretraining = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_pretraining )

                if self.use_control_variate:
                    self.checkpoint_cv_pretraining = hydra.utils.to_absolute_path(self.args.checkpoint_cv_pretraining)

            if self.checkpoint_pass == "finetuning":
                assert self.args.checkpoint_finetuning is not None
                self.checkpoint_finetuning = hydra.utils.to_absolute_path(self.args.checkpoint_finetuning)
                self.optimizer_checkpoint_finetuning = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_finetuning )

                if self.use_control_variate:
                    self.checkpoint_cv_finetuning = hydra.utils.to_absolute_path(self.args.checkpoint_cv_finetuning)

            print( f"Resuming bidirectional training at stage {self.checkpoint_pass}, "
                f"iter {self.checkpoint_it}, step {self.step}.")
            return

        # old non-bidir logic below unchanged
        self.resume_b = self.args.checkpoint_b is not None
        self.resume_f = self.args.checkpoint_f is not None
        assert self.resume_f or self.resume_b, 'Starting from checkpoint without saved models.'

        print(
            f"Resuming training at iter {self.checkpoint_it}: "
            f"{self.checkpoint_pass} step {self.args.checkpoint_iter}." )

        if self.resume_b:
            self.checkpoint_b = hydra.utils.to_absolute_path(self.args.checkpoint_b)
            if self.use_control_variate:
                self.checkpoint_cv_b = hydra.utils.to_absolute_path(self.args.checkpoint_cv_b)
            self.optimizer_checkpoint_b = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_b)

        if self.resume_f:
            self.checkpoint_f = hydra.utils.to_absolute_path(self.args.checkpoint_f)
            if self.use_control_variate:
                self.checkpoint_cv_f = hydra.utils.to_absolute_path(self.args.checkpoint_cv_f)
            self.optimizer_checkpoint_f = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_f)


    def build_models(self):
        if self.shared_fb_embedding:
            net_shared, cv_net_f = get_model(self.args, 'f')
            _, cv_net_b = get_model(self.args, 'b')

            if self.resume and self.use_bidir:
                if self.checkpoint_pass == "pretraining":
                    score_ckpt = self.checkpoint_pretraining
                    cv_ckpt = getattr(self, "checkpoint_cv_pretraining", None)
                else:
                    score_ckpt = self.checkpoint_finetuning
                    cv_ckpt = getattr(self, "checkpoint_cv_finetuning", None)

                try:
                    net_shared.load_state_dict(torch.load(score_ckpt))
                except:
                    state_dict = torch.load(score_ckpt)
                    net_shared.load_state_dict(get_state_dict(state_dict))

                if self.use_control_variate:
                    state_dict_cv = torch.load(cv_ckpt)
                    cv_net_f.load_state_dict({ k.removeprefix("f."): v for k, v in state_dict_cv.items() if k.startswith("f.") })
                    cv_net_b.load_state_dict({ k.removeprefix("b."): v for k, v in state_dict_cv.items() if k.startswith("b.") })


            elif self.resume:
                score_ckpt = None
                if self.resume_f and self.resume_b:
                    score_ckpt = self.checkpoint_f if self.checkpoint_pass == 'f' else self.checkpoint_b
                elif self.resume_f:
                    score_ckpt = self.checkpoint_f
                elif self.resume_b:
                    score_ckpt = self.checkpoint_b

                if score_ckpt is not None:
                    try:
                        net_shared.load_state_dict(torch.load(score_ckpt))
                    except:
                        state_dict = torch.load(score_ckpt)
                        net_shared.load_state_dict(get_state_dict(state_dict))

                if self.use_control_variate:
                    if self.resume_f:
                        try:
                            cv_net_f.load_state_dict(torch.load(self.checkpoint_cv_f))
                        except:
                            state_dict_cv = torch.load(self.checkpoint_cv_f)
                            cv_net_f.load_state_dict(get_state_dict(state_dict_cv))

                    if self.resume_b:
                        try:
                            cv_net_b.load_state_dict(torch.load(self.checkpoint_cv_b))
                        except:
                            state_dict_cv = torch.load(self.checkpoint_cv_b)
                            cv_net_b.load_state_dict(get_state_dict(state_dict_cv))


            net_shared = self.accelerator.prepare(net_shared)
            self.net_shared = net_shared

            if self.use_bidir:
                self.net = net_shared
            else:
                self.net = {'f': net_shared, 'b': net_shared}

            if not self.use_control_variate:
                self.cv_net_shared = None
                self.cv_net = {'f': None, 'b': None}
            elif self.use_bidir:
                cv_net_f = self.accelerator.prepare(cv_net_f)
                cv_net_b = self.accelerator.prepare(cv_net_b)
                self.cv_net_shared = None
                self.cv_net = torch.nn.ModuleDict({'f': cv_net_f, 'b': cv_net_b})
            else:
                cv_net_f = self.accelerator.prepare(cv_net_f)
                cv_net_b = self.accelerator.prepare(cv_net_b)
                self.cv_net_shared = None
                self.cv_net = torch.nn.ModuleDict({'f': cv_net_f, 'b': cv_net_b})
            return

        net_f, cv_net_f = get_model(self.args, 'f')
        net_b, cv_net_b = get_model(self.args, 'b')

        if self.resume:
            if self.resume_f:
                try:
                    net_f.load_state_dict(torch.load(self.checkpoint_f))
                    if self.use_control_variate:
                        cv_net_f.load_state_dict(torch.load(self.checkpoint_cv_f))
                except:
                    state_dict = torch.load(self.checkpoint_f)
                    new_state_dict = get_state_dict(state_dict)
                    net_f.load_state_dict(new_state_dict)
                    if self.use_control_variate:
                        state_dict_cv = torch.load(self.checkpoint_cv_f)
                        new_state_dict_cv = get_state_dict(state_dict_cv)
                        cv_net_f.load_state_dict(new_state_dict_cv)

            if self.resume_b:
                try:
                    net_b.load_state_dict(torch.load(self.checkpoint_b))
                    if self.use_control_variate:
                        cv_net_b.load_state_dict(torch.load(self.checkpoint_cv_b))
                except:
                    state_dict = torch.load(self.checkpoint_b)
                    new_state_dict = get_state_dict(state_dict)
                    net_b.load_state_dict(new_state_dict)
                    if self.use_control_variate:
                        state_dict_cv = torch.load(self.checkpoint_cv_b)
                        new_state_dict_cv = get_state_dict(state_dict_cv)
                        cv_net_b.load_state_dict(new_state_dict_cv)

        net_f = self.accelerator.prepare(net_f)
        net_b = self.accelerator.prepare(net_b)
        self.net = torch.nn.ModuleDict({'f': net_f, 'b': net_b})
        self.cv_net_shared = None
        if self.use_control_variate:
            cv_net_f = self.accelerator.prepare(cv_net_f)
            cv_net_b = self.accelerator.prepare(cv_net_b)
            self.cv_net = torch.nn.ModuleDict({'f': cv_net_f, 'b': cv_net_b})
        else:
            self.cv_net = {'f': None, 'b': None}

    def set_bidir_optimizer_lr(self, training_stage):
        assert training_stage in ["pretraining", "finetuning"]

        score_lr = self.pretrain_lr if training_stage == "pretraining" else self.finetune_lr
        cv_lr = self.pretrain_cv_lr if training_stage == "pretraining" else self.finetune_cv_lr

        opt = self.optimizer.optimizer if hasattr(self.optimizer, "optimizer") else self.optimizer

        for group in opt.param_groups:
            group["lr"] = score_lr

        if self.use_control_variate and len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = cv_lr

    def build_optimizers(self):
        if self.use_bidir and self.shared_fb_embedding:
            cv_net = self.cv_net if self.use_control_variate else None
            optimizer = get_optimizer(self.net, cv_net, self.args)

            if self.resume:
                if self.checkpoint_pass == "pretraining":
                    opt_ckpt = self.optimizer_checkpoint_pretraining
                elif self.checkpoint_pass == "finetuning":
                    opt_ckpt = self.optimizer_checkpoint_finetuning
                else:
                    opt_ckpt = None

                if opt_ckpt is not None:
                    optimizer.load_state_dict(torch.load(opt_ckpt))

            self.optimizer = self.accelerator.prepare(optimizer)
            return

        optimizer_f = get_optimizer(self.net['f'], self.cv_net['f'], self.args)
        optimizer_b = get_optimizer(self.net['b'], self.cv_net['b'], self.args)
        self.cv_optimizer = None

        if self.resume:
            if self.resume_f:
                optimizer_f.load_state_dict(torch.load(self.optimizer_checkpoint_f))
            if self.resume_b:
                optimizer_b.load_state_dict(torch.load(self.optimizer_checkpoint_b))

        self.optimizer = {'f': optimizer_f, 'b': optimizer_b}

    def get_logger(self, name='logs'):
        return get_logger(self.args, name)

    def get_plotter(self):
        return get_plotter(self, self.args)

    def accelerate(self, forward_or_backward):
        if self.use_bidir:
            return

        if self.use_control_variate:
            (self.net[forward_or_backward], self.cv_net[forward_or_backward],
             self.optimizer[forward_or_backward]) = self.accelerator.prepare(
                self.net[forward_or_backward], self.cv_net[forward_or_backward], self.optimizer[forward_or_backward])
        else:
            (self.net[forward_or_backward], self.optimizer[forward_or_backward]) = self.accelerator.prepare(
                self.net[forward_or_backward], self.optimizer[forward_or_backward])

    def build_dataloader(self, ds, batch_size, shuffle=True, drop_last=True, repeat=True):
        def worker_init_fn(worker_id):
            np.random.seed(
                np.random.get_state()[1][0] + worker_id + self.accelerator.process_index * self.args.num_workers)

        dl_kwargs = {"num_workers": self.args.num_workers,
                     "pin_memory": self.args.pin_memory,
                     "worker_init_fn": worker_init_fn}

        dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **dl_kwargs)
        dl = self.accelerator.prepare(dl)
        if repeat:
            dl = repeater(dl)
        return dl

    def build_save_dataloaders(self):
        """Dataloaders for test metrics and plots"""

        self.test_batch_size = min(int(self.args.test_batch_size) * self.accelerator.num_processes, self.len_test_ds)
        # Adjust automatically to num_processes

        self.save_dls_dict = {}
        self.save_test_init_dl = self.build_dataloader(self.test_init_ds, batch_size=self.test_batch_size,
                                                       shuffle=False, repeat=False)
        self.save_dls_dict["init"] = self.save_test_init_dl
        self.save_test_final_dl = self.build_dataloader(self.test_final_ds, batch_size=self.test_batch_size,
                                                        shuffle=False, repeat=False)
        self.save_dls_dict["final"] = self.save_test_final_dl

        self.cache_dl = {"f": None, "b": None}
        self.bidir_cache_was_built = getattr(self, "bidir_cache_was_built", False)
        self.cache_init_dl = None

    def get_sample_net(self, fb):
        net = self.net if self.use_bidir else self.net[fb]
        sample_net = DirectionalScoreWrapper(net, fb)
        sample_net = sample_net.to(self.device)
        sample_net.eval()
        return sample_net

    def get_control_point_times(self, sample_direction):
        """
        According to sample_direction, returns (in increasing order):
        - t_space, (N_mean,): grid time of control points
        """
        index_to_save = self.control_point_indexes
        ts = self.sde_ts[sample_direction].clone()
        if sample_direction == 'b':
            ts = torch.flip(ts, dims=[0])
        t_space = ts[index_to_save]
        return t_space

    def build_cache_dataloader(self, forward_or_backward, n, first_it=False, training_stage="finetuning"):
        """
        Builds a cache dataloader based on the Reciprocal projection in direction forward_or_backward at iteration n.
        - if first_it : initializes the control points with the linear interpolant
        - else: initializes the control points by sampling from the previous learned SDE at the mean control times
        Then, applies the variational optimization to build the cache dataloader (this stage is skipped in DSBM).
        """
        if self.use_bidir and training_stage == "finetuning":
            sample_direction = "b" if forward_or_backward == "f" else "f"
        else:
            sample_direction, _ = self.compute_prev_it(forward_or_backward, n)
        sample_net = self.get_sample_net(sample_direction)
        control_point_times = self.get_control_point_times(sample_direction)
        # control times are always given in increasing order

        bidir_sde_cache = self.use_bidir and training_stage == "finetuning"
        if bidir_sde_cache:
            set_ds = self.final_ds if forward_or_backward == 'f' else self.init_ds
            set_dl = iter(self.build_dataloader(set_ds, batch_size=self.cache_batch_size,
                                                repeat=False, drop_last=False))
            num_batches = math.ceil(len(set_ds) / self.cache_batch_size)
        else:
            # Initial dataset -> build new dataloader
            self.cache_init_dl = iter(
                self.build_dataloader(self.init_ds, batch_size=self.cache_batch_size, repeat=False, drop_last=False))

            # Final dataset -> build new dataloader
            self.cache_final_dl = iter(
                self.build_dataloader(self.final_ds, batch_size=self.cache_batch_size, repeat=False, drop_last=False))

            num_batches = math.ceil(self.len_ds / self.cache_batch_size)

        self.accelerator.print(f"Building Conditional Sampler from {num_batches} data batches...")
        cond_outputs = []
        start = time.time()

        for index_batch in range(num_batches):
            if bidir_sde_cache:
                x_start = next(set_dl)[0]
                with torch.no_grad():
                    x_t, _, _ = self.langevin.sample_sde(x_start, sample_net, sample_direction,
                                                         self.sde_ts, self.control_point_indexes)
                if sample_direction == 'f':
                    x0 = x_start
                    x1 = x_t[:, -1]
                else:
                    x0 = x_t[:, -1]
                    x1 = x_start
                    x_t = torch.flip(x_t, dims=[1])
            else:
                x0 = next(self.cache_init_dl)[0]
                x1 = next(self.cache_final_dl)[0]
                B = x0.shape[0]
                if first_it or training_stage=="pretraining":
                    # Linear interpolant to initialize the control points
                    control_point_times_ = control_point_times.view(1, self.N_mean, 1)
                    coeff0 = 1. - control_point_times_ / self.T
                    x_t = coeff0 * x0.view(B, 1, *self.shape_x) + (1. - coeff0) * x1.view(
                        B, 1, *self.shape_x)
                else:
                    # Compute the samples from previous SDE to initialize the control points
                    x_start = x0 if sample_direction == 'f' else x1
                    with torch.no_grad():
                        x_t, _, _ = self.langevin.sample_sde(x_start, sample_net, sample_direction,
                                                             self.sde_ts, self.control_point_indexes)
                    # Update the terminal state with the output of SDE simulation
                    if sample_direction == 'f':
                        x1 = x_t[:, -1]
                    else:
                        x0 = x_t[:, -1]

                    # Put the trajectory forward in time if needed
                    if sample_direction == "b":
                        x_t = torch.flip(x_t, dims=[1])

                assert x_t.shape == (B, self.N_mean, *self.shape_x)

            # Create and fit the conditional sampler with spline model == Reciprocal projection
            # nothing happens here in DSBM
            cond_output = self.fit_conditional_sampler(x0, x1, x_t, control_point_times, forward_or_backward, n,
                                                       first_it, index_batch, training_stage=training_stage)

            cond_outputs.append(cond_output)
            if "gamma_xs" in cond_output:
                if not hasattr(self, "prev_gamma_xs"):
                    self.prev_gamma_xs = {}
                self.prev_gamma_xs[forward_or_backward] = cond_output["gamma_xs"].detach().cpu().clone()

        kl_outputs = [out_ for out_ in cond_outputs if "kl_bs" in out_]

        if len(kl_outputs) > 0 and self.accelerator.is_main_process:
            ts_kl = kl_outputs[0]["ts_kl"]

            kl_bs = torch.cat([out_["kl_bs"] for out_ in kl_outputs], dim=0)
            mean_err_bs = torch.cat([out_["mean_err_bs"] for out_ in kl_outputs], dim=0)
            var_err_bs = torch.cat([out_["var_err_bs"] for out_ in kl_outputs], dim=0)

            im_dir = os.path.join(self.plotter.im_dir, f"imf_iter_{n}{forward_or_backward}_cache",)
            os.makedirs(im_dir, exist_ok=True)

            plot_conditional_bridge_kl(ts=ts_kl,kl_bs=kl_bs,mean_err_bs=mean_err_bs,
                                       var_err_bs=var_err_bs,save_dir=im_dir,name="conditional_bridge_forward_kl_all_batches",)

        cache_ds = self.get_conditional_dataset(cond_outputs)
        cache_dl = self.build_dataloader(cache_ds, self.batch_size)

        if self.use_bidir and training_stage == "pretraining":
            self.cache_dl["f"] = cache_dl
            self.cache_dl["b"] = cache_dl
        elif self.use_bidir:
            self.cache_dl[forward_or_backward] = cache_dl
        else:
            self.cache_dl = cache_dl

        self.clear()

        stop = time.time()
        self.accelerator.print(f"Conditional Sampler built from {num_batches} data batches!")
        self.accelerator.print(f"Cache load time: {stop - start: .2f} s")


    def train(self):
        """Global function for IMF training: it alternates between f and b outer steps
        for (self.n_imf-self.checkpoint_it+1) iterations."""
        if self.use_bidir:
            return self.train_bidirectionel()
        for n in range(self.checkpoint_it, self.n_imf + 1):
            other_dir = 'f' if self.checkpoint_pass == 'b' else 'b'
            if n == self.checkpoint_it:
                self.imf_iter(self.checkpoint_pass, n)
                if self.checkpoint_pass == self.starting_direction:
                    self.imf_iter(other_dir, n)
            else:
                self.imf_iter(self.args.fb_sequence[0], n)
                self.imf_iter(self.args.fb_sequence[1], n)

    def train_bidirectionel(self):
        """Bidirectional training: pretraining then finetuning."""
        if self.checkpoint_pass in ["pretraining", self.starting_direction]:
            self.bidirectionel_imf(training_stage="pretraining")
        self.bidirectionel_imf(training_stage="finetuning")

    def bidirectionel_imf(self, training_stage):
        assert training_stage in ["pretraining", "finetuning"]
        self.set_bidir_optimizer_lr(training_stage)

        n = self.checkpoint_it
        step = self.step

        self.accelerator.print(
            f"Bidirectional IMF iteration: {n}/{self.n_imf}, stage: {training_stage}" )

        self.set_seed(
            seed=self.compute_current_step(step - 1, n) * self.accelerator.num_processes + self.accelerator.process_index)

        self.accelerate("f")

        if training_stage == "pretraining":
            num_epochs = self.pretrain_epochs
            cache_refresh_stride = self.pretrain_refresh_every
        else:
            num_epochs = self.finetune_epochs
            cache_refresh_stride = self.finetune_refresh_every

        num_iter = max(1, (self.len_ds * num_epochs) // self.batch_size)
        refresh_every = max(1, (self.len_ds * cache_refresh_stride) // self.batch_size)

        first_cache_build = not getattr(self, "bidir_cache_was_built", False)
        start_fb = self.args.bidir.finetune_start_direction

        bar_iter = tqdm(range(step, num_iter + 1))

        for i in bar_iter:
            refresh_index = (i - 1) // refresh_every

            if training_stage == "finetuning":
                active_fb = start_fb if refresh_index % 2 == 0 else ("b" if start_fb == "f" else "f")
            else:
                active_fb = None

            if i == step or (i - 1) % refresh_every == 0:
                torch.cuda.empty_cache()

                if training_stage == "pretraining":
                    # Refresh the independent/SDE initialization alternately from f and b.
                    cache_fb = "f" if refresh_index % 2 == 0 else "b"
                    self.build_cache_dataloader(cache_fb,n,first_it=first_cache_build,training_stage=training_stage, )
                else:
                    # Valentin-style finetuning: one cache refresh, one active direction.
                    self.build_cache_dataloader( active_fb, n,first_it=False,training_stage=training_stage,)

                self.bidir_cache_was_built = True
                first_cache_build = False

            self.net.train()
            if self.use_control_variate:
                self.cv_net["f"].train()
                self.cv_net["b"].train()

            self.set_seed(
                seed=self.compute_current_step(i, n) * self.accelerator.num_processes + self.accelerator.process_index )

            if training_stage == "pretraining":
                loss, metrics = self.get_balanced_train_loss(training_stage=training_stage,
                    i=i, n=n,first_it=False, )
            else:
                fb = active_fb
                batch = next(self.cache_dl[fb])

                if self.args.cost_name in DISC_STATE_COSTS:
                    t, s, cv_s_times, coeff_cv_s = self.get_train_discrete_times(fb)
                else:
                    t, s = self.get_train_continuous_times(fb)
                    cv_s_times = None
                    coeff_cv_s = None

                sample_direction = "b" if fb == "f" else "f"

                loss, imf_loss_var, target_var = self.get_train_loss(batch, t,fb,sample_direction,
                    first_it=False,s=s,cv_s_times=cv_s_times, coeff_cv_s=coeff_cv_s,ratio_iter=1.0,force_gsbm=False, )

                metrics = {
                    "fb": fb,
                    "imf_loss": loss,
                    "imf_loss_var": imf_loss_var,
                    "target_var": target_var,}

            self.optimizer.zero_grad(set_to_none=True)
            self.accelerator.backward(loss)

            if self.grad_clipping:
                total_norm = self.accelerator.clip_grad_norm_(
                    self.net.parameters(),
                    self.args.grad_clip, )
            else:
                total_norm = 0.0

            if i == 1 or i % self.stride_log == 0 or i == num_iter:
                metrics.update({
                    "training_stage": training_stage,
                    "imf_iter": n,
                    "grad_norm": total_norm,})
                self.logger.log_metrics(metrics, step=self.compute_current_step(i, n))

            bar_iter.set_description(
                f"{training_stage} loss={loss:.2f}"
            )

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            self.i, self.n, self.fb = i, n, training_stage

            if i != num_iter:
                self.save_step(i, n, training_stage, num_iter=num_iter)

        self.save_step(num_iter, n, training_stage, num_iter=num_iter)

        self.step = 1
        self.clear()

    def get_train_continuous_times(self, fb, t_input=None, batch_size=None):
        """ Sampling time method designed for continuous-time state cost functions.
        If s is not None, s.dtype=float.

        Returns sampled times to compute the Markovian projection loss in direction fb:
        - t: (batch_size, 1) : times associated to the velocity field
        - s: (batch_size, num_s_per_t, 1) : times associated to the state cost
            - if fb=='f': t < s < T
            - if fb=='b': 0 < s < t
            - if not self.sample_s: None (DSBM/GSBM case)

        If t_input is not None, t=t_input.
        """
        # 1. sampling t
        if t_input is None:
            batch_size = self.batch_size if batch_size is None else batch_size
            u = torch.rand((1, 1), device=self.device)
            i = torch.arange(batch_size, device=self.device).view(batch_size, 1) / batch_size
            t = torch.remainder(u + i, 1.0)
            t = 2 * self.eps + (self.T - 4 * self.eps) * t
            # uniform sampling on (2*eps,T-2*eps)
            #t = (self.T - 4 * self.eps) * torch.rand((self.batch_size, 1),
                                                     #device=self.device) + 2 * self.eps  # (batch_size, 1)
        else:
            # t times are already provided
            t = t_input
        batch_size = t.shape[0]
        t_ = t.view(batch_size, 1, 1)

        # 2. sampling s|t
        if fb == 'f' and self.sample_s:
            u = torch.rand((1, self.num_s_per_t, 1), device=t.device)
            i = torch.arange(batch_size, device=t.device).view(batch_size, 1, 1) / batch_size
            s_unit = torch.remainder(u + i, 1.0)
            s = t_ + self.eps + (self.T - t_ - 2 * self.eps) * s_unit
            #s = (self.T - t_ - 2 * self.eps) * torch.rand((batch_size, self.num_s_per_t, 1),
                                                          #device=self.device) + self.eps + t_
        elif fb == 'b' and self.sample_s:
            u = torch.rand((1, self.num_s_per_t, 1), device=t.device)
            i = torch.arange(batch_size, device=t.device).view(batch_size, 1, 1) / batch_size
            s_unit = torch.remainder(u + i, 1.0)
            s = self.eps + (t_ - 2 * self.eps) * s_unit
            # uniform sampling on (eps,t-eps)
            #s = (t_ - 2 * self.eps) * torch.rand((batch_size, self.num_s_per_t, 1), device=self.device) + self.eps
        else:
            # DSBM case
            s = None
        return t, s

    def get_train_discrete_times(self, fb, t_input=None, batch_size=None):
        """Sampling time method designed for discrete-time state cost functions.
        If s is not None, s.dtype=long.
        If cv_s_times is not None, cv_s_times.dtype=float.

        Returns sampled times to compute the Markovian projection loss in direction fb:
        - t: (batch_size, 1) : times associated to the velocity field
        - s: (batch_size, num_s_per_t, 1) : indexes associated to the state cost
            -> in 'f' : cost time indexes k such that s_k > t, values in {0, ...K-1, K} (K means no valid cost)
            -> in 'b' : cost time indexes k such that s_k < t, values in {-1, 0, ...K-1} (-1 means no valid cost)
        - cv_s_times: (batch_size, num_s_per_t, 1) : times associated to CV
            -> in 'f' : uniformly sampled between s-1 and s (min clamp = t), or t and T if s=K
            -> in 'b' : uniformly sampled between s and s+1 (max clamp = t), or 0 and t if s=-1
        - coeff_cv_s: (batch_size, num_s_per_t, 1): loss coefficients associated to cv_s_times
            -> valid even when s=-1 or s=K

        If t_input is not None, t=t_input.
        If not self.sample_s, s is None.
        If not self.use_control_variate, cv_s_times and coeff_cv_s are None.
        """
        assert self.disc_cost_times is not None
        # 1. sampling t
        if t_input is None:
            batch_size = self.batch_size if batch_size is None else batch_size
            u = torch.rand((1, 1), device=self.device)
            i = torch.arange(batch_size, device=self.device).view(batch_size, 1) / batch_size
            t = torch.remainder(u + i, 1.0)
            t = 2 * self.eps + (self.T - 4 * self.eps) * t
            # uniform sampling on (2*eps,T-2*eps)
            #t = (self.T - 4 * self.eps) * torch.rand((self.batch_size, 1),
                                                     #device=self.device) + 2 * self.eps  # (batch_size, 1)
        else:
            # t times are already provided
            t = t_input
        batch_size = t.shape[0]
        t_ = t.view(batch_size, 1, 1).expand(-1, self.num_s_per_t, -1)

        # 2. sampling s_k|t :
        # if 'f' : uniformly sample s_k > t excluding time=T (index = K)
        # if 'b' : uniformly sample s_k < t excluding time=0 (index = -1)

        i = torch.arange(batch_size, device=t.device).view(batch_size, 1, 1) / batch_size
        u = torch.rand((1, self.num_s_per_t, 1), device=t.device)
        u = torch.remainder(u + i, 1.0)

        if fb == 'f' and self.sample_s:
            min_indexes = torch.searchsorted(self.disc_cost_times, t + 2 * self.eps, right=True)
            # (B,1), equal to K if boundary
            range_indexes = self.K - min_indexes  # in [0 , ..., K]
            s_indexes = min_indexes[:, None, :] + torch.floor(u * range_indexes[:, None, :]).long()
            # (B,S,1), in [0, 1, ..., K]
            assert s_indexes.shape == (batch_size, self.num_s_per_t, 1)
        elif fb == 'b' and self.sample_s:
            max_indexes = torch.searchsorted(self.disc_cost_times, t - 2 * self.eps, right=False)
            # (B,1), equal to 0 if boundary
            valid = (max_indexes > 0).view(batch_size, 1, 1).expand(-1, self.num_s_per_t, -1)
            s_indexes = torch.full((batch_size, self.num_s_per_t, 1), -1, dtype=torch.long, device=t.device)
            s_indexes[valid] = torch.floor(u * max_indexes[:, None, :]).long()[valid]
            # (B,S,1), in [-1, 0, ..., K-1]
            assert s_indexes.shape == (batch_size, self.num_s_per_t, 1)
        else:
            s_indexes = None

        # 3. sampling s|s_k if using CV :
        # if 'f' : uniform sampling on (s_k-1(t),s_k(t))
        # if 'b' : uniform sampling on (s_k(t),s_k+1(t))
        if self.use_control_variate:
            if fb == 'f':
                # Lower bound
                lower = torch.maximum(self.disc_cost_times[(s_indexes - 1).clamp(min=0)], t_)
                lower[s_indexes == 0] = t_[s_indexes == 0]
                # Upper bound: if s_indexes == K (no associated cost) -> T, else -> cost_times[s_indexes]
                upper = torch.where(s_indexes == self.K,
                                    torch.full_like(s_indexes, self.T, dtype=t.dtype),
                                    self.disc_cost_times[s_indexes.clamp(max=self.K - 1)])
                # works for any t, even t with no associated time cost
            else:
                # Lower bound: if s_indexes == -1 (no associated cost) -> 0, else -> cost_times[s_indexes]
                lower = torch.where(s_indexes == -1,
                                    torch.full_like(s_indexes, 0., dtype=t.dtype),
                                    self.disc_cost_times[s_indexes.clamp(min=0)])

                # Upper bound
                upper = torch.minimum(self.disc_cost_times[(s_indexes + 1).clamp(max=self.K - 1)], t_)
                upper[s_indexes == self.K - 1] = t_[s_indexes == self.K - 1]
                # works for any t, even t with no associated time cost
            assert lower.shape == (batch_size, self.num_s_per_t, 1)
            assert upper.shape == (batch_size, self.num_s_per_t, 1)
            #r_s = torch.rand((batch_size, self.num_s_per_t, 1), device=t.device, dtype=t.dtype)
            r_s = torch.rand((1, self.num_s_per_t, 1), device=t.device)
            r_s = torch.remainder(r_s + i, 1.0)
            cv_s_times = lower + self.eps + (upper - lower - 2 * self.eps) * r_s
            # coeff for loss : valid for t with no associated cost
            coeff_cv_s = self.get_num_cost_times_per_t(t[:, None, :], fb).clamp(min=1) * (upper - lower)
        else:
            cv_s_times = None
            coeff_cv_s = None

        return t, s_indexes, cv_s_times, coeff_cv_s

    def imf_iter(self, forward_or_backward, n):
        """Performs the Markovian projection in direction forward_or_backward at iteration n."""
        self.accelerator.print('IMF iteration: ' + str(n) + '/' + str(self.n_imf) + ', dir:' + forward_or_backward)

        step = self.step

        self.set_seed(seed=self.compute_current_step(step - 1,
                                                     n) * self.accelerator.num_processes + self.accelerator.process_index)
        self.i, self.n, self.fb = step - 1, n, forward_or_backward

        self.accelerate(forward_or_backward)

        first_it = (n == 1) and (forward_or_backward == self.starting_direction)
        sample_direction, _ = self.compute_prev_it(forward_or_backward, n)
        bar_iter = tqdm(range(step, self.num_iter + 1))

        for i in bar_iter:

            if (i == step) or (i - 1) % (
                    (self.len_ds * int(self.args.cache_refresh_stride)) // self.batch_size) == 0:
                # Perform Reciprocal projection at the beginning of the iterations or at a certain refresh stride
                torch.cuda.empty_cache()
                self.build_cache_dataloader(forward_or_backward, n, first_it)

            self.net[forward_or_backward].train()
            if self.use_control_variate:
                self.cv_net[forward_or_backward].train()

            self.set_seed(
                seed=self.compute_current_step(i, n) * self.accelerator.num_processes + self.accelerator.process_index)

            # get train data with conditional sampler
            assert self.cache_dl is not None, 'The cache dataloader is not built.'
            batch = next(self.cache_dl)

            # get train times
            if self.args.cost_name in DISC_STATE_COSTS:
                t, s, cv_s_times, coeff_cv_s = self.get_train_discrete_times(forward_or_backward)
                # t: (batch_size, 1) : times
                # s: (batch_size, num_s_per_t, 1): indexes or None (GSBM) : may contain out-of-scope values (-1 or K)
                # cv_s_times: (batch_size, num_s_per_t, 1) : times or None (when not using CV)
                # coeff_cv_s: (batch_size, num_s_per_t, 1) : None (when not using CV)
            else:
                # this includes zero state cost (DSBM)
                t, s = self.get_train_continuous_times(forward_or_backward)
                cv_s_times = None
                coeff_cv_s = None
                # t: (batch_size, 1) : times
                # s: (batch_size, num_s_per_t, 1) : times or None (DSBM/GSBM)
                # cv_s_times: None
                # coeff_cv_s: None

            # linear target annealing on the first outer iteration
            # TODO : maybe set max_ratio_annealing outside of annealing, can be always used
            ratio_iter = min(i / self.max_iter_annealing,
                             self.max_ratio_annealing) if self.use_target_annealing and n == 1 else 1.0

            # compute GSBM loss at the very first outer iteration if needed
            force_gsbm = (n == 1) and (i < self.num_iter_gsbm_pretraining)
            imf_loss, imf_loss_var, target_var = self.get_train_loss(batch, t, forward_or_backward, sample_direction,
                                                                     first_it,
                                                                     s=s,
                                                                     cv_s_times=cv_s_times,
                                                                     coeff_cv_s=coeff_cv_s,
                                                                     ratio_iter=ratio_iter,
                                                                     force_gsbm=force_gsbm)

            self.accelerator.backward(imf_loss)

            # clip only the velocity field if needed
            if self.grad_clipping:
                clipping_param = self.args.grad_clip
                total_norm = self.accelerator.clip_grad_norm_(self.net[forward_or_backward].parameters(),
                                                              clipping_param)
            else:
                total_norm = 0.

            if i == 1 or i % self.stride_log == 0 or i == self.num_iter:
                metrics = {'fb': forward_or_backward,
                           'imf_iter': n,
                           'imf_loss': imf_loss,
                           'imf_loss_var': imf_loss_var,
                           'target_var': target_var,
                           'grad_norm': total_norm}
                self.logger.log_metrics(metrics, step=self.compute_current_step(i, n))

            bar_iter.set_description(
                f"IMF loss={imf_loss:.2f}, IMF loss var={imf_loss_var:.2f}, Target var={target_var:.2f}")

            self.optimizer[forward_or_backward].step()
            self.optimizer[forward_or_backward].zero_grad(set_to_none=True)

            self.i, self.n, self.fb = i, n, forward_or_backward

            if i != self.num_iter:
                self.save_step(i, n, forward_or_backward)

        self.save_step(self.num_iter, n, forward_or_backward)

        if self.shared_fb_embedding:
            self.net_shared = self.accelerator.unwrap_model(self.net[forward_or_backward])
            self.net = {'f': self.net_shared, 'b': self.net_shared}
        else:
            self.net[forward_or_backward] = self.accelerator.unwrap_model(self.net[forward_or_backward])
        if self.use_control_variate:
            self.cv_net[forward_or_backward] = self.accelerator.unwrap_model(self.cv_net[forward_or_backward])
        self.clear()

        self.step = 1  # to start again a novel IMF step

    def save_current_ckpt(self):
        self.save_ckpt(self.i, self.n, self.fb)

    def save_step(self, i, n, fb, num_iter=None):
        end_iter = self.num_iter if num_iter is None else num_iter

        if self.use_bidir and fb in ["pretraining", "finetuning"]:
            if i == end_iter or i % self.stride_ckpt == 0:
                self.save_ckpt(i, n, fb)
            if i == end_iter or i % self.stride == 0:
                self.plot_and_test_bidir_step(i, n, fb)
            return

        if i == end_iter:
            self.save_ckpt(i, n, fb)
            self.plot_and_test_step(i, n, fb)
        elif i % self.stride == 0:
            self.plot_and_test_step(i, n, fb)
        elif i % self.stride_ckpt == 0:
            self.save_ckpt(i, n, fb)

    def save_ckpt(self, i, n, fb):
        if not self.accelerator.is_main_process:
            return

        if self.use_bidir and fb in ["pretraining", "finetuning"]:
            name_net = f'net_{fb}.ckpt'
            torch.save(
                self.accelerator.unwrap_model(self.net).state_dict(),
                os.path.join(self.ckpt_dir, name_net),
            )

            if self.use_control_variate:
                name_cv = f'cv_net_{fb}.ckpt'
                torch.save(
                    self.accelerator.unwrap_model(self.cv_net).state_dict(),
                    os.path.join(self.ckpt_dir, name_cv),
                )

            name_opt = f'optimizer_{fb}.ckpt'
            opt = self.optimizer.optimizer if hasattr(self.optimizer, "optimizer") else self.optimizer
            torch.save(opt.state_dict(), os.path.join(self.ckpt_dir, name_opt))
            return

        name_net = f'net_{fb}_{n:03}_{i:07}.ckpt'
        name_net_ckpt = os.path.join(self.ckpt_dir, name_net)
        torch.save(self.accelerator.unwrap_model(self.net[fb]).state_dict(), name_net_ckpt)
        if self.cv_net[fb] is not None:
            name_cv_net = f'cv_net_{fb}_{n:03}_{i:07}.ckpt'
            name_cv_net_ckpt = os.path.join(self.ckpt_dir, name_cv_net)
            torch.save(self.accelerator.unwrap_model(self.cv_net[fb]).state_dict(), name_cv_net_ckpt)
        name_opt = f'optimizer_{fb}_{n:03}_{i:07}.ckpt'
        name_opt_ckpt = os.path.join(self.ckpt_dir, name_opt)
        opt = self.optimizer[fb].optimizer if hasattr(self.optimizer[fb], "optimizer") else self.optimizer[fb]
        torch.save(opt.state_dict(), name_opt_ckpt)

    def plot_and_test_step(self, i, n, fb):
        self.set_seed(seed=0 + self.accelerator.process_index)
        print('Saving and plotting...')
        test_metrics = self.plotter(i, n, fb)
        if isinstance(self, TSBM_Spline) and fb in ["f", "b"]:
            markovian_metrics = self.estimate_tsbm_markovian_loss_no_cv(fb=fb,num_batches=200,num_s_per_t=64,)
            test_metrics.update(markovian_metrics)


        print('Saving and plotting: DONE !')
        if self.accelerator.is_main_process:
            self.save_logger.log_metrics(test_metrics, step=self.compute_current_step(i, n))
        return test_metrics

    def plot_and_test_bidir_step(self, i, n, training_stage):
        self.set_seed(seed=0 + self.accelerator.process_index)
        print(f'Saving and plotting bidirectional {training_stage}...')

        stage_tag = "pr" if training_stage == "pretraining" else "ft"

        all_metrics = {}
        for fb in ["f", "b"]:
            test_metrics = self.plotter(i, n, fb, name_i=f"{stage_tag}_{i}")
            test_metrics["training_stage"] = training_stage
            all_metrics[fb] = test_metrics

            if self.accelerator.is_main_process:
                self.save_logger.log_metrics(test_metrics, step=self.compute_current_step(i, n))

        print(f'Saving and plotting bidirectional {training_stage}: DONE !')
        return all_metrics

    def get_train_loss(self, batch, t, forward_or_backward, sample_direction, first_it,
                       s=None,
                       cv_s_times=None,
                       coeff_cv_s=None,
                       ratio_iter=1.0,
                       return_sq_errors=False,
                       force_gsbm=False):
        raise NotImplementedError

    def get_balanced_train_loss(self, training_stage, i, n, first_it):
        assert training_stage in ["pretraining", "finetuning"]

        if training_stage == "pretraining":
            batch = next(self.cache_dl["f"])
            B = batch["x0"].shape[0]
            assert B % 2 == 0
            b = B // 2

            batch_f = {k: v[:b] for k, v in batch.items()}
            batch_b = {k: v[b:] for k, v in batch.items()}
        else:
            batch_f = next(self.cache_dl["f"])
            batch_b = next(self.cache_dl["b"])
            b = batch_f["x0"].shape[0]

        if self.args.cost_name in DISC_STATE_COSTS:
            t_f, s_f, cv_s_times_f, coeff_cv_s_f = self.get_train_discrete_times("f", batch_size=batch_f["x0"].shape[0])
            t_b, s_b, cv_s_times_b, coeff_cv_s_b = self.get_train_discrete_times("b", batch_size=batch_b["x0"].shape[0])
        else:
            t_f, s_f = self.get_train_continuous_times("f", batch_size=batch_f["x0"].shape[0])
            t_b, s_b = self.get_train_continuous_times("b", batch_size=batch_b["x0"].shape[0])
            cv_s_times_f = cv_s_times_b = None
            coeff_cv_s_f = coeff_cv_s_b = None

        ratio_iter = (
            min(i / self.max_iter_annealing, self.max_ratio_annealing)
            if self.use_target_annealing and training_stage == "pretraining"
            else 1.0)

        force_gsbm = False

        loss_f, var_f, target_var_f = self.get_train_loss(batch_f, t_f,"f","b",first_it,s=s_f,cv_s_times=cv_s_times_f,coeff_cv_s=coeff_cv_s_f, ratio_iter=ratio_iter, force_gsbm=force_gsbm, )

        loss_b, var_b, target_var_b = self.get_train_loss(batch_b,t_b, "b", "f",first_it, s=s_b,cv_s_times=cv_s_times_b,coeff_cv_s=coeff_cv_s_b, ratio_iter=ratio_iter, force_gsbm=force_gsbm,)

        loss = 0.5 * (loss_f + loss_b)

        metrics = {
            "imf_loss": loss,
            "imf_loss_f": loss_f.detach(),
            "imf_loss_b": loss_b.detach(),
            "imf_loss_var_f": var_f,
            "imf_loss_var_b": var_b,
            "target_var_f": target_var_f,
            "target_var_b": target_var_b,
        }

        return loss, metrics


    def fit_conditional_sampler(self, x0, x1, x_t, control_point_times, forward_or_backward, n, first_it, index_batch, training_stage="finetuning"):
        raise NotImplementedError

    def get_conditional_dataset(self, cond_outputs):
        raise NotImplementedError


class DSBM(TSBM):
    def __init__(self, init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=None):
        super().__init__(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator)

        # Sampling of s times if using control variate
        if self.use_control_variate:
            assert self.num_s_per_t > 0
        else:
            self.sample_s = False

        # 2 control points: t=0 and t=T
        self.N_mean = 2

        # Build control times
        self.build_control_times()

        # Build Langevin sampler
        self.langevin = Twisted_BM_ZeroCost(self.T, self.sigma, self.shape_x, self.loss_param, self.device)

    def fit_conditional_sampler(self, x0, x1, x_t, control_point_times, fb, n, first_it, index_batch, training_stage="finetuning"):
        """
        Performs the training of the Reciprocal projection (nothing here).

        - x0: (B, dim)
        - x1: (B, dim)
        - x_t: (B, N_mean, dim)
        - control_point_times: (N_mean, )
        - fb: 'f' or 'b'
        - n: int
        - first_it: True or False
        - index_batch: int

        Returns:
        - output:
            - x0: (B, dim)
            - x1: (B, dim)
         """

        output = {'x0': x0.detach().cpu().clone(), 'x1': x1.detach().cpu().clone()}

        return output

    def get_conditional_dataset(self, cond_outputs):
        x0 = gather(cond_outputs, 'x0')
        x1 = gather(cond_outputs, 'x1')
        return ZeroCostDataset(x0=x0, x1=x1)

    def get_train_samples_from_bridge(self, x0, x1, fb, t, s=None):
        """
        Computes particle samples to be used in the Markovian projection loss.

        - x0: (B, dim)
        - x1: (B, dim)
        - fb : 'f' or 'b'
        - t: (B, 1)
        - s: (B,S,1) or None (if not using CV)

        --> z_t: (B,dim) -> computed as z_t|x_0,x_1 (tractable)
        --> z_noise_t: (B,dim) -> standard Gaussian noise
        --> z_s: (B,S, dim) or None (if not using CV))
            - if fb=='f' : computed as z_s|z_t,x_1 (tractable)
            - if fb=='b' : computed as z_s|x_0,z_t (tractable)
         """
        # computing z_t and z_noise_t
        z_t = (t / self.T) * x1 + (1. - t / self.T) * x0
        z_noise_t = torch.randn_like(z_t)
        z_t += self.sigma * torch.sqrt(t * (1. - t / self.T)) * z_noise_t
        if s is None:
            z_s = None
        else:
            # computing z_s
            size_no_expand = (-1,) * len(self.shape_x)
            t_ = t.unsqueeze(1).expand(-1, s.shape[1], 1)
            z_t_ = z_t.unsqueeze(1).expand(-1, s.shape[1], *size_no_expand)
            x0_ = x0.unsqueeze(1).expand(-1, s.shape[1], *size_no_expand)
            x1_ = x1.unsqueeze(1).expand(-1, s.shape[1], *size_no_expand)
            z_noise_s = torch.randn_like(z_t_)
            if fb == 'f':
                # s > t : s | t, T
                delta_ = (s - t_) / (self.T - t_)
                z_s = (1. - delta_) * z_t_ + delta_ * x1_
                z_s += self.sigma * torch.sqrt(delta_ * (self.T - s)) * z_noise_s
            else:
                # s < t : s | 0, t
                delta_ = s / t_
                z_s = (1. - delta_) * x0_ + delta_ * z_t_
                z_s += self.sigma * torch.sqrt(delta_ * (t_ - s)) * z_noise_s
        return z_t, z_noise_t, z_s

    def get_train_loss(self, batch, t, fb, sample_direction,
                       first_it,
                       s=None,
                       cv_s_times=None,
                       coeff_cv_s=None,
                       ratio_iter=1.0,
                       return_sq_errors=False,
                       force_gsbm=False):
        """
        Computes an empirical estimator of the Markovian projection loss.

        - batch: dict -> 'x0', 'x1'
        - t: (B, 1)
        - fb: 'f' or 'b'
        - sample_direction: if fb=='f' -> 'b', if fb=='b' -> 'f'
        - first_it: True or False
        - s: (B,S,1) or None (if not using CV)
        - cv_s_times: None (not used in this function)
        - coeff_cv_s: None (not used in this function)
        - ratio_iter: 1.0 (not used in this function)
        - return_sq_errors: True or False
        - force_gsbm: False (not used in this function)

        Returns:
            if return_sq_errors:
                - sq_errors : (B,) or (B*S,) if s is not None
            else:
                - imf_loss: scalar
                - imf_loss_var : scalar
                - target_var : scalar
         """

        x0, x1 = batch['x0'], batch['x1']
        B = x0.shape[0]

        z_t, z_noise_t, z_s = self.get_train_samples_from_bridge(x0, x1, fb, t, s)

        target = self.langevin.get_train_target_from_bridge(
            x0, x1, z_t, z_noise_t, t, fb, z_s, s, self.cv_net[fb]
        )
        pred = self.score_forward(fb, z_t, t)

        S = s.shape[1] if s is not None else 1

        if self.use_control_variate:
            # expand pred to B*S
            minus_ones = (-1,) * len(self.shape_x)
            pred = pred.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.shape_x)
        assert target.shape == pred.shape

        # Define loss rescaling as in the original DSBM paper
        t_ = t.unsqueeze(1).expand(-1, S, -1).reshape(B * S, 1)
        if self.loss_param == 'velocity' and self.loss_scale and fb == 'f':
            loss_scale = torch.sqrt(1. + self.sigma ** 2 * (t_ / self.T) / (self.T - t_))
        elif self.loss_param == 'velocity' and self.loss_scale and fb == 'b':
            loss_scale = torch.sqrt(1. + self.sigma ** 2 * (1. - t_ / self.T) / t_)
        else:
            loss_scale = 1.

        # Compute IMF loss
        sq_errors = ((pred - target) / loss_scale) ** 2

        # Compute the target variance term along s: 0 if not using control variate
        target = target.reshape(B, S, *self.shape_x)
        target_var = target ** 2 - (target.mean(dim=1, keepdim=True)) ** 2

        if return_sq_errors:
            # to be used for testing
            return sq_errors
        else:
            # to be used for training
            imf_loss = sq_errors.mean()
            # we also compute the variance per batch
            imf_loss_var = sq_errors.mean(dim=tuple(range(-len(self.shape_x), 0))).var(unbiased=False).detach()
            return imf_loss, imf_loss_var, target_var.mean().detach()


class TSBM_Spline(TSBM):
    def __init__(self, init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=None):
        super().__init__(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator)

        # Control points for Gaussian VI approximation
        self.N_mean = self.args.spline.N_mean
        assert self.N_mean > 2
        self.N_std = self.args.spline.N_std
        assert self.N_std > 2

        # Type of VI loss
        self.vi_loss = self.args.spline.vi_loss
        assert self.vi_loss in ['ours', 'gsbm']
        if self.vi_loss == 'gsbm':
            self.sample_s = False
            self.use_control_variate = False
            self.grid_ys = None
        else:
            self.num_iter_gsbm_pretraining = self.len_ds * int(self.args.num_epochs_gsbm_pretraining) // self.batch_size
            assert self.num_s_per_t > 0
            self.grid_ys = torch.linspace(0.0, self.T, self.args.spline.n_grid, device=self.device)

        # Build control times
        self.build_spline_control_times()

        # Build Langevin sampler
        self.langevin = Twisted_BM_GeneralCost(self.V, self.vi_loss, self.T, self.sigma, self.shape_x, self.loss_param,
                                               self.device)

    def build_spline_control_times(self):
        """Builds mean and std control times."""
        # Build control times for spline means
        self.build_control_times()
        # Build control times for spline stds
        self.control_std_times = torch.linspace(0, self.T, self.N_std, device=self.device)

    @torch.no_grad()
    def get_train_samples_from_spline(self, t, fb, gpath, s_times=None, mask_s=None, cv_s_times=None):
        """
        Computes particle samples from the learned spline to be used in the Markovian projection loss.

        - t: (B,)
        - fb: 'f' or 'b'
        - gpath: Gaussian VI module associated to the current batch
        - s_times: (B,S) : cost times associated to t or None (GSBM)
        - mask_s: (B,S) : whether s_times is valid (useful for discrete-time TSBM) or None (GSBM)
        - cv_s_times: (B,S) or None (continuous-time TSBM & GSBM)

        --> z_t: (B, dim) -> computed as z_t|x_0,x_1
        --> z_s: (B, S, dim) : None if s_times is None
            - if fb=='f' and cv_s_times is None : computed as z_s|z_t,x_1
            - if fb=='b' and cv_s_times is None : computed as z_s|x_0,z_t
            - if fb=='f' and cv_s_times is not None : computed as z_s|z_cv_s,x_1 (by construction, cv_s_times<s_times)
            - if fb=='b' and cv_s_times is not None : computed as z_s|x_0,z_cv_s (by construction, cv_s_times>s_times)
            -> on ~mask_s : z_s=z_t
        --> z_cv_s: (B, S, dim) : None if cv_s_times is None
            - if fb=='f' and cv_s_times is None : computed as z_cv_s|z_t,x_1
            - if fb=='b' and cv_s_times is None : computed as z_cv_s|x_0,z_t
        """
        B = t.shape[0]

        # 1. Sampling z_t : common to all methods
        z_t = gpath.sample_xt(t, 1).detach()[torch.arange(B), 0, torch.arange(B)]  # (B,dim)
        assert z_t.shape == (B, *self.shape_x)

        z_s = None
        z_cv_s = None

        # 2. Sampling z_s|z_t : only used in TSBM
        if s_times is not None:
            assert s_times.shape[0] == B
            S = s_times.shape[1]

            t_ = t.unsqueeze(-1).expand(-1, S)
            z_t_ = z_t.unsqueeze(1).expand(-1, S, -1)

            if cv_s_times is not None:
                # 2.a sampling z_cv_s| z_t
                assert cv_s_times.shape == (B, S)
                z_cv_s = gpath.sample_s_given_t(t.unsqueeze(1),
                                                z_t.unsqueeze(1),
                                                cv_s_times.unsqueeze(1),
                                                fb).detach().squeeze(1)  # (B,S,dim)
            else:
                # z_cv_s=z_t (continuous case & no-CV discrete case)
                z_cv_s = z_t_  # (B,S,dim)
                cv_s_times = t_.clone()  # (B,S)

            assert z_cv_s.shape == (B, S, *self.shape_x)

            # 2.b sampling z_s| z_cv_s
            z_s = gpath.sample_s_given_t(cv_s_times,
                                         z_cv_s,
                                         s_times.unsqueeze(-1),
                                         fb).detach().squeeze(2)  # (B,S,dim)

            z_s[~mask_s] = z_t_[~mask_s]  # z_s=z_t out of the mask
            assert z_s.shape == (B, S, *self.shape_x)

            if cv_s_times is None:
                z_cv_s = None

        return z_t, z_s, z_cv_s

    def fit_conditional_sampler(self, x0, x1, x_t, control_point_times, fb, n, first_it, index_batch, training_stage="finetuning"):
        """
        Computes an empirical estimator of the Markovian projection loss.

        - x0: (B, dim)
        - x1: (B, dim)
        - x_t: (B, N_mean, dim)
        - control_point_times: (N_mean, )
        - fb: 'f' or 'b'
        - n: int
        - first_it: True or False
        - index_batch: int

        Returns:
        - output:
            - mean_xt: (B, N_mean, dim) -> means of control points
            - gamma_xs: (B, N_std, 1) -> stds of control points

         """
        # TODO -> Improvement : transmit the stds from the previously learned gpath module instead of setting them to 0
        # TODO -> Requirement : use control_std_indexes instead of control_std_times
        B = x_t.shape[0]
        prev_gamma_xs = getattr(self, "prev_gamma_xs", {}).get(fb)
        if prev_gamma_xs is None:
            std_s = torch.zeros(B, self.N_std, 1, device=self.device)
        else:
            prev_gamma_xs = prev_gamma_xs.to(self.device)
            if prev_gamma_xs.shape[0] >= B:
                std_s = prev_gamma_xs[:B].clone()
            else:
                repeats = math.ceil(B / prev_gamma_xs.shape[0])
                std_s = prev_gamma_xs.repeat(repeats, 1, 1)[:B].clone()

        basedrift = BrownianBridgeDrift() if self.vi_loss == 'ours' else ZeroBaseDrift()
        # Create the variational approximation path
        gpath = gpath_lib.EndPointGaussianPath(t=control_point_times, xt=x_t, s=self.control_std_times, ys=std_s,
                                               sigma=self.sigma, t_final=self.T, basedrift=basedrift,
                                               device=self.device, grid_ys=self.grid_ys)
        gpath.train()

        # Optimize the spline
        loss_fn = gpath_lib.build_loss_fn(gpath=gpath, V=self.V, discrete_setting=self.discrete_cfg)

        with torch.enable_grad():
            vi_fb = "both" if training_stage == "pretraining" and self.use_bidir else fb

            vi_results = gpath_lib.fit(ccfg=self.args.spline,gpath=gpath,fb=vi_fb,
                loss_fn=loss_fn,cost_name=self.args.cost_name,discrete_cfg=self.discrete_cfg,
                first_it=first_it,eps=self.eps, verbose=True,)
  
        # Save the plots in 2D
        self.plotter.plot_gpath_2d(vi_results, n, fb, index_batch)

        # Build output
        xt = gpath.mean.xt.detach().cpu().clone()
        ys = gpath.gamma.xt.detach().cpu().clone()
        output = {'mean_xt': xt, 'gamma_xs': ys}

        is_zero_potential = self.args.cost_name == "zero"
        if self.args.cost_name == "quadratic":
            qc = self.args.quad_cost
            is_zero_potential = is_zero_potential or ( float(qc.attr) == 0.0 and float(qc.ent) == 0.0 and float(qc.cgst) == 0.0 )

        if is_zero_potential:
            eps_kl = 1e-3 * gpath.t_final
            ts_kl = torch.linspace(eps_kl, gpath.t_final - eps_kl, 200, device=x0.device)

            kl_t, kl_bs, mean_err_bs, var_err_bs = compute_conditional_bridge_kl(x0=x0,x1=x1, gpath=gpath,ts=ts_kl,)

            output["ts_kl"] = ts_kl.detach().cpu()
            output["kl_bs"] = kl_bs.detach().cpu()
            output["mean_err_bs"] = mean_err_bs.detach().cpu()
            output["var_err_bs"] = var_err_bs.detach().cpu()


        if self.vi_loss == 'ours':
            # save the 1D grid of 1/gamma^2 for the batch
            gpath.gamma.build_grid()
            F_grid = gpath.gamma.F_grid.detach().cpu().clone()
            output['F_grid_xs'] = F_grid

        return output

    def get_conditional_dataset(self, cond_outputs):
        """Builds the dataset from the mean and std control points."""
        mean_xt = gather(cond_outputs, 'mean_xt')
        gamma_xs = gather(cond_outputs, 'gamma_xs')
        if self.vi_loss == 'ours':
            F_grid_xs = gather(cond_outputs, 'F_grid_xs')
        else:
            F_grid_xs = None

        return SplineDataset(mean_xt=mean_xt, gamma_xs=gamma_xs, F_grid_xs=F_grid_xs)

    def get_train_loss(self, batch, t, fb, sample_direction, first_it,
                       s=None,
                       cv_s_times=None,
                       coeff_cv_s=None,
                       ratio_iter=1.0,
                       return_sq_errors=False,
                       force_gsbm=False):
        """
        Computes an empirical estimator of the Markovian projection loss.

        - batch: dict -> 'x0', 'x1', 'mean_xt', 'gamma_xs'
        - t: (B, 1)
        - fb: 'f' or 'b'
        - sample_direction: if fb=='f' -> 'b', if fb=='b' -> 'f'
        - first_it: True or False
        - s: (B, S, 1) -> times if continuous-time cost, indexes if discrete-time cost
        - cv_s_times: (B, S, 1) if discrete-time cost V & CV, None else
        - coeff_cv_s: (B, S, 1) if discrete-time cost V & CV, None else
        - ratio_iter: float
        - return_sq_errors: True or False
        - force_gsbm: True or False

        Returns:
            if return_sq_errors:
                - sq_errors : (B,) or (B*S,) if s is not None
            else:
                - imf_loss: scalar : mean of IMF loss
                - imf_loss_var : scalar : variance (per batch) of IMF loss
                - target_var : scalar : mean of IMF loss target variance
         """
        vi_loss = 'gsbm' if force_gsbm and self.vi_loss == 'ours' else self.vi_loss

        x0, x1 = batch['x0'], batch['x1']
        F_grid_ys = batch.get('F_grid_xs')

        B = x0.shape[0]

        # Create the variational approximation path on the batch
        control_point_times = self.get_control_point_times(sample_direction)
        basedrift = BrownianBridgeDrift() if vi_loss == 'ours' else ZeroBaseDrift()
        gpath = gpath_lib.EndPointGaussianPath(t=control_point_times, xt=batch['mean_xt'], s=self.control_std_times,
                                               ys=batch['gamma_xs'], sigma=self.sigma, t_final=self.T,
                                               basedrift=basedrift, device=self.device,
                                               grid_ys=self.grid_ys, F_grid_ys=F_grid_ys)

        gpath.eval()

        assert t.shape == (B, 1)
        if s is not None:
            assert s.shape[0] == B
            S = s.shape[1]
        else:
            S = 1

        if s is not None and self.args.cost_name in DISC_STATE_COSTS:
            # discrete time cost function : s are indexes that may contain -1 ('b') or K ('f')
            mask_s = (s >= 0) & (s < self.K)  # valid cost times to evaluate
            s = s.clamp(min=0, max=self.K - 1).long()
            s_times = self.disc_cost_times[s]  # we evaluate the cost on the first or last cost in boundary cases
        elif s is not None:
            # continuous time cost function
            s_times = s.clone()
            mask_s = torch.full_like(s, True, dtype=torch.bool)
        else:
            # GSBM
            s_times = None
            mask_s = None

        # Sample from gpath : zt|x0,x1 & zs|zt,x1 if 'f' or zs|x0,zt if 'b' & z_cv_s if needed
        z_t, z_s, z_cv_s = self.get_train_samples_from_spline(t.squeeze(-1), fb, gpath,
                                                              s_times.squeeze(-1) if s_times is not None else None,
                                                              mask_s.squeeze(-1) if mask_s is not None else None,
                                                              cv_s_times.squeeze(
                                                                  -1) if cv_s_times is not None else None)
        # z_t: (B,dim)
        # z_s: (B,S,dim) if not None
        # z_cv_s: (B,S,dim) if not None

        # Compute the target and the prediction
        target = self.langevin.get_train_target_from_cond_sampler(x0, x1, z_t, t, fb, gpath, z_s, s, s_times,
                                                                  mask_s, z_cv_s, cv_s_times, coeff_cv_s,
                                                                  self.cv_net[fb], ratio_iter,
                                                                  force_gsbm)

        if self.args.cost_name in DISC_STATE_COSTS and self.use_control_variate and vi_loss == 'ours':
            # discrete time + CV : corrective term due to the mismatch between cost times and boundary times 0/T
            target_boundary = self.compute_corrective_cv_term(x0, x1, t, z_s, s_times, mask_s, gpath, fb)
        else:
            target_boundary = torch.zeros_like(target)
        target += target_boundary

        pred = self.score_forward(fb, z_t, t)

        # During GSBM warmstart of TSBM, force_gsbm=True makes the target
        # GSBM-shaped: (B, *shape_x), not (B*S, *shape_x). In that phase we should
        # also keep the prediction GSBM-shaped and compute zero target variance.
        if vi_loss == 'ours' and not force_gsbm:
            minus_ones = (-1,) * len(self.shape_x)
            pred = pred.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.shape_x)
            effective_S = S
        else:
            effective_S = 1

        assert target.shape == pred.shape

        # Compute IMF loss
        sq_errors = (pred - target) ** 2

        # Outside [min_t_cost, max_t_cost], use the GSBM Markovian target:
        if self.vi_loss == 'ours' and not force_gsbm:
            target_gsbm = self.langevin.get_train_target_from_cond_sampler(x0, x1, z_t, t, fb, gpath, z_s=None, s=None, s_times=None, mask_s=None, z_cv_s=None, cv_s_times=None, coeff_cv_s=None, cv_net=None, ratio_iter=ratio_iter, force_gsbm=True, )

            pred_gsbm = self.score_forward(fb, z_t, t)
            sq_errors_gsbm = (pred_gsbm - target_gsbm) ** 2

            minus_ones = (-1,) * len(self.shape_x)
            sq_errors_gsbm = sq_errors_gsbm.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.shape_x)
            target_gsbm = target_gsbm.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.shape_x)

            mask_tsbm = ((t / self.T) >= self.V.min_t_cost) & ((t / self.T) <= self.V.max_t_cost)
            mask_tsbm = mask_tsbm.to(sq_errors.dtype)
            mask_tsbm = mask_tsbm.unsqueeze(1).expand(-1, S, -1).reshape(B * S, 1)

            sq_errors = mask_tsbm * sq_errors + (1. - mask_tsbm) * sq_errors_gsbm
            target = mask_tsbm * target + (1. - mask_tsbm) * target_gsbm

        # Compute the target variance term along s: 0 in the case of GSBM/warmstart
        target = target.reshape(B, effective_S, *self.shape_x)
        target_var = target ** 2 - (target.mean(dim=1, keepdim=True)) ** 2

        if return_sq_errors:
            # to be used for testing
            return sq_errors
        else:
            # to be used for training
            imf_loss = sq_errors.mean()
            # we also compute the variance per batch
            imf_loss_var = sq_errors.mean(dim=tuple(range(-len(self.shape_x), 0))).var(unbiased=False).detach()
            return imf_loss, imf_loss_var, target_var.mean().detach()


    def sample_eval_markovian_times(self, batch_size, fb, num_s_per_t, t_input=None, u_s_input=None):
        """
        Evaluation sampler for the raw TSBM Markovian objective

        for a continuous V :
            f: t ~ Unif(0,T), s|t ~ Unif(t,T)
            b: t ~ Unif(0,T), s|t ~ Unif(0,t)

        in the case V discrete :
            f: t ~ Unif(0,T), k uniformly among cost times y_times[k] > t / same logic as in other functions
            b: t ~ Unif(0,T), k uniformly among cost times y_times[k] < t
        """
        tiny = torch.finfo(torch.float32).eps

        if t_input is None:
            t = self.T * torch.rand((batch_size, 1), device=self.device).clamp(tiny, 1.0 - tiny)
        else:
            t = t_input.to(self.device)
            assert t.shape == (batch_size, 1)

        if u_s_input is None:
            u = torch.rand((batch_size, num_s_per_t, 1), device=self.device).clamp(tiny, 1.0 - tiny)
        else:
            u = u_s_input.to(self.device)
            assert u.shape == (batch_size, num_s_per_t, 1)

        if self.args.cost_name not in DISC_STATE_COSTS:
            t_ = t.view(batch_size, 1, 1)
            if fb == "f":
                s = t_ + (self.T - t_) * u
            elif fb == "b":
                s = t_ * u
            return t, s

        if fb == "f":
            min_idx = torch.searchsorted(self.disc_cost_times, t, right=True)
            n_valid = self.K - min_idx

            s = torch.full( (batch_size, num_s_per_t, 1), self.K, dtype=torch.long, device=self.device, )

            valid = n_valid.view(batch_size, 1, 1) > 0
            sampled = min_idx[:, None, :] + torch.floor(u * n_valid[:, None, :].clamp(min=1)).long()
            s[valid.expand_as(s)] = sampled[valid.expand_as(sampled)]

        elif fb == "b":
            n_valid = torch.searchsorted(self.disc_cost_times, t, right=False)

            s = torch.full( (batch_size, num_s_per_t, 1), -1, dtype=torch.long, device=self.device, )

            valid = n_valid.view(batch_size, 1, 1) > 0
            sampled = torch.floor(u * n_valid[:, None, :].clamp(min=1)).long()
            s[valid.expand_as(s)] = sampled[valid.expand_as(sampled)]

        return t, s

    def estimate_tsbm_markovian_loss_no_cv(self, fb, num_batches=200, num_s_per_t=64, reference_cache_dl=None, eval_seed=0):
        """
        TSBM Markovian projection loss evaluated at the learned v^theta

        It always evaluates the same raw TSBM objective:
            no CV target terms, force_gsbm=False, self.langevin.method='ours'

        Return
            tsbm_markovian_loss_raw_{fb} estimates the paper-scale objective
            tsbm_markovian_better_loss_{fb} substracts the empirical variance over repeated s samples
        """
        assert fb in ["f", "b"]

        old_rng_state = torch.random.get_rng_state()
        old_cuda_rng_state = None
        if torch.cuda.is_available():
            old_cuda_rng_state = torch.cuda.get_rng_state_all()

        self.set_seed(eval_seed)

        net = self.net if self.use_bidir else self.net[fb]
        was_training = net.training
        net.eval()

        if reference_cache_dl is None:
            cache_dl = self.cache_dl[fb] if isinstance(self.cache_dl, dict) else self.cache_dl
        else:
            cache_dl = reference_cache_dl[fb] if isinstance(reference_cache_dl, dict) else reference_cache_dl

        sample_direction = "b" if fb == "f" else "f"
        control_point_times = self.get_control_point_times(sample_direction)

        eval_grid = self.grid_ys
        if eval_grid is None:
            n_grid = int(getattr(self.args.spline, "n_grid", 1000))
            eval_grid = torch.linspace(0.0, self.T, n_grid, device=self.device)

        old_method = self.langevin.method # supports gsbm
        self.langevin.method = "ours" 

        mse_losses = []
        target_vars = []
        better_markov_losses = []

        try:
            for _ in range(num_batches):
                batch = next(cache_dl)
                batch = {  k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items() }

                x0, x1 = batch["x0"], batch["x1"]
                B = x0.shape[0]

                t, s = self.sample_eval_markovian_times(B, fb, num_s_per_t)
                S = s.shape[1]

                if self.args.cost_name in DISC_STATE_COSTS:
                    mask_s = (s >= 0) & (s < self.K)
                    s_for_V = s.clamp(min=0, max=self.K - 1).long()
                    s_times = self.disc_cost_times[s_for_V]
                else:
                    mask_s = torch.ones_like(s, dtype=torch.bool)
                    s_for_V = s
                    s_times = s

                F_grid_ys = batch.get("F_grid_xs")
                gpath = gpath_lib.EndPointGaussianPath( t=control_point_times, xt=batch["mean_xt"], s=self.control_std_times, ys=batch["gamma_xs"], sigma=self.sigma, t_final=self.T, basedrift=BrownianBridgeDrift(), device=self.device, grid_ys=eval_grid, F_grid_ys=F_grid_ys, )
                gpath.eval()

                if gpath.gamma.F_grid is None:
                    gpath.gamma.build_grid()

                z_t, z_s, z_cv_s = self.get_train_samples_from_spline(t.squeeze(-1), fb,  gpath,s_times.squeeze(-1), mask_s.squeeze(-1), cv_s_times=None, )

                with torch.enable_grad(): # we also evaluate gsbm on our tsbm objective 
                    # target: what we minimize in formulas 19 (f) and 20 (b)
                    target = self.langevin.get_train_target_from_cond_sampler( x0=x0,x1=x1, z_t=z_t,
                                                                              t=t, fb=fb,cond_sampler=gpath,z_s=z_s, s=s_for_V, s_times=s_times,
                                                                                mask_s=mask_s, z_cv_s=z_cv_s, cv_s_times=None, coeff_cv_s=None,  cv_net=None, 
                                                                                ratio_iter=1.0, force_gsbm=False, )

                with torch.no_grad():
                    pred = self.score_forward(fb, z_t, t) # we predict v^theta_t(z_t)
                    pred = pred.unsqueeze(1).expand(-1, S, *([-1] * len(self.shape_x)))
                    pred = pred.reshape(B * S, *self.shape_x)

                    target_detached = target.detach()
                    sq_errors = (pred - target_detached) ** 2
                    mse = sq_errors.mean()

                    target_view = target_detached.reshape(B, S, *self.shape_x)
                    # but actually for sampled t, z_t: many targets which depend on sampled s -> we compute the mean and var associated to this sampling approx
                    target_mean = target_view.mean(dim=1, keepdim=True)
                    target_var = ((target_view - target_mean) ** 2).mean()

                    # better estimate: 
                    better_markov_approx = mse - target_var

                    mse_losses.append(mse.detach())
                    target_vars.append(target_var.detach())
                    better_markov_losses.append(better_markov_approx.detach())


            normalized_mse = torch.stack(mse_losses).mean()
            normalized_target_var = torch.stack(target_vars).mean()
            normalized_excess = torch.stack(better_markov_losses).mean()

            # we multiply by T to get our actual theoretical loss
            actual_mse = self.T * normalized_mse
            actual_target_var = self.T * normalized_target_var
            actual_excess = self.T * normalized_excess

            return {
                f"tsbm_markovian_loss_raw_{fb}": actual_mse,
                f"tsbm_markovian_target_var_{fb}": actual_target_var,
                f"tsbm_markovian_loss_diff_{fb}": actual_excess
            }

        finally:
            self.langevin.method = old_method
            if was_training:
                net.train()
            torch.random.set_rng_state(old_rng_state)
            if old_cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(old_cuda_rng_state)


    def compute_corrective_cv_term(self, x0, x1, t, z_s, s_times, mask_s, gpath, fb):
        """
        Computes the corrective control variate target term for discrete-time cost.

        - t: (B,1)
        - z_s: (B,S,D) : particles associated to cost times -> we have z_s[~mask_s]=z_t[~mask_s]
        - s_times: (B,S,1) : cost times associated to z_s, with values in {0, ..., self.K}
        - mask_s: (B,S,1) : whether z_s is valid (excludes invalid s_times)
        - gpath: gaussian VI module associated to the current batch
        - fb: 'f' or 'b'

        --> target_boundary: (B*S,D) -> corrective term for CV in discrete time (0 out of mask_s)
        """
        assert self.disc_cost_times is not None, 'This corrective term should only be computed for CV+discrete-time cost.'
        last_cost_time = self.disc_cost_times[-1]
        first_cost_time = self.disc_cost_times[0]
        b = t.shape[0]
        S = self.num_s_per_t
        assert z_s.shape == (b, S, *self.shape_x)
        assert s_times.shape == mask_s.shape == (b, S, 1)

        minus_ones = (-1,) * len(self.shape_x)
        x0 = x0.unsqueeze(1).expand(-1, S, *minus_ones).reshape(b * S, *self.shape_x)
        x1 = x1.unsqueeze(1).expand(-1, S, *minus_ones).reshape(b * S, *self.shape_x)

        if fb == 'f':
            # sampling on (s_max, T)
            delta_t = self.T - last_cost_time
            s_boundary = last_cost_time + self.eps + (delta_t - 2 * self.eps) * torch.rand((b, S, 1),
                                                                                           device=t.device)
            # we always have s_boundary > s_times
        else:
            # sampling on (0, s_min)
            delta_t = first_cost_time
            s_boundary = self.eps + (delta_t - 2 * self.eps) * torch.rand((b, S, 1), device=t.device)
            # we always have s_boundary < s_times
        # s_boundary:(b,S,1)
        # z_s_boundary|z_s
        with torch.no_grad():
            z_s_boundary = gpath.sample_s_given_t(s_times.squeeze(-1),
                                                  z_s,
                                                  s_boundary,
                                                  fb).detach().squeeze(2)  # (B,S,dim)
        assert z_s_boundary.shape == (b, S, *self.shape_x)

        z_s_boundary = z_s_boundary.reshape(b * S, *self.shape_x)
        s_boundary = s_boundary.reshape(b * S, 1)
        mask_s = mask_s.reshape(b * S, 1)
        t_ = t.detach().clone().unsqueeze(1).expand(-1, S, -1).reshape(b * S, 1)

        # compute the missing CV term
        _, B_cv = self.cv_net[fb](t_, s_boundary, fb=fb)
        if fb == 'f':
            target_boundary = -B_cv * delta_t * (x1 - z_s_boundary)
        else:
            target_boundary = B_cv * delta_t * (x0 - z_s_boundary)

        target_boundary *= mask_s
        assert target_boundary.shape == (b * S, *self.shape_x)
        return target_boundary
