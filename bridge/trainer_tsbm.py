import os
from collections import OrderedDict

import torch
import numpy as np
import hydra
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import TSBM_CacheLoader
from .sde import *
from .sde.diffusion_bridge import get_sde_timesteps
from .spline import ZeroBaseDrift, BrownianBridgeDrift
from .spline import gaussian_path as gpath_lib
from .runners import *
from .runners.config_getters import get_model, get_optimizer, get_plotter, get_logger, get_state_cost

DISC_STATE_COSTS = ['quadratic']  # discrete time state cost names


class TSBM:
    def __init__(self, init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                 accelerator=None):
        self.accelerator = accelerator
        self.device = self.accelerator.device

        self.args = args

        self.init_ds = init_ds
        self.final_ds = final_ds
        self.test_init_ds = test_init_ds
        self.test_final_ds = test_final_ds
        self.test_init_size = test_init_size
        self.test_final_size = test_final_size

        # general SB params
        self.T = self.args.T
        self.sigma = self.args.sigma
        self.first_coupling = self.args.first_coupling
        self.n_imf = self.args.outer_iters
        self.starting_direction = self.args.fb_sequence[0]
        assert self.starting_direction in ['f', 'b']

        # train/test params
        self.eps = self.args.eps
        self.N = self.args.train_num_steps  # (num_steps+1) = number of time-steps on (0,T)
        self.test_N = self.args.test_num_steps
        self.batch_size = self.args.batch_size
        self.num_repeat_data = self.args.get("num_repeat_data", 1)
        assert self.batch_size % self.num_repeat_data == 0
        self.num_iter = self.args.inner_iters
        self.loss_scale = self.args.loss_scale
        self.grad_clipping = self.args.grad_clipping
        self.scale_cost_by_sigma = self.args.scale_cost_by_sigma

        # control points for conditional sampling
        self.N_mean = None

        # need to sample pairs of time-steps (active for not zero state costs)
        self.sample_s = False

        # Langevin sampler
        self.langevin = None

        # set time discretization for train and test settings
        self.sde_ts, self.dt = get_sde_timesteps(self.T, self.N, self.eps)
        assert 2 * self.eps <= self.dt, 'Decrease num_steps or eps to ensure numerical stability.'
        self.test_sde_ts, self.test_dt = get_sde_timesteps(self.T, self.test_N, self.eps)

        # get state cost
        self.build_state_cost()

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
        self.build_dataloaders()

        self.npar = len(init_ds)
        self.cache_npar = self.args.cache_npar if self.args.cache_npar is not None else self.batch_size * self.args.cache_refresh_stride // self.num_repeat_data
        # self.cache_npar: size of the cached dataset used for training stage
        self.cache_epochs = (self.batch_size * self.args.cache_refresh_stride) / self.cache_npar
        # self.cache_epochs : How many passes of the cached dataset does each outer iteration perform
        self.data_epochs = (self.num_iter * self.cache_npar) / (self.npar * self.args.cache_refresh_stride)
        # self.data_epochs : How many passes on the training dataset does each outer iteration perform
        self.accelerator.print("Cache npar:", self.cache_npar)
        self.accelerator.print("Num repeat data:", self.num_repeat_data)
        self.accelerator.print("Cache epochs:", self.cache_epochs)
        self.accelerator.print("Data epochs:", self.data_epochs)

        self.plotter = self.get_plotter()

        self.stride = self.args.test_stride
        self.stride_log = self.args.log_stride

    # Conventions of the paper:
    # - x0 refers to time 0
    # - x1 refers to time T
    # - when sampling from backward SDE 0 ->T, we evaluate the net from T to 0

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

    def build_control_times(self):
        # The control times include the boundaries t=0 and t=T (up to epsilon threshold)

        # 1. Control times at initialization (first iteration)
        self.init_control_points_times = torch.linspace(0., self.T, self.N_mean, device=self.device)
        self.init_control_points_times_ = self.init_control_points_times.view(1, self.N_mean, 1)
        # 2. Control indexes : the control times are obtained by evaluating sde_ts in the following indexes
        self.control_point_indexes = np.linspace(0, self.N, self.N_mean).astype(int)

    def build_state_cost(self):
        self.V = get_state_cost(self.args)

        # The following attributes are used for discrete time state costs
        self.disc_cost_times = None
        self.K = None
        self.discrete_cfg = None

        if self.args.cost_name in DISC_STATE_COSTS:
            self.disc_cost_times = self.V.y_times
            self.K = self.V.K
            self.discrete_cfg = {'cost_times': self.disc_cost_times, 'num_cost_times': self.K}
            print('cgf', self.discrete_cfg)

    def build_checkpoints(self):
        self.first_pass = True  # Load and use checkpointed networks during first pass
        self.ckpt_prefixes = ["net_b", "optimizer_b", "net_f", "optimizer_f"]
        self.cache_dir = './cache/'
        if self.accelerator.is_main_process:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            os.makedirs(self.cache_dir, exist_ok=True)
        self.resume = self.args.start_from_checkpoint
        if self.resume:
            self.resume_b, self.resume_f = self.args.checkpoint_b is not None, self.args.checkpoint_f is not None
            assert self.resume_f or self.resume_b, 'Starting from checkpoint without saved models.'
            self.checkpoint_it, self.checkpoint_pass, self.step = \
                self.args.checkpoint_it, self.args.checkpoint_pass, self.args.checkpoint_iter
            print(
                f"Resuming training at iter {self.checkpoint_it}: {self.checkpoint_pass} step {self.args.checkpoint_iter}.")

            if self.resume_b:
                self.checkpoint_b = hydra.utils.to_absolute_path(self.args.checkpoint_b)
                self.optimizer_checkpoint_b = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_b)

            if self.resume_f:
                self.checkpoint_f = hydra.utils.to_absolute_path(self.args.checkpoint_f)
                self.optimizer_checkpoint_f = hydra.utils.to_absolute_path(self.args.optimizer_checkpoint_f)
        else:
            self.checkpoint_it = 1
            self.checkpoint_pass = self.starting_direction
            self.step = 1
            print(f"Starting training from scratch.")

    def build_models(self, forward_or_backward=None):
        net_f, net_b = get_model(self.args), get_model(self.args)

        if self.first_pass and self.resume:
            if self.resume_f:
                try:
                    net_f.load_state_dict(torch.load(self.checkpoint_f))
                except:
                    state_dict = torch.load(self.checkpoint_f)
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        name = k.replace("module.", "")  # remove "module."
                        new_state_dict[name] = v
                    net_f.load_state_dict(new_state_dict)

            if self.resume_b:
                try:
                    net_b.load_state_dict(torch.load(self.checkpoint_b))
                except:
                    state_dict = torch.load(self.checkpoint_b)
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        name = k.replace("module.", "")  # remove "module."
                        new_state_dict[name] = v
                    net_b.load_state_dict(new_state_dict)

        if forward_or_backward is None:
            net_f = self.accelerator.prepare(net_f)
            net_b = self.accelerator.prepare(net_b)
            self.net = torch.nn.ModuleDict({'f': net_f, 'b': net_b})
        if forward_or_backward == 'f':
            net_f = self.accelerator.prepare(net_f)
            self.net.update({'f': net_f})
        if forward_or_backward == 'b':
            net_b = self.accelerator.prepare(net_b)
            self.net.update({'b': net_b})

    def build_optimizers(self, forward_or_backward=None):
        optimizer_f, optimizer_b = get_optimizer(self.net['f'], self.args), get_optimizer(self.net['b'], self.args)

        if self.first_pass and self.resume:
            if self.resume_f:
                optimizer_f.load_state_dict(torch.load(self.optimizer_checkpoint_f))
            if self.resume_b:
                optimizer_b.load_state_dict(torch.load(self.optimizer_checkpoint_b))

        if forward_or_backward is None:
            self.optimizer = {'f': optimizer_f, 'b': optimizer_b}
        if forward_or_backward == 'f':
            self.optimizer.update({'f': optimizer_f})
        if forward_or_backward == 'b':
            self.optimizer.update({'b': optimizer_b})

    def get_logger(self, name='logs'):
        return get_logger(self.args, name)

    def get_plotter(self):
        return get_plotter(self, self.args)

    def accelerate(self, forward_or_backward):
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

    def build_dataloaders(self):
        self.plot_npar = min(self.args.plot_npar, len(self.test_init_ds), len(self.test_final_ds))

        self.cache_batch_size = min(self.args.cache_batch_size * self.accelerator.num_processes,
                                    len(self.init_ds))  # Adjust automatically to num_processes
        self.test_batch_size = min(self.args.test_batch_size * self.accelerator.num_processes,
                                   len(self.init_ds))  # Adjust automatically to num_processes

        # Initial dataset
        self.init_dl = self.build_dataloader(self.init_ds, batch_size=self.batch_size // self.num_repeat_data)
        self.cache_init_dl = self.build_dataloader(self.init_ds, batch_size=self.cache_batch_size)

        # Final dataset
        self.final_dl = self.build_dataloader(self.final_ds, batch_size=self.batch_size // self.num_repeat_data)
        self.cache_final_dl = self.build_dataloader(self.final_ds, batch_size=self.cache_batch_size)

        # Dataloaders for test metrics and plots
        self.save_dls_dict = {}
        self.save_test_init_dl = self.build_dataloader(self.test_init_ds, batch_size=self.test_batch_size,
                                                       shuffle=False, repeat=False)
        self.save_dls_dict["init"] = self.save_test_init_dl
        self.save_test_final_dl = self.build_dataloader(self.test_final_ds, batch_size=self.test_batch_size,
                                                        shuffle=False, repeat=False)
        self.save_dls_dict["final"] = self.save_test_final_dl

        batch = next(self.cache_init_dl)
        batch_x = batch[0]
        shape_x = batch_x[0].shape
        self.shape_x = shape_x

    def get_sample_net(self, fb):
        sample_net = self.net[fb]
        sample_net = sample_net.to(self.device)
        sample_net.eval()
        return sample_net

    def new_cacheloader(self, sample_direction, build_dataloader=True):
        """Loads the cache dataset by sampling the SDE in sample_direction.
        Shape of the cache dataset: cache_npar x N_mean x dim"""
        sample_net = self.get_sample_net(sample_direction)

        cache_npar = self.cache_npar
        assert cache_npar % self.cache_batch_size == 0
        num_batches = cache_npar // self.cache_batch_size

        new_ds = TSBM_CacheLoader(sample_direction,
                                  sample_net,
                                  self.control_point_indexes,
                                  self.cache_init_dl,
                                  self.cache_final_dl,
                                  num_batches,
                                  self.langevin, self)

        if build_dataloader:
            new_dl = self.build_dataloader(new_ds, batch_size=self.batch_size // self.num_repeat_data)
            return new_dl

    def train(self):
        for n in range(self.checkpoint_it, self.n_imf + 1):
            other_dir = 'f' if self.checkpoint_pass == 'b' else 'b'
            if n == self.checkpoint_it:
                self.imf_iter(self.checkpoint_pass, n)
                if self.checkpoint_pass == self.starting_direction:
                    self.imf_iter(other_dir, n)
            else:
                self.imf_iter(self.args.fb_sequence[0], n)
                self.imf_iter(self.args.fb_sequence[1], n)

    def get_train_continuous_times(self, fb):
        """ Designed for continuous time state cost functions.

        Returns sampled times to compute the Markovian projection loss in direction forward_or_backward:
        - t: (batch_size, 1)
        - s: (batch_size, 1)  -> None if self.sample_s is None
        - mask_s_t: None
        """
        # uniform sampling on (2*eps,T-2*eps)
        t = (self.T - 4 * self.eps) * torch.rand((self.batch_size, 1), device=self.device) + 2 * self.eps
        if fb == 'f' and self.sample_s:
            # uniform sampling on (t+eps,T-eps)
            s = (self.T - t - 2 * self.eps) * torch.rand((self.batch_size, 1), device=self.device) + self.eps + t
            assert (t - s).max() < 0
        elif fb == 'b' and self.sample_s:
            # uniform sampling on (eps,t-eps)
            s = (t - 2 * self.eps) * torch.rand((self.batch_size, 1), device=self.device) + self.eps
            assert (t - s).min() > 0
        else:
            s = None
        mask_s_t = None
        return t, s, mask_s_t

    def get_train_discrete_times(self, fb):
        """Designed for discrete time state cost functions.

        Returns sampled times to compute the Markovian projection loss in direction fb:
        - t: (batch_size, 1)
        - index_s: (batch_size, 1)  -> indexes of sampled cost times or None if self.sample_s is None
        - mask_s_t: (batch_size, 1) -> None if self.sample_s is None

        Note: only times index_s[mask_s_t] correspond to truthful cost times.
        """
        assert self.disc_cost_times is not None

        # uniform sampling on (2*eps,T-2*eps)
        t = (self.T - 4 * self.eps) * torch.rand((self.batch_size,), device=self.device) + 2 * self.eps  # (batch_size,)
        t_ = t.view(self.batch_size, 1).expand(-1, self.K)  # (batch_size, K)
        cost_times_ = self.disc_cost_times.view(1, self.K).expand(self.batch_size, -1)  # (batch_size, K)

        if self.sample_s:
            mask = cost_times_ >= t_ + self.eps if fb == 'f' else cost_times_ <= t_ - self.eps  # (batch_size, K)

            total_s = mask.sum(dim=1)  # (batch_size,): the number of possible s to be chosen for each t -> int
            mask_s_t = total_s > 0  # (batch_size,): can we choose some s for each t ? -> boolean

            if fb == 'f':
                upper_s = self.K * torch.ones((self.batch_size,), device=self.device, dtype=torch.int64)  # -> int
                low_s = self.K - total_s  # (batch_size,): first index of s -> between 0 and K (K = no s can be chosen)
                low_s_reg = (self.K - 1) * torch.ones((self.batch_size,), device=self.device, dtype=torch.int64)
                low_s = torch.min(low_s, low_s_reg)  # (batch_size,): between 0 and K-1 -> int
                # uniform sampling among the cost times > t
            else:
                low_s = torch.zeros((self.batch_size,), device=self.device, dtype=torch.int64)  # -> int
                upper_s = total_s  # (batch_size,): last index of s + 1 -> between 0 (no s can be chosen) and K
                upper_s_reg = torch.ones((self.batch_size,), device=self.device, dtype=torch.int64)
                upper_s = torch.max(upper_s, upper_s_reg)  # (batch_size,): between 1 and K -> int
                # uniform sampling among the cost times < t

            index_s = torch.concatenate(
                [torch.randint(low, high, (1,), device=self.device) for low, high in
                 zip(low_s, upper_s)])  # (batch_size,)
            s = self.disc_cost_times[index_s]  # (batch_size,)

            t = t.unsqueeze(-1)
            s = s.unsqueeze(-1)
            index_s = index_s.unsqueeze(-1)
            mask_s_t = mask_s_t.unsqueeze(-1)

            if fb == 'f':
                assert (t - s)[mask_s_t].max() < 0
            else:
                assert (t - s)[mask_s_t].min() > 0
        else:
            index_s = None
            mask_s_t = None
        return t, index_s, mask_s_t

    def get_control_point_times(self, sample_direction, first_it=False):
        """
        According to sample_direction, returns:
        - t_space, (N_mean,): grid time of control points (increasing order).
        """
        if first_it:
            t_space = self.init_control_points_times
        else:
            index_to_save = self.control_point_indexes
            ts = self.sde_ts[sample_direction].clone()
            t_space = ts[index_to_save]
            if sample_direction == 'b':
                t_space = torch.flip(t_space, dims=[0])
        return t_space

    def get_train_loss(self, x0, x1, x_t, control_point_times, t, s, mask_s_t, forward_or_backward, first_it):
        raise NotImplementedError

    def imf_iter(self, forward_or_backward, n):
        """Markovian projection in direction forward_or_backward at iteration n."""
        self.accelerator.print('IMF iteration: ' + str(n) + '/' + str(self.n_imf) + ', dir:' + forward_or_backward)

        if self.first_pass:
            step = self.step
        else:
            step = 1

        self.set_seed(seed=self.compute_current_step(step - 1,
                                                     n) * self.accelerator.num_processes + self.accelerator.process_index)
        self.i, self.n, self.fb = step - 1, n, forward_or_backward

        if (not self.first_pass) and (not self.args.use_prev_net):
            self.build_models(forward_or_backward)
            self.build_optimizers(forward_or_backward)

        self.accelerate(forward_or_backward)

        first_it = (n == 1) and (forward_or_backward == self.starting_direction)
        sample_direction, _ = self.compute_prev_it(forward_or_backward, n)

        control_point_times = self.get_control_point_times(sample_direction, first_it)
        # control times are given in increasing order

        for i in tqdm(range(step, self.num_iter + 1), mininterval=30):

            if (i == step) or ((i - 1) % self.args.cache_refresh_stride == 0):
                new_dl = None
                torch.cuda.empty_cache()
                if not first_it:
                    new_dl = self.new_cacheloader(sample_direction)

            self.net[forward_or_backward].train()

            self.set_seed(
                seed=self.compute_current_step(i, n) * self.accelerator.num_processes + self.accelerator.process_index)
            if first_it:
                x0, x1 = next(self.init_dl)[0], next(self.final_dl)[0]
                # Linear interpolant to initialize the control points
                x_t = (1 - self.init_control_points_times_ / self.T) * x0.view(self.batch_size, 1, *self.shape_x) + \
                      (self.init_control_points_times_ / self.T) * x1.view(self.batch_size, 1, *self.shape_x)
            else:
                x_t = next(new_dl)[0]

            x_t = x_t.to(self.device)
            x_t = x_t.repeat_interleave(self.num_repeat_data, dim=0)
            x0, x1 = x_t[:, 0], x_t[:, -1]

            # get train times
            if self.args.cost_name in DISC_STATE_COSTS:
                t, s, mask_s_t = self.get_train_discrete_times(forward_or_backward)
                # here, s is a tensor of indexes
            else:
                t, s, mask_s_t = self.get_train_continuous_times(forward_or_backward)
                # here, s is a tensor of times

            imf_loss, vi_result = self.get_train_loss(x0, x1, x_t, control_point_times, t, s, mask_s_t,
                                                      forward_or_backward, first_it)

            self.accelerator.backward(imf_loss)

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
                           'grad_norm': total_norm,
                           'cache_epochs': self.cache_epochs,
                           'num_repeat_data': self.num_repeat_data,
                           'data_epochs': self.data_epochs}
                if vi_result is not None:
                    metrics['spline_loss'] = vi_result['losses'][-1]
                self.logger.log_metrics(metrics, step=self.compute_current_step(i, n))

            self.optimizer[forward_or_backward].step()
            self.optimizer[forward_or_backward].zero_grad(set_to_none=True)

            self.i, self.n, self.fb = i, n, forward_or_backward

            if i != self.num_iter:
                self.save_step(i, n, forward_or_backward, vi_result)

        # we keep the last vi_result for saving
        self.save_step(self.num_iter, n, forward_or_backward, vi_result)

        self.net[forward_or_backward] = self.accelerator.unwrap_model(self.net[forward_or_backward])
        self.clear()
        self.first_pass = False

    def save_current_ckpt(self):
        self.save_ckpt(self.i, self.n, self.fb)

    def save_step(self, i, n, fb, vi_result=None):
        if i % self.stride == 0 or i == self.num_iter:
            self.save_ckpt(i, n, fb)
            self.plot_and_test_step(i, n, fb, vi_result)

    def save_ckpt(self, i, n, fb):
        if self.accelerator.is_main_process:
            name_net = f'net_{fb}_{n:03}_{i:07}.ckpt'
            name_net_ckpt = os.path.join(self.ckpt_dir, name_net)
            torch.save(self.accelerator.unwrap_model(self.net[fb]).state_dict(), name_net_ckpt)
            name_opt = f'optimizer_{fb}_{n:03}_{i:07}.ckpt'
            name_opt_ckpt = os.path.join(self.ckpt_dir, name_opt)
            torch.save(self.optimizer[fb].optimizer.state_dict(), name_opt_ckpt)

    def plot_and_test_step(self, i, n, fb, vi_result=None):
        self.set_seed(seed=0 + self.accelerator.process_index)
        print('Saving and plotting...')
        test_metrics = self.plotter(i, n, fb, vi_result)
        print('Saving and plotting: DONE !')
        if self.accelerator.is_main_process:
            self.save_logger.log_metrics(test_metrics, step=self.compute_current_step(i, n))
        return test_metrics


class DSBM(TSBM):
    def __init__(self, init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                 accelerator=None):
        super().__init__(init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                         accelerator)

        # 2 control points: t=0 and t=T
        self.N_mean = 2

        # Build control times
        self.build_control_times()

        # Build Langevin sampler
        self.langevin = Twisted_BM_ZeroCost(self.T, self.sigma, self.shape_x, self.device)

    def get_train_samples_from_bridge(self, x0, x1, t):
        z_t = (t / self.T) * x1 + (1. - t / self.T) * x0
        z = torch.randn_like(z_t)
        z_t += self.sigma * torch.sqrt(t * (1. - t / self.T)) * z
        return z_t, z

    def get_train_loss(self, x0, x1, x_t, control_point_times, t, s, mask_s_t, fb, first_it):
        """
        - x0: (B, dim)
        - x1: (B, dim)
        - x_t: (B, N_mean, dim)
        - control_point_times: (N_mean, )
        - t: (B, 1)
        - s: None
        - mask_s_t: None
        - fb: 'f' or 'b'
        - first_it: True or False

        Returns:
        - imf_loss: scalar
         """
        assert s is None and mask_s_t is None
        assert len(control_point_times) == 2

        # Sample from the previous path measure with Brownian bridge
        z_t, z_noise = self.get_train_samples_from_bridge(x0, x1, t)
        target = self.langevin.get_train_target_from_bridge(x0, x1, z_noise, t, fb)
        pred = self.net[fb](z_t, t)

        # Define loss rescaling
        if self.loss_scale and fb == 'f':
            loss_scale = torch.sqrt(1. + self.sigma ** 2 * (t / self.T) / (self.T - t))
        elif self.loss_scale and fb == 'b':
            loss_scale = torch.sqrt(1. + self.sigma ** 2 * (1. - t / self.T) / t)
        else:
            loss_scale = 1.

        # Compute IMF loss
        imf_loss = F.mse_loss(pred / loss_scale, target / loss_scale)

        return imf_loss, None


class TSBM_Spline(TSBM):
    def __init__(self, init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                 accelerator=None):
        super().__init__(init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                         accelerator)

        # Activate sampling of pairs of timesteps
        self.sample_s = True

        # Control points for Gaussian VI approximation
        self.N_mean = self.args.spline.N_mean
        assert self.N_mean > 1
        self.N_std = self.args.spline.N_std
        assert self.N_std > 1

        # Type of VI loss
        self.vi_loss = self.args.spline.vi_loss
        assert self.vi_loss in ['ours', 'gsbm']
        if self.vi_loss == 'gsbm':
            self.loss_scale = False

        # Build control times
        self.build_spline_control_times()

        # Build Langevin sampler
        self.langevin = Twisted_BM_Spline(self.V, self.vi_loss, self.scale_cost_by_sigma, self.T, self.sigma,
                                          self.shape_x, self.device)

    def build_spline_control_times(self):
        # Build control times for spline means
        self.build_control_times()
        # Build control times for spline stds
        self.control_std_times = torch.linspace(0, self.T, self.N_std, device=self.device)

    @torch.no_grad()
    def get_train_samples_from_spline(self, t, s, fb, gpath, ds=0.01):
        """
        - t: (B,)
        - s: (B,)
        - fb: 'f' or 'b'
        - gpath: Gaussian VI module
        - ds: step-size used for SDE in VI

        --> z_t: (B, dim)
        --> z_s: (B, dim): if self.vi_loss=='gsbm', tensor of zeros
        """

        # 1. Sampling zt
        b = self.batch_size
        assert b == t.shape[0]
        assert b == s.shape[0]
        z_t = gpath.sample_xt(t, 1).detach()[torch.arange(b), 0, torch.arange(b)]

        # 2. Sampling zs
        if self.vi_loss == 'ours':
            z_s = gpath.sample_sde(t, z_t, s, ds, fb)
        else:
            z_s = torch.zeros_like(z_t)

        return z_t, z_s

    def get_train_loss(self, x0, x1, x_t, control_point_times, t, s, mask_s_t, fb, first_it):
        """
        - x0: (B, dim)
        - x1: (B, dim)
        - x_t: (B, N_mean, dim)
        - control_point_times: (N_mean, )
        - t: (B, 1)
        - s: (B, 1) -> tensor of int if discrete time V or float if continuous time V
        - mask_s_t: (B,1) if discrete time V or None if continuous time V
        - fb: 'f' or 'b'
        - first_it: True or False

        Returns:
        - imf_loss: scalar
        - vi_results: dict of VI metrics
         """
        # Create the variational approximation path
        std_t = torch.zeros(self.batch_size, self.N_std, 1, device=self.device)
        basedrift = BrownianBridgeDrift() if self.vi_loss == 'ours' else ZeroBaseDrift()
        gpath = gpath_lib.EndPointGaussianPath(t=control_point_times, xt=x_t, s=self.control_std_times, ys=std_t,
                                               sigma=self.sigma, t_final=self.T, basedrift=basedrift,
                                               device=self.device)

        # Optimize the spline
        loss_fn = gpath_lib.build_loss_fn(gpath=gpath, sigma=self.sigma, V=self.V,
                                          scale_cost_by_sigma=self.scale_cost_by_sigma,
                                          discrete_setting=self.discrete_cfg)

        gpath, vi_results = gpath_lib.fit(ccfg=self.args.spline, gpath=gpath, fb=fb, loss_fn=loss_fn,
                                          cost_name=self.args.cost_name, discrete_cfg=self.discrete_cfg,
                                          first_it=first_it, eps=self.eps, verbose=True)

        # Get the s times
        if mask_s_t is not None:
            s_times = self.disc_cost_times[s] * mask_s_t + t * (~mask_s_t)  # (B,1)
            # if no truthful s time, we set s_time to t by default
            mask_s_t = mask_s_t.squeeze(-1)
        else:
            s_times = s  # (B,1)

        # Sample from gpath
        z_t, z_s = self.get_train_samples_from_spline(t.squeeze(-1), s_times.squeeze(-1), fb, gpath)
        # in the discrete time case: z_s=z_t if no truthful s time

        # Compute the target and the prediction
        target = self.langevin.get_train_target_from_spline(x0, x1, z_t, z_s, t, s, mask_s_t, fb, gpath)
        pred = self.net[fb](z_t, t)

        # Define loss rescaling
        gamma_points = gpath.gamma(t.squeeze(-1))[torch.arange(self.batch_size), torch.arange(self.batch_size)]
        if self.loss_scale and fb == 'f':
            loss_scale = torch.sqrt(1. + (gamma_points / (self.T - t)) ** 2)
        elif self.loss_scale and fb == 'b':
            loss_scale = torch.sqrt(1. + (gamma_points / t) ** 2)
        else:
            loss_scale = 1.

        # Compute IMF loss
        imf_loss = F.mse_loss(pred / loss_scale, target / loss_scale)

        return imf_loss, vi_results


class TSBM_MCMC(TSBM):
    def __init__(self, init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                 accelerator=None):
        super().__init__(init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                         accelerator)
