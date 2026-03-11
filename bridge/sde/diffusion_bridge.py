import torch
import numpy as np
from tqdm import trange


def get_sde_timesteps(t_final, num_steps, eps):
    """
    Returns constant dt and two time grids used in simulation of discretized controlled SDEs:
    - sde_ts['f'], (num_steps+1,): 2*eps -> t_final-2*eps (forward times)
    - sde_ts['b'], (num_steps+1,): t_final-2*eps -> 2*eps (backward times)
     """
    dt = (t_final - 4 * eps) / num_steps
    ts = torch.arange(num_steps + 1) * dt + 2 * eps
    sde_ts = {'f': ts, 'b': t_final - ts}
    return sde_ts, dt


class DenoiserToVelocityReparamWrapper(torch.nn.Module):
    def __init__(self, net, t_final, sample_direction):
        super().__init__()
        self.net = net
        self.T = t_final
        self.fb = sample_direction

    def forward(self, x, t):
        if self.fb == 'f':
            return (self.net(x, t) - x) / (self.T - t)
        else:
            return (self.net(x, t) - x) / t


class Twisted_BM:
    def __init__(self, t_final, sigma, shape_x, loss_param, device):
        self.device = device

        self.T = t_final
        self.sigma = sigma
        self.d_x = shape_x
        self.loss_param = loss_param  # 'velocity', 'denoiser'

    @torch.no_grad()
    def sample_sde(self, x_start, sample_net, sample_direction, num_steps, sde_timesteps, dt, id_to_log,
                   save_pred=False, verbose=False):
        """
        - x_start: (B, shape_x)
        - sample_net: net that approximates the drift of the SDE (velocity) or the predicted terminal state (denoiser)
        - sample_direction: 'f' or 'b'
        - num_steps: int -> nb of SDE integration steps
        - sde_timesteps: (num_steps+1, ) -> associated times
            - if sample_direction=='f': increasing times
            - if sample_direction=='b': decreasing times
        - dt: float -> SDE integration step-size
        - id_to_log: (n,) where 0 < n <= num_steps+1 -> array of indexes between 0 and num_steps to be saved

        Returns:
        - log_x: (B, n, shape_x)
        - log_pred: (B, n, shape_x) if save_pred else None
        - ts: (n,) -> corresponding times
        """
        sde_ts = sde_timesteps[sample_direction]
        assert len(sde_ts) == num_steps + 1
        assert 0 < len(id_to_log) <= len(sde_ts)
        assert id_to_log.min() >= 0 and id_to_log.max() <= num_steps
        b = x_start.shape[0]
        log_x = torch.zeros((b, len(id_to_log), *self.d_x), device=self.device)
        log_pred = torch.zeros((b, len(id_to_log), *self.d_x), device=self.device) if save_pred else None

        # Reparameterize if necessary
        if self.loss_param == 'denoiser':
            velocity_net = DenoiserToVelocityReparamWrapper(sample_net, self.T, sample_direction)
        else:
            velocity_net = sample_net

        # Use Euler method
        x = x_start.clone()
        index = 0
        bar = trange(num_steps + 1) if verbose else range(num_steps + 1)
        for i in bar:
            t = torch.ones((b, 1), device=self.device) * sde_ts[i]
            pred = velocity_net(x, t)
            if i in id_to_log:
                log_x[:, index] = x.clone()
                if save_pred: log_pred[:, index] = pred
                index += 1
            if i < num_steps:
                x += pred * dt
                x += self.sigma * torch.randn_like(x, device=self.device) * np.sqrt(dt)

        return log_x, log_pred, sde_ts[id_to_log]


class Twisted_BM_ZeroCost(Twisted_BM):
    def __init__(self, t_final, sigma, shape_x, loss_param, device):
        super().__init__(t_final, sigma, shape_x, loss_param, device)

    def get_train_target_from_bridge(self, x0, x1, z_noise, t, fb):
        """
        - x0: (B, dim)
        - x1: (B, dim)
        - z_noise: (B, dim) -> standard Gaussian noise
        - t: (B, 1)
        - fb: 'f' or 'b'

        --> target : (B, dim)
        """
        with torch.no_grad():
            if self.loss_param == 'denoiser':
                target = x1 if fb == 'f' else x0
            else:
                if fb == 'f':
                    # (x1-z_t)/(T-t)
                    target = (x1 - x0) / self.T
                    target -= self.sigma * torch.sqrt((t / self.T) / (self.T - t)) * z_noise
                else:
                    # (x0-z_t)/t
                    target = (x0 - x1) / self.T
                    target -= self.sigma * torch.sqrt((1. - t / self.T) / t) * z_noise
            return target


class Twisted_BM_GeneralCost(Twisted_BM):
    def __init__(self, state_cost, method, t_final, sigma, shape_x, loss_param, device):
        super().__init__(t_final, sigma, shape_x, loss_param, device)
        self.V = state_cost
        assert method in ['ours', 'gsbm']
        self.method = method

    def get_train_target_from_cond_sampler(self, x0, x1, z_t, z_s, t, s, s_times, mask_s_t, fb, cond_sampler):
        """
        - x0: (B, dim)
        - x1: (B, dim)
        - z_t: (B, dim) associated with times t : (B, 1)
        - z_s: (B, S, dim) associated with times s, s_times : (B, S, 1)
        - mask_s_t : (B, S, 1) with booleans if discrete time V // None if continuous time V
        - fb: 'f' or 'b'
        - cond_sampler: either gpath (for spline) or mcmc_sampler (for MCMC) based on the B pairs (x0,x1)

        Note:
        - here, S corresponds to num_s_per_t
        - if V is a continuous time cost: s=s_times
        - if V is a discrete time cost: s are indexes and s_times are corresponding discrete cost times

        --> target : (B*S, dim)
        """
        B = x0.shape[0]
        if self.method == 'gsbm':
            with torch.no_grad():
                size_no_expand = (-1,) * len(self.d_x)
                z_t_mult = z_t.view(B, 1, 1, *self.d_x).expand(-1, -1, B, *size_no_expand)
                target = cond_sampler.drift(t.squeeze(-1), z_t_mult, fb)[torch.arange(B), 0, torch.arange(B)]
                assert target.shape == (B, *self.d_x)
        else:
            S = z_s.shape[1]
            # expand all quantities to B*S
            minus_ones = (-1,) * len(self.d_x)
            x0 = x0.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.d_x)
            x1 = x1.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.d_x)
            z_t = z_t.unsqueeze(1).expand(-1, S, *minus_ones).reshape(B * S, *self.d_x)
            t = t.unsqueeze(1).expand(-1, S, -1).reshape(B * S, 1)
            z_s = z_s.reshape(B * S, *self.d_x)
            s = s.reshape(B * S, 1)
            s_times = s_times.reshape(B * S, 1)
            if mask_s_t is not None:
                mask_s_t = mask_s_t.reshape(B * S, 1)

            # auto diff to compute the gradient of the potential
            z_s_inp = z_s.detach().requires_grad_(True)
            cost_eval = self.V(xt=z_s_inp, t=s.squeeze(-1),
                               mask=mask_s_t.squeeze(-1) if mask_s_t is not None else mask_s_t,
                               cond_sampler=cond_sampler,
                               imf_train=True)
            cost_eval.sum().backward()
            grad_cost = z_s_inp.grad
            assert x0.shape == x1.shape == z_t.shape == grad_cost.shape

            with torch.no_grad():
                if self.loss_param == 'denoiser':
                    if fb == 'f':
                        target = x1 - (self.T - s_times) * (self.T - t) * grad_cost
                    else:
                        target = x0 - s_times * t * grad_cost
                else:
                    if fb == 'f':
                        target = (x1 - z_t) / (self.T - t) - (self.T - s_times) * grad_cost
                    else:
                        target = (x0 - z_t) / t - s_times * grad_cost
            assert target.shape == (B * S, *self.d_x)
        return target
