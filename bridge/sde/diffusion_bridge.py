import torch
import numpy as np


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


class Twisted_BM:
    def __init__(self, t_final, sigma, shape_x, device):
        self.device = device

        self.T = t_final
        self.sigma = sigma
        self.d_x = shape_x

    @torch.no_grad()
    def sample_sde(self, x_start, sample_net, sample_direction, num_steps, sde_timesteps, dt, id_to_log,
                   save_pred=False):
        """
        - x_start: (B, shape_x)
        - sample_net: net that approximates the drift of the SDE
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

        # Use Euler method
        x = x_start.clone()
        index = 0
        for i in range(num_steps + 1):
            t = torch.ones((b, 1), device=self.device) * sde_ts[i]
            pred = sample_net(x, t)
            if i in id_to_log:
                log_x[:, index] = x.clone()
                if save_pred: log_pred[:, index] = pred
                index += 1
            if i < num_steps:
                x += pred * dt
                x += self.sigma * torch.randn_like(x, device=self.device) * np.sqrt(dt)

        return log_x, log_pred, sde_ts[id_to_log]


class Twisted_BM_ZeroCost(Twisted_BM):
    def __init__(self, t_final, sigma, shape_x, device):
        super().__init__(t_final, sigma, shape_x, device)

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
    def __init__(self, state_cost, method, scale_cost_by_sigma, t_final, sigma, shape_x, device):
        super().__init__(t_final, sigma, shape_x, device)
        self.V = state_cost
        assert method in ['ours', 'gsbm']
        self.method = method
        self.scale_cost_by_sigma = scale_cost_by_sigma

    def get_train_target_from_cond_sampler(self, x0, x1, z_t, z_s, t, s, s_times, mask_s_t, fb, cond_sampler):
        """
        - x0: (B, dim)
        - x1: (B, dim)
        - z_t: (B, dim) associated with times t : (B, 1)
        - z_s: (B, dim) associated with times s, s_times : (B, 1)
        - mask_s_t_ : (B,) with booleans if discrete time V // None if continuous time V
        - fb: 'f' or 'b'
        - cond_sampler: either gpath (for spline) or mcmc_sampler (for MCMC)

        Note:
        - if V is a continuous time cost: s=s_times
        - if V is a discrete time cost: s are indexes and s_times are corresponding discrete cost times

        --> target : (B, dim)
        """
        b = x0.shape[0]
        scale_s = self.sigma ** 2 if self.scale_cost_by_sigma else 1.0
        if self.method == 'gsbm':
            # only works for Spline conditional sampler
            with torch.no_grad():
                size_no_expand = (-1,) * len(self.d_x)
                z_t_mult = z_t.view(b, 1, 1, *self.d_x).expand(-1, -1, b, *size_no_expand)
                target = cond_sampler.drift(t.squeeze(-1), z_t_mult, fb)[torch.arange(b), 0, torch.arange(b)]
        else:
            # works for Spline and MCMC conditional sampler
            z_s_inp = z_s.detach().requires_grad_()
            cost_eval = self.V(xt=z_s_inp, t=s.squeeze(-1), mask=mask_s_t, cond_sampler=cond_sampler, imf_train=True)
            cost_eval.backward(torch.ones_like(z_s_inp[:, 0]))
            grad_cost = z_s_inp.grad
            assert x0.shape == x1.shape == z_t.shape == grad_cost.shape
            with torch.no_grad():
                if fb == 'f':
                    target = (x1 - z_t) / (self.T - t) - scale_s * (self.T - s_times) * grad_cost / (self.T - t)
                else:
                    target = (x0 - z_t) / t - scale_s * s_times * grad_cost / t
        return target
