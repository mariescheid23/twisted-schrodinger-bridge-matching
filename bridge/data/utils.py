import os
import torch
import math


def gather(outputs, key):
    return torch.cat([o[key].detach().cpu() for o in outputs], dim=0)


class Gaussian:
    def __init__(self, mu, var, device, generator=None):
        self.mean = torch.tensor(mu).float().to(device)
        self.std = torch.tensor(var).to(device).sqrt()
        self.device = device
        self.generator = generator

    def __call__(self, n):
        noise_shape = (n,) + self.mean.shape
        return torch.randn(*noise_shape, generator=self.generator, device=self.device) * self.std + self.mean


class GaussianMixture(Gaussian):
    def __init__(self, mu, var, device, generator=None):
        super().__init__(mu, var, device, generator)
        # modes with same weight and same variance
        self.num_modes = len(mu)
        self.shape_x = self.mean[0].shape

    def __call__(self, n):
        selected_modes = torch.randint(0, self.num_modes, (n,), generator=self.generator)
        selected_means = self.mean[selected_modes]
        noise_shape = (n,) + self.shape_x
        return torch.randn(*noise_shape, generator=self.generator, device=self.device) * self.std + selected_means


# -------------------------- ANALYTICAL GAUSSIAN SB SETTING --------------------------------------------

class GaussianSB:
    def __init__(self, args, t_sample, cost_std, y):
        super().__init__()
        self.device = args.device

        self.scale_cost_by_sigma = args.scale_cost_by_sigma
        self.sigma = args.sigma
        self.t_final = args.T

        self.mu_0 = torch.tensor(args.dataset.mu_0).float().to(self.device)
        self.mu_1 = torch.tensor(args.dataset.mu_1).float().to(self.device)
        self.var_0 = args.dataset.var_0
        self.var_1 = args.dataset.var_1

        self.t_sample = t_sample
        self.cost_std = cost_std
        self.y = y

        self.generator = torch.Generator()
        self.generator.manual_seed(args.seed)

        self.dim = args.dim
        self.cov_0_T = self.get_cov_0_T()

    def get_cov_0_T(self):
        """
        Returns float.
        """
        scale = self.sigma ** 2 if self.scale_cost_by_sigma else 1.0
        sig_0_T_sq = self.sigma ** 2 * (self.t_final - self.t_sample)
        sig_0_T_sq += self.sigma ** 2 * self.cost_std ** 2 * self.t_sample / (
                self.cost_std ** 2 + scale * self.t_sample)
        alpha = self.cost_std ** 2 / (self.cost_std ** 2 + scale * self.t_sample)
        return (-sig_0_T_sq + math.sqrt(sig_0_T_sq ** 2 + 4 * alpha ** 2 * self.var_0 * self.var_1)) / (2. * alpha)

    def sample_x1_given_x0(self, x0):
        """
        - x1 : (B,D) --> (B,D)
        """
        mean = self.mu_1 + self.cov_0_T * (x0 - self.mu_0) / self.var_0
        var = self.var_1 - self.cov_0_T ** 2 / self.var_0
        return torch.randn(*x0.shape, generator=self.generator, device=self.device) * math.sqrt(var) + mean

    def sample_x0_given_x1(self, x1):
        """
        - x1 : (B,D) --> (B,D)
        """
        mean = self.mu_0 + self.cov_0_T * (x1 - self.mu_1) / self.var_1
        var = self.var_0 - self.cov_0_T ** 2 / self.var_1
        return torch.randn(*x1.shape, generator=self.generator, device=self.device) * math.sqrt(var) + mean

    def get_SB_means_and_vars(self, t):
        """
        - t: (T,)
        ==============
        dict['means]: (T,D)
        dict['vars]: (T,D) -> constant vars on the diagonal
        """
        t = t.unsqueeze(-1)
        scale = self.sigma ** 2 if self.scale_cost_by_sigma else 1.0
        total_var = self.t_final * self.cost_std ** 2 + scale * self.t_sample * (self.t_final - self.t_sample)
        mask = t <= self.t_sample

        # 1. compute means

        # t_plus: t > t_sample
        coeff_0_plus = self.cost_std ** 2 * (self.t_final - t) / total_var
        coeff_1_plus = (t - self.t_sample) / (self.t_final - self.t_sample)
        coeff_1_plus += coeff_0_plus * self.t_sample / (self.t_final - self.t_sample)
        const_plus = scale * self.t_sample * (self.t_final - t) * self.y.mean(dim=0) / total_var
        mean_t_plus = coeff_0_plus * self.mu_0 + coeff_1_plus * self.mu_1 + const_plus

        # t_minus: t <= t_sample
        coeff_1_minus = self.cost_std ** 2 * t / total_var
        coeff_0_minus = (self.t_sample - t) / self.t_sample
        coeff_0_minus += (self.t_final - self.t_sample) * coeff_1_minus / self.t_sample
        const_minus = scale * (self.t_final - self.t_sample) * t * self.y.mean(dim=0) / total_var
        mean_t_minus = coeff_0_minus * self.mu_0 + coeff_1_minus * self.mu_1 + const_minus

        all_means = mean_t_minus * mask + mean_t_plus * (~mask)

        # 2. compute vars

        # t_plus: t > t_sample
        var_t_plus = self.sigma ** 2 * (self.t_final - t) * (t - self.t_sample) / (self.t_final - self.t_sample)
        var_t_plus += self.cost_std ** 2 * self.sigma ** 2 * (self.t_final - t) ** 2 * self.t_sample / (
                total_var * (self.t_final - self.t_sample))
        var_t_plus += coeff_0_plus ** 2 * self.var_0 + coeff_1_plus ** 2 * self.var_1
        var_t_plus += 2 * coeff_0_plus * coeff_1_plus * self.cov_0_T

        # t_plus: t > t_sample
        var_t_minus = self.sigma ** 2 * t * (self.t_sample - t) / self.t_sample
        var_t_minus += self.cost_std ** 2 * self.sigma ** 2 * t ** 2 * (self.t_final - self.t_sample) / (
                total_var * self.t_sample)
        var_t_minus += coeff_0_minus ** 2 * self.var_0 + coeff_1_minus ** 2 * self.var_1
        var_t_minus += 2 * coeff_0_minus * coeff_1_minus * self.cov_0_T

        all_vars = var_t_minus * mask + var_t_plus * (~mask)
        all_vars = all_vars.expand(-1, self.dim)

        return {'means': all_means, 'vars': all_vars}


class QuadraticCondDistr(torch.nn.Module):
    def __init__(self, t_final, sigma, scale_cost_by_sigma, cost_std, t_sample, y, x0, x1):
        super().__init__()
        self.t_final = t_final
        self.sigma = sigma
        self.scale_cost_by_sigma = scale_cost_by_sigma

        self.cost_std = cost_std
        self.t_sample = t_sample
        assert 0 < t_sample < t_final
        self.y = y  # observations at time t_sample : (K, D)

        self.x0 = x0
        self.x1 = x1
        B, D = self.x0.shape
        assert self.x1.shape == (B, D)

        self.mean_t_sample = self.get_mean_t_sample()
        self.var_t_sample = self.get_var_t_sample()

        self.mean = QuadraticCondMean(t_final, sigma, t_sample, self.mean_t_sample, x0, x1)
        self.std = QuadraticCondStd(t_final, sigma, t_sample, self.var_t_sample)

    def get_var_t_sample(self):
        """Returns the variance of Q^V_{t_sample|0,T} --> float."""
        scale = self.sigma ** 2 if self.scale_cost_by_sigma else 1.0
        total_var = self.t_final * self.cost_std ** 2 + scale * self.t_sample * (self.t_final - self.t_sample)
        var = self.sigma ** 2 * self.cost_std ** 2 * self.t_sample * (self.t_final - self.t_sample)
        var /= total_var
        return var

    def get_mean_t_sample(self):
        """Returns the mean of Q^V_{t_sample|0,T}(.|x0,x1) -> (B,D)"""
        scale = self.sigma ** 2 if self.scale_cost_by_sigma else 1.0
        total_var = self.t_final * self.cost_std ** 2 + scale * self.t_sample * (self.t_final - self.t_sample)
        mean = self.cost_std ** 2 * self.t_sample * self.x1 + self.cost_std ** 2 * (
                self.t_final - self.t_sample) * self.x0
        mean += scale * self.t_sample * (self.t_final - self.t_sample) * self.y.mean(dim=0)
        mean /= total_var
        return mean

    def drift(self, t, xt, fb):
        """
        - t : (T,)
        - xt : (B, N, T, D)
        fb: 'f' or 'b'
        ===
        drift: (B, N, T, D)
        """
        B, N, T, D = xt.shape
        assert t.shape == (T,)
        mean, dmean = torch.autograd.functional.jvp(self.mean, t, torch.ones_like(t), create_graph=False)  # (B,T,D)
        std, dstd = torch.autograd.functional.jvp(self.std, t, torch.ones_like(t), create_graph=False)  # (T,)

        dmean = dmean.view(B, 1, T, D)
        mean = mean.view(B, 1, T, D)
        std = std.view(1, T, 1).expand(B, -1, -1)  # (B,T,1)
        dstd = dstd.view(1, T, 1).expand(B, -1, -1)  # (B,T,1)

        if fb == 'f':
            # u = ∂m + a (x - m),
            # a = (\dot γ - σ^2 / 2γ) / γ
            a = (dstd - self.sigma ** 2 / (2. * std)) / std
            if self.sigma == 0:
                a = torch.zeros_like(a)  # handle deterministic cases
            drift = dmean + a.view(B, 1, T, 1) * (xt - mean)
        else:
            # u = -∂m + a (x - m),
            # a = (-\dot γ - σ^2 / 2γ) / γ
            a = (-dstd - self.sigma ** 2 / (2. * std)) / std
            if self.sigma == 0:
                a = torch.zeros_like(a)  # handle deterministic cases
            drift = -dmean + a.view(B, 1, T, 1) * (xt - mean)
        return drift

    def eval_sde_drift_forward(self, xt, t):
        """
        - x: (B,D)
        - t: (B,1)
        --> (B,D)
        """
        B, D = xt.shape
        assert t.shape == (B, 1)
        t = t.squeeze(-1)
        xt = xt.view(B, 1, 1, D).expand(-1, -1, B, -1)
        return self.drift(t, xt, 'f')[torch.arange(B), 0, torch.arange(B)]

    def eval_sde_drift_backward(self, xt, t):
        """
        - x: (B,D)
        - t: (B,1)
        --> (B,D)
        """
        B, D = xt.shape
        assert t.shape == (B, 1)
        t = t.squeeze(-1)
        xt = xt.view(B, 1, 1, D).expand(-1, -1, B, -1)
        return self.drift(t, xt, 'b')[torch.arange(B), 0, torch.arange(B)]


class QuadraticCondMean(torch.nn.Module):
    def __init__(self, t_final, sigma, t_sample, mean_t_sample, x0, x1):
        super().__init__()
        self.t_final = t_final
        self.sigma = sigma
        self.t_sample = t_sample
        self.mean_t_sample = mean_t_sample
        self.x0 = x0
        self.x1 = x1

    def forward(self, t):
        """
        - t: (T,)
        --> (B,T,D)
        """
        B, D = self.x0.shape
        T = t.shape[0]

        t = t.view(1, T, 1).expand(B, -1, -1)  # (B,T,1)
        x0 = self.x0.view(B, 1, D).expand(-1, T, -1)  # (B,T,D)
        x1 = self.x1.view(B, 1, D).expand(-1, T, -1)  # (B,T,D)
        mean_t_sample = self.mean_t_sample.view(B, 1, D).expand(-1, T, -1)  # (B,T,D)
        mask = t <= self.t_sample  # (B,T,1)

        # t_plus: t > t_sample
        mean_t_plus = (t - self.t_sample) * x1 / (self.t_final - self.t_sample)
        mean_t_plus += (self.t_final - t) * mean_t_sample / (self.t_final - self.t_sample)

        # t_minus: t <= t_sample
        mean_t_minus = (self.t_sample - t) * x0 / self.t_sample + t * mean_t_sample / self.t_sample

        return mean_t_minus * mask + mean_t_plus * (~mask)


class QuadraticCondStd(torch.nn.Module):
    def __init__(self, t_final, sigma, t_sample, var_t_sample):
        super().__init__()
        self.t_final = t_final
        self.sigma = sigma
        self.t_sample = t_sample
        self.var_t_sample = var_t_sample

    def forward(self, t):
        """
        - t: (T,) --> (T,)
        """
        mask = t <= self.t_sample

        # t_plus: t > t_sample
        var_t_plus = self.sigma ** 2 * (self.t_final - t) * (t - self.t_sample) / (self.t_final - self.t_sample)
        var_t_plus += self.var_t_sample * (self.t_final - t) ** 2 / (self.t_final - self.t_sample) ** 2

        # t_minus: t <= t_sample
        var_t_minus = self.sigma ** 2 * t * (self.t_sample - t) / self.t_sample
        var_t_minus += self.var_t_sample * t ** 2 / self.t_sample ** 2

        var = var_t_minus * mask + var_t_plus * (~mask)
        return var.sqrt()
