"""Copyright (c) Meta Platforms, Inc. and affiliates."""

import copy
import numpy as np
import torch
from tqdm import trange

from .interp1d import *


def own_softplus(x, beta=1.0, threshold=20.0):
    """Re-implementation of Softplus for device compatibility."""
    mask = beta * x <= threshold
    return (1 / beta) * torch.log1p(torch.exp(beta * x)) * mask + x * (~mask)


class EndPointSpline(torch.nn.Module):
    def __init__(self, t, xt, spline_type="linear"):
        """
        t: (T,)
        xt: (B, T, D)
        """
        super(EndPointSpline, self).__init__()
        B, T, D = xt.shape
        assert t.shape == (T,) and T > 2, "Need at least 3 points"
        assert t.device == xt.device

        t = t.detach().clone()
        xt = xt.permute(1, 0, 2).detach().clone()

        # fix
        self.B = B  # number of (x0,x1) pairs
        self.T = T  # number controlled points / time steps
        self.D = D  # dimension
        self.spline_type = spline_type

        self.register_buffer("t", t)
        self.register_buffer("t_epd", t.view(-1, 1).expand(-1, B))
        self.register_buffer("x0", xt[0].view(1, B, D))
        self.register_buffer("x1", xt[-1].view(1, B, D))
        self.register_parameter("knots", torch.nn.Parameter(xt[1:-1]))

    @property
    def device(self):
        return self.parameters().__next__().device

    @property
    def xt(self):  # (B, T, D)
        return torch.cat([self.x0, self.knots, self.x1], dim=0).permute(1, 0, 2)

    def interp(self, query_t):
        """
        query_t: (S,) --> yt: (B, S, D)
        """

        (S,) = query_t.shape
        query_t = query_t.view(-1, 1).expand(-1, self.B)
        assert query_t.shape == (S, self.B)

        mask = None
        xt = torch.cat([self.x0, self.knots, self.x1], dim=0)  # (T, B, D)
        if self.spline_type == "linear":
            # print(self.t_epd.shape, self.t_epd.device)
            yt = linear_interp1d(self.t_epd, xt, mask, query_t)
        elif self.spline_type == "cubic":
            yt = cubic_interp1d(self.t_epd, xt, mask, query_t)
        yt = yt.permute(1, 0, 2)
        assert yt.shape == (self.B, S, self.D), yt.shape
        return yt

    def forward(self, t):
        """
        t: (S,) --> yt: (B, S, D)
        """
        return self.interp(t)


class StdSpline(EndPointSpline):
    def __init__(self, t, xt, sigma, t_final, spline_type="linear", device='cpu'):
        """
        t: (T,)
        xt: (B, T, 1)
        """
        super(StdSpline, self).__init__(t, xt, spline_type=spline_type)
        assert self.D == 1
        self.sigma = sigma
        self.t_final = t_final
        self.softplus = torch.nn.Softplus().to(device)
        # self.softplus = own_softplus

    def forward(self, t):
        """
        t: (S,) --> yt: (B, S, 1)
        """
        base = self.sigma * (t * (self.t_final - t) / self.t_final).sqrt()
        xt = self.interp(t)
        return base.view(1, -1, 1) * self.softplus(xt) / self.softplus(torch.zeros_like(xt))


################################################################################################


class EndPointGaussianPath(torch.nn.Module):
    def __init__(self, t, xt, s, ys, sigma, t_final, basedrift, device='cpu'):
        super(EndPointGaussianPath, self).__init__()

        (B, T, D), (S,) = xt.shape, s.shape
        assert t.shape == (T,) and ys.shape == (B, S, 1)

        self.B = B  # number of (x0,x1) pairs
        self.T = T  # number controlled points for mean spline (includes boundaries)
        self.S = S  # number controlled points for std spline (includes boundaries)
        self.D = D  # dimension

        self.sigma = sigma
        self.t_final = t_final
        self.mean = EndPointSpline(t.to(device), xt.to(device))
        self.gamma = StdSpline(s.to(device), ys.to(device), sigma, t_final, device=device)
        self.basedrift = basedrift

    @property
    def device(self):
        return self.parameters().__next__().device

    @property
    def mean_ctl_pts(self):
        return self.mean.xt.detach().cpu()

    @property
    def std_ctl_pts(self):
        return self.gamma(self.gamma.t).detach().cpu()

    def sample_xt(self, t, N):
        """
        N: number of xt for each (x0,x1)
        t: (T,) --> xt: (B, N, T, D)
        """

        mean_t = self.mean(t)  # (B, T, D)
        B, T, D = mean_t.shape

        assert t.shape == (T,)
        std_t = self.gamma(t).view(B, 1, T, 1)  # (B, 1, T, 1)

        noise = torch.randn(B, N, T, D, device=t.device)  # (B, N, T, D)

        xt = mean_t.unsqueeze(1) + std_t * noise
        assert xt.shape == noise.shape
        return xt

    def sample_sde(self, t, zt, s, dt, fb=''):
        """
        t: (B,)
        zt: (B, dim)
        s: (B,S) -> multiple arrival times per each (t,z_t), can have the same value as t

        Sample in the direction fb from time t to s, starting from zt, with uniform step size given by dt.
        --> zs: (B, S, dim)
        """
        assert fb in ['f', 'b']
        # Use Euler method to sample from the learned flow
        with torch.no_grad():
            b, dim = zt.shape
            b_s, S = s.shape
            assert t.shape == (b,) and b_s == b

            t = t.unsqueeze(1).expand(-1, S).reshape(b * S)  # (b*S,)
            s = s.reshape(b * S)  # (b*S,)
            all_N = ((t - s).abs() / dt + 1).to(torch.int)
            max_N = all_N.max().item()

            z = zt.clone()
            z = z.unsqueeze(1).expand(-1, S, -1)  # (b,S,dim)
            if fb == 'f':
                tstart = t.clone()
                tend = s.clone()
            else:
                tstart = (self.t_final - t).clone()
                tend = (self.t_final - s).clone()
            t_curr = tstart.clone()  # (b*S,)
            for i in range(max_N):
                mask = t_curr + dt < tend
                actual_dt = dt * mask + (tend - t_curr) * (~ mask)
                actual_dt = actual_dt.view(b, S, 1)  # (b,S,1)
                # case 1: true and t_curr < tend -> move from dt
                # case 2: false and t_curr < tend -> move from the diff
                # case 3: false and t_curr=tend -> do not move
                # z_batch = z.view(b, 1, 1, dim).expand(-1, -1, b, -1)
                z_batch = z.unsqueeze(1).expand(-1, b, -1, dim).reshape(b, 1, b * S, dim)
                # z_batch of shape (b,1,b*S,dim)
                t_eval = self.t_final - t_curr if fb == 'b' else t_curr
                pred = self.drift(t_eval, z_batch, fb).detach()
                # pred of shape (b,1,b*S,dim)
                pred = pred.expand(-1, S, -1, -1).reshape(b * S, b * S, dim)
                # pred = pred[torch.arange(b), 0, torch.arange(b)]
                pred = pred[torch.arange(b * S), torch.arange(b * S)].reshape(b, S, dim)
                # pred of shape (b,S,dim)
                z = z + pred * actual_dt
                z += self.sigma * torch.randn_like(z, device=t.device) * torch.sqrt(actual_dt)
                # no move if tend is reached
                t_curr = torch.minimum(tend, t_curr + dt)
            assert z.shape == (b, S, dim)
            return z

    def ft(self, t, xt, fb):
        """
        Base drift in the direction fb evaluated at (t,xt).

        t: (T,)
        xt: (B, N, T, D)
        fb: 'f' or 'b'
        ===
        ft: (B, N, T, D)
        """
        B, N, T, D = xt.shape
        assert t.shape == (T,)

        x0 = self.mean.x0.view(B, 1, 1, D)
        x1 = self.mean.x1.view(B, 1, 1, D)

        t = t.view(1, 1, T, 1)

        ft = self.basedrift(xt, t, fb, x0, x1, self.sigma, self.t_final)
        return ft

    def drift(self, t, xt, fb):
        """
        Drift of stochastic interpolants in the direction fb evaluated at (t,xt).

        t: (T,)
        xt: (B, N, T, D)
        fb: 'f' or 'b'
        ===
        drift: (B, N, T, D)
        """
        assert (t > 0).all() and (t < self.t_final).all()

        B, N, T, D = xt.shape
        assert t.shape == (T,)

        mean, dmean = torch.autograd.functional.jvp(
            self.mean, t, torch.ones_like(t), create_graph=self.training
        )
        assert mean.shape == dmean.shape == (B, T, D)

        dmean = dmean.view(B, 1, T, D)
        mean = mean.view(B, 1, T, D)

        std, dstd = torch.autograd.functional.jvp(
            self.gamma, t, torch.ones_like(t), create_graph=self.training
        )
        assert std.shape == dstd.shape == (B, T, 1)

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

        assert drift.shape == xt.shape
        return drift

    def ut(self, t, xt, fb):
        """
        Additive control to estimate in the direction fb, evaluated at (t,xt).

        t: (T,)
        xt: (B, N, T, D)
        fb: 'f' or 'b'
        ===
        ut: (B, N, T, D)
        """
        ft = self.ft(t, xt, fb)
        drift = self.drift(t, xt, fb)
        assert drift.shape == ft.shape == xt.shape
        return drift - ft

    def forward(self, t, N, fb):
        """
        Samples xt and returns (xt, ut(t,xt)).

        t: (T,)
        fb: 'f' or 'b'
        ===
        xt: (B, N, T, D)
        ut: (B, N, T, D)
        """
        xt = self.sample_xt(t, N)

        B, N, T, D = xt.shape
        assert t.shape == (T,)

        ut = self.ut(t, xt, fb)
        assert ut.shape == xt.shape

        return xt, ut


################################################################################################

def build_loss_fn(gpath, sigma, V, scale_cost_by_sigma, discrete_setting=None):
    if discrete_setting is None:
        def loss_fn(t, xt, ut):
            B, N, T, D = xt.shape
            assert t.shape == (T,) and ut.shape == (B, N, T, D)

            scale_s = sigma ** 2 if scale_cost_by_sigma > 0 else 1.0
            cost_s = scale_s * V(xt, t, cond_sampler=gpath).view(B, N, T)
            cost_c = 0.5 * (ut ** 2).sum(dim=-1)
            assert cost_s.shape == cost_c.shape == (B, N, T)
            return (cost_s + cost_c).mean()
    else:
        def loss_fn(s, xs, ut):
            B, N, T, D = ut.shape
            assert s.shape == (V.K,) and xs.shape == (B, N, V.K, D)

            scale_s = sigma ** 2 if scale_cost_by_sigma > 0 else 1.0
            # all cost times are visited exactly once
            index_s = torch.arange(V.K)
            mask_s = torch.ones((V.K,), dtype=torch.bool).to(s.device)
            cost_s = scale_s * V(xs, index_s, mask=mask_s, cond_sampler=gpath).view(B, N, V.K).sum(dim=-1)
            cost_c = 0.5 * (ut ** 2).sum(dim=-1).mean(dim=-1)
            assert cost_s.shape == cost_c.shape == (B, N)
            return (cost_s + cost_c).mean()

    return loss_fn


def build_optim(gpath, ccfg):
    if ccfg.optim == "sgd":
        return torch.optim.SGD(
            [
                {"params": gpath.mean.parameters(), "lr": ccfg.lr_mean},
                {"params": gpath.gamma.parameters(), "lr": ccfg.lr_gamma},
            ],
            momentum=ccfg.momentum,
        )
    elif ccfg.optim == "adam":
        return torch.optim.Adam(
            [
                {"params": gpath.mean.parameters(), "lr": ccfg.lr_mean},
                {"params": gpath.gamma.parameters(), "lr": ccfg.lr_gamma},
            ],
        )
    else:
        raise ValueError(f"Unsupported Spline optimizer {ccfg.optim}!")


def fit(ccfg, gpath, fb, loss_fn, cost_name, discrete_cfg=None, first_it=False, eps=0.001, verbose=False):
    """
    V: xt: (*, T, D), t: (T,), gpath --> (*, T)
    """
    assert fb in ['f', 'b']

    results = {"name": cost_name}
    results["init_mean"] = gpath.mean_ctl_pts.cpu()
    results["init_gamma"] = gpath.std_ctl_pts.cpu()

    ### setup
    B, D, N, T, device = gpath.B, gpath.D, ccfg.N, ccfg.T, gpath.device
    optim = build_optim(gpath, ccfg)

    ### optimize spline
    gpath.train()
    num_steps = ccfg.nitr_first_it if first_it else ccfg.nitr
    losses = np.zeros(num_steps)
    bar = trange(num_steps) if verbose else range(num_steps)
    for itr in bar:
        optim.zero_grad()

        t = torch.linspace(2 * eps, gpath.t_final - 2 * eps, T, device=device)
        xt, ut = gpath(t, N, fb)
        assert xt.shape == ut.shape == (B, N, T, D)

        if discrete_cfg is not None:
            s = discrete_cfg['cost_times']
            K = discrete_cfg['num_cost_times']
            xs, _ = gpath(s, N, fb)
            assert xs.shape == (B, N, K, D)
            loss = loss_fn(s, xs, ut)
        else:
            loss = loss_fn(t, xt, ut)

        loss.backward()
        optim.step()
        losses[itr] = loss.cpu().item()
        if verbose:
            bar.set_description(f"spline loss={losses[itr]}")

    gpath.eval()

    results["final_mean"] = gpath.mean_ctl_pts.cpu()
    results["final_gamma"] = gpath.std_ctl_pts.cpu()
    results["gpath"] = copy.deepcopy(gpath).cpu()
    results["losses"] = losses

    return results
