import torch
import math
import numpy as np
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from .data.utils import Gaussian, GaussianMixture

# Inspired by https://github.com/facebookresearch/generalized-schrodinger-bridge-matching/blob/main/gsbm/state_cost.py

SPLINE_SAMPLER = 'spline'


# ------------------------------ Zero State Cost ---------------------------------------
class ZeroStateCost(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        """
        xt: (*, T, D)
        t: (T,)
        ===
        cost: (*, T)
        """
        (T, D) = xt.shape[-2:]
        assert t.shape == (T,) and D == 2
        V = torch.zeros(xt.shape[:-1], device=xt.device)
        return V


# ------------------------------ Quadratic State Cost (discrete time) ---------------------------------------

class QuadraticStateCost(torch.nn.Module):
    def __init__(self, dim, t_final, cost_std, y_times, device, y_cfg, attr=1.0, ent=0., cgst=0.,
                 num_s_per_t=1):
        super().__init__()
        """Mean square attraction cost given prior samples.
        
        - attr: float. Reweighting of the attraction cost.
        - ent: float. Reweighting of the entropy cost.
        - cgst: float. Reweighting of the congestion cost.
        By default: combined with Gaussian/GMM samples."""

        self.attr = attr
        self.ent = ent
        self.cgst = cgst

        self.dim = dim
        self.t_final = t_final
        self.num_s_per_t = num_s_per_t
        self.cost_std = cost_std

        self.device = device

        self.K = len(y_times)  # nb of cost times
        self.y_times = torch.tensor(y_times).float().to(self.device)  # fixed cost times -> (K,)
        self.y_list = []  # list of y samples per cost time -> to be filled on cpu...

        # building Gaussian/GMM samples: DEFAULT setting
        assert y_cfg['setting'] == 'default', 'The quadratic cost only works with Gaussian samples.'
        self.build_gaussian_samples(y_cfg['y_types'], y_cfg['y_centers'], y_cfg['y_vars'],
                                    y_cfg['y_nbs'], y_cfg['seed'])

        # saving useful quantities on device
        self.mean_y, self.mean_sq_norm_y = self.get_mean_y_and_mean_sq_norm_y()

    def build_gaussian_samples(self, y_types, y_centers, y_vars, y_nbs, seed):
        """
        - y_types: list of size K -> types of distributions : 'gaussian' or 'gmm'
        - y_centers: list of size K -> centers of Gaussian/GMM distributions
        - y_vars: list of size K -> vars of Gaussian/GMM distributions
        - y_nbs: list of size K -> nbs of samples
        - seed
        """
        assert self.K == len(y_nbs) == len(y_centers) == len(y_vars) == len(y_types)
        for i in range(self.K):
            assert y_types[i] in ['gaussian', 'gmm']
            assert 0 < self.y_times[i] < self.t_final, 'Cost times are not correctly defined.'
            distr = Gaussian if y_types[i] == 'gaussian' else GaussianMixture
            generator = torch.Generator()
            generator.manual_seed(seed + i)
            p = distr(y_centers[i], y_vars[i], device='cpu', generator=generator)
            y = p(y_nbs[i])
            assert y.shape[1] == self.dim, 'Prior samples are expected to be in the same space as x.'
            self.y_list.append(y)

    def get_mean_y_and_mean_sq_norm_y(self):
        """
        - mean_y: (K,dim) -> means of the samples per cost time
        - mean_sq_norm_y : (K,) -> means of the square norm of the samples per cost time
        """
        mean_y = torch.zeros((self.K, self.dim), device=self.device)
        mean_sq_norm_y = torch.zeros((self.K,), device=self.device)
        for i in range(self.K):
            mean_y[i] = self.y_list[i].mean(dim=0).to(self.device)
            mean_sq_norm_y[i] = (self.y_list[i] ** 2).sum(dim=-1).mean().to(self.device)
        return mean_y, mean_sq_norm_y

    def attraction_cost(self, xt, t):
        """ Vectorized version of the quadratic state cost function.
        - xt: (*, T, D)
        - t: (T,):   -> cost time indexes (between 0 and K-1)

        ---> (*, T) """
        cost = 0.5 * (xt ** 2).sum(dim=-1) / self.cost_std ** 2  # (*, T)
        cost += 0.5 * self.mean_sq_norm_y[t] / self.cost_std ** 2  # (T,)
        cost -= (xt * self.mean_y[t]).sum(dim=-1) / self.cost_std ** 2  # (*, T)
        return cost

    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        """
        xt: (*, T, D)
        t: (T,)
        ===
        cost: (*, T)
        """
        (T, D) = xt.shape[-2:]
        assert t.shape == (T,)
        assert self.attr > 0

        V = self.attr * self.attraction_cost(xt, t)

        cost_times = self.y_times[t]  # (T,)

        if imf_train:
            # used in Markovian projection training
            if self.ent > 0:
                V = V + self.ent * batch_entropy_cost(xt, cost_times, cond_sampler, self.num_s_per_t)
            elif self.cgst > 0:
                V = V + self.cgst * batch_congestion_cost(xt, cost_times, cond_sampler, self.num_s_per_t)
        else:
            # used in KL loss evaluation or conditional sampler fitting
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, cost_times, cond_sampler)
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt)

        assert V.shape == xt.shape[:-1]
        return V


# ------------------------------ Navigation State Cost (continuous time) ---------------------------------------

class CrowdNavStateCost(torch.nn.Module):
    def __init__(self, cost_name, obs=1500., ent=0., cgst=0, num_s_per_t=1):
        """State cost for navigation.

        - obs: float. Reweighting of the obstacle cost.
        - ent: float. Reweighting of the entropy cost.
        - cgst: float. Reweighting of the congestion cost."""
        super().__init__()

        self.obs = obs
        self.ent = ent
        self.cgst = cgst
        self.obstacle_cost = build_obstacle_cost(cost_name)
        self.num_s_per_t = num_s_per_t

    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        """
        xt: (*, T, D)
        t: (T,)
        ===
        cost: (*, T)
        """
        (T, D) = xt.shape[-2:]
        assert t.shape == (T,) and D == 2
        assert self.obs > 0

        V = self.obs * self.obstacle_cost(xt)

        if imf_train:
            # used in Markovian projection training
            if self.ent > 0:
                V = V + self.ent * batch_entropy_cost(xt, t, cond_sampler, self.num_s_per_t)
            elif self.cgst > 0:
                V = V + self.cgst * batch_congestion_cost(xt, t, cond_sampler, self.num_s_per_t)
        else:
            # used in KL loss evaluation or conditional sampler fitting
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, t, cond_sampler)
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt)

        assert V.shape == xt.shape[:-1]
        return V


# OBSTACLE cost functions

def build_obstacle_cost(name):
    return {
        "gmm": obstacle_cost_gmm,
        "stunnel": obstacle_cost_stunnel_mog,  # "stunnel": obstacle_cost_stunnel,
        "vneck": obstacle_cost_vneck,
        "drunken_spider": obstacle_cost_drunken_spider,
    }.get(name)


def obstacle_cfg_drunken_spider():
    xys = [[-7, 0.5], [-7, -7.5]]
    widths = [14, 14]
    heights = [7, 7]
    return xys, widths, heights


def obstacle_cost_drunken_spider(xt):
    """
    xt: (*, 2) -> (*,)
    """
    assert xt.shape[-1] == 2

    x, y = xt[..., 0], xt[..., 1]

    def cost_fn(xy, width, height):
        xbound = xy[0], xy[0] + width
        ybound = xy[1], xy[1] + height

        a = -5 * (x - xbound[0]) * (x - xbound[1])
        b = -5 * (y - ybound[0]) * (y - ybound[1])

        cost = F.softplus(a, beta=20, threshold=1) * F.softplus(b, beta=20, threshold=1)
        assert cost.shape == xt.shape[:-1]
        return cost

    return sum(
        cost_fn(xy, width, height)
        for xy, width, height in zip(*obstacle_cfg_drunken_spider())
    )


def obstacle_cfg_gmm():
    centers = [[6, 6], [6, -6], [-6, -6]]
    radius = 1.5
    return centers, radius


def obstacle_cfg_stunnel():
    a, b, c = 20, 1, 90
    centers = [[5, 6], [-5, -6]]
    return a, b, c, centers


def obstacle_cfg_vneck():
    c_sq = 0.36
    coef = 5
    return c_sq, coef


def obstacle_cost_gmm(xt):
    Bs, D = xt.shape[:-1], xt.shape[-1]
    assert D == 2
    xt = xt.reshape(-1, xt.shape[-1])

    batch_xt = xt.shape[0]

    centers, radius = obstacle_cfg_gmm()

    obs1 = torch.tensor(centers[0]).repeat((batch_xt, 1)).to(xt.device)
    obs2 = torch.tensor(centers[1]).repeat((batch_xt, 1)).to(xt.device)
    obs3 = torch.tensor(centers[2]).repeat((batch_xt, 1)).to(xt.device)

    dist1 = torch.norm(xt - obs1, dim=-1)
    dist2 = torch.norm(xt - obs2, dim=-1)
    dist3 = torch.norm(xt - obs3, dim=-1)

    cost1 = F.softplus(100 * (radius - dist1), beta=1, threshold=20)
    cost2 = F.softplus(100 * (radius - dist2), beta=1, threshold=20)
    cost3 = F.softplus(100 * (radius - dist3), beta=1, threshold=20)
    return (cost1 + cost2 + cost3).reshape(*Bs)


def obstacle_cost_stunnel(xt, beta=1.0, threshold=20.):
    """
    xt: (*, 2) -> (*,)
    """

    a, b, c, centers = obstacle_cfg_stunnel()

    Bs, D = xt.shape[:-1], xt.shape[-1]
    assert D == 2

    _xt = xt.reshape(-1, D)
    x, y = _xt[:, 0], _xt[:, 1]

    d = a * (x - centers[0][0]) ** 2 + b * (y - centers[0][1]) ** 2
    # c1 = 1500 * (d < c)
    c1 = F.softplus(c - d, beta=beta, threshold=threshold)

    d = a * (x - centers[1][0]) ** 2 + b * (y - centers[1][1]) ** 2
    # c2 = 1500 * (d < c)
    c2 = F.softplus(c - d, beta=beta, threshold=threshold)

    cost = (c1 + c2).reshape(*Bs)
    return cost


def obstacle_cost_stunnel_mog(xt, mult_const=1000., scale_x=2.0, scale_y=8.0):
    """
    xt: (*, 2) -> (*,)

    Obstacle function that replaces the original stunnel cost.
    """
    shape_batch, D = xt.shape[:-1], xt.shape[-1]
    assert D == 2

    minus_ones_tuple = (-1,) * len(shape_batch)
    xt = xt.unsqueeze(-2).expand(*minus_ones_tuple, 2, -1)

    _, _, _, centers = obstacle_cfg_stunnel()
    centers = torch.tensor(centers).float().to(xt.device)  # (2,D)
    scale = torch.tensor([scale_x, scale_y]).float().unsqueeze(0).expand(2, -1).to(xt.device)  # (2,D)

    normals = Normal(centers, scale, )
    indep_normals = Independent(normals, 1)

    log_probs = indep_normals.log_prob(xt)  # (*, 2)
    log_prob_mixture = torch.logsumexp(log_probs, dim=-1)
    assert log_prob_mixture.shape == shape_batch

    return mult_const * log_prob_mixture.exp()


def obstacle_cost_vneck(xt):
    """
    xt: (*, 2) -> (*,)
    """
    assert xt.shape[-1] == 2

    c_sq, coef = obstacle_cfg_vneck()

    xt_sq = torch.square(xt)
    d = coef * xt_sq[..., 0] - xt_sq[..., 1]

    return F.softplus(-c_sq - d, beta=1, threshold=20)
    # return 15000 * (d < -c_sq)


# INTERACTION cost functions: BATCHED versions (Markovian projection)

def batch_entropy_cost(xt, t, 
cond_sampler, S, stabilize=True):
    """
    Args:
    - xt: (B*S, D)
    - t: (B*S,) -> each xt[i] corresponds to time t[i]
    - cond_sampler : conditional sampler object build upon the B pairs (x0,x1) that gave the xt

    Returns:
    - entropy cost : log pt(xt)  (B*S,) ("we aim to maximize the entropy")

    For each time t, the marginal density pt is approximated by the empirical mixture of the bridges
    given by cond_sampler (ie, the B pairs (x0,x1)) at time t: this amounts to a balanced mixture of
    B Gaussian distributions.

    Note: this is only supported for spline-like conditional sampler
    """
    BS, D = xt.shape
    B = BS // S

    mean_t = cond_sampler.mean(t).detach()
    gamma_t = cond_sampler.gamma(t).detach()

    assert mean_t.shape == (B, BS, D)
    assert gamma_t.shape == (B, BS, 1)

    # build independent B*BS Gaussians
    normals = Normal(mean_t, gamma_t * torch.ones((B, BS, D), device=cond_sampler.device), )
    indep_normals = Independent(normals, 1)

    # evaluate log-prob of all samples at each timestep
    xxt = xt.unsqueeze(0).expand(B, -1, -1)
    assert xxt.shape == (B, BS, D)

    log_pt_01 = indep_normals.log_prob(xxt)
    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - math.log(B), dim=0)  # shape: (B,)
    else:
        pt = log_pt_01.exp().mean(dim=0)
        log_pt = pt.log()

    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (BS,)
    return log_pt


def batch_congestion_cost(xt, t, cond_sampler, S):
    """
    Args:
    - xt: (B*S, D)
    - t: (B*S,) -> each xt[i] corresponds to time t[i]
    - cond_sampler : conditional sampler object build upon the B pairs (x0,x1) that gave the xt

    Returns:
    - congestion cost : E_pt[2/(|xt-y|^2+1)]  (B,) ("we aim to maximize the dispersion")

    Note:
        - as in GSBM, the expectation is approximated via MC with only one sample
        (it could be improved by taking more MC samples)
    """

    BS, D = xt.shape
    B = BS // S

    samples = cond_sampler.sample_xt(t, S).detach()
    assert samples.shape == (B, S, BS, D)

    indexes = torch.randperm(BS)
    yt = samples.reshape(BS, BS, D)[indexes, torch.arange(BS)]
    assert yt.shape == (BS, D)

    dd = xt - yt
    dist = torch.sum(dd * dd, dim=-1)
    congestion = (2.0 / (dist + 1.0))
    assert congestion.shape == (BS,)
    return congestion


# INTERACTION cost functions: GENERAL versions (Reciprocal projection & evaluation)
def entropy_cost(xt, t, cond_sampler, std=0.2, stabilize=True):
    """
    xt: (B, N, T, D), t: (T,) --> (B, N, T)
    """
    if cond_sampler is not None:
        # Reciprocal projection with Gaussian spline
        return spline_entropy_cost(xt, t, cond_sampler, stabilize)
    else:
        # KL loss evaluation : we do not have a conditional sampler object
        return est_entropy_cost(xt, std, stabilize)


def spline_entropy_cost(xt, t, spline_sampler, stabilize=True):
    """
    Args:
    - xt: (B, N, T, D)
    - t: (T,)
    - spline_sampler : conditional sampler object build upon the B pairs (x0,x1) that gave the xt

    Returns:
    - entropy cost : log pt(xt)  (B, N, T) ("we aim to maximize the entropy")

    For each time t, the marginal density pt is approximated by the empirical mixture of the bridges
    given by cond_sampler (ie, the B pairs (x0,x1)) at time t: this amounts to a balanced mixture of
    B Gaussian distributions.
    """
    B, N, T, D = xt.shape
    assert t.shape == (T,)

    # build B*T indep Gaussians
    mean_t = spline_sampler.mean(t).detach()
    gamma_t = spline_sampler.gamma(t).detach()
    assert mean_t.shape == (B, T, D)
    assert gamma_t.shape == (B, T, 1)

    normals = Normal(
        mean_t.reshape(B * T, D),
        gamma_t.reshape(B * T, 1) * torch.ones(B * T, D, device=spline_sampler.device),
    )
    indep_normals = Independent(normals, 1)

    # evaluate log-prob of all `B*N` samples at each timestep w.r.t. `B` Gaussians
    xxt = xt.unsqueeze(2).expand(-1, -1, B, -1, -1)
    assert xxt.shape == (B, N, B, T, D)

    log_pt_01 = indep_normals.log_prob(xxt.reshape(B * N, B * T, D)).reshape(B * N, B, T)
    # B*N : all xt, B : nb of couplings, T: nb of timesteps

    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - math.log(B), dim=1).reshape(B, N, T)
    else:
        pt = log_pt_01.exp().mean(dim=1)  # (B*N, T)
        log_pt = pt.log().reshape(B, N, T)

    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (B, N, T)
    return log_pt


def est_entropy_cost(xt, std=0.2, stabilize=True):
    """
    Args:
    - xt: (B, N, T, D)
    - t: (T,)

    Returns:
    - entropy cost : log pt(xt)  (B, N, T) ("we aim to maximize the entropy")

    For each time t, the marginal density pt is approximated by the balanced mixture of N*B Gaussian conditional
    distributions with centers given by xt[b,n,t], with varying b and n, and fixed std (kernel approximation).

    Note: the use of std may be dependent to the problem.
    """
    B, N, T, D = xt.shape
    xt_ = xt.reshape(B * N, T, D)

    # build B*N*T indep Gaussians with given std / bandwidth
    normals = Normal(
        xt.reshape(B * N * T, D),
        std * torch.ones(B * N * T, D).to(xt),
    )
    indep_normals = Independent(normals, 1)

    # evaluate log-prob of all `B*N` samples at each timestamp w.r.t. `B*N` Gaussians
    xxt = xt_.unsqueeze(1).expand(-1, B * N, -1, -1)
    assert xxt.shape == (B * N, B * N, T, D)

    log_pt_01 = indep_normals.log_prob(xxt.reshape(B * N, B * N * T, D)).reshape(B * N, B * N, T)
    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - math.log(B * N), dim=1).reshape(B, N, T)  # (B, N, T)
    else:
        pt = log_pt_01.exp().mean(dim=1)  # (B, N, T)
        log_pt = pt.log()
    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (B, N, T)
    return log_pt


def congestion_cost(xt):
    """
    Args:
    - xt: (B, N, T, D)
    - t: (T,)

    Returns:
    - congestion cost : E_pt[2/(|xt-y|^2+1)]  (B,N) ("we aim to maximize the dispersion")

    Note:
        - as in GSBM, the expectation is approximated via MC with only one sample
    """
    T, D = xt.shape[-2:]

    yt = xt.reshape(-1, T, D)
    yt = yt[torch.randperm(yt.shape[0])].reshape_as(xt)

    dd = xt - yt
    dist = torch.sum(dd * dd, dim=-1)
    congestion = 2.0 / (dist + 1.0)
    assert congestion.shape == xt.shape[:-1]
    return congestion


class KLStateCost(torch.nn.Module):
    """
    Discrete-time snapshot potential based on

        U_k(x) = -log mu_k(x),

    where
        mu_k(x) = (1 / M_k) sum_m N(x ; y_m^(k), sigma^2 I).

    This is the explicit KL divergence part of KL(p_t || mu_k).
    The full Gaussian normalizing constant is included if include_constants=True.
    """

    def __init__(
        self,
        dim,
        t_final,
        kernel_std,
        y_times,
        device,
        data_path=None,
        obs_list=None,
        attr=1.0,
        ent=0.0,
        cgst=0.0,
        num_s_per_t=1,
        max_points_per_time=None,
        obs_chunk_size=1024,
        seed=0,
        include_constants=True,
    ):
        super().__init__()

        self.dim = dim
        self.t_final = t_final
        self.device = device

        self.attr = attr
        self.ent = ent
        self.cgst = cgst
        self.num_s_per_t = num_s_per_t

        self.kernel_std = float(kernel_std)
        self.sigma2 = self.kernel_std ** 2
        self.obs_chunk_size = int(obs_chunk_size)
        self.include_constants = bool(include_constants)

        self.K = len(y_times)
        self.y_times = torch.tensor(y_times, dtype=torch.float32, device=device)

        if obs_list is None and data_path is None:
            raise ValueError("Provide either obs_list or data_path.")

        rng = np.random.default_rng(seed)
        self.y_list = []

        payload = None
        if obs_list is None:
            payload = np.load(data_path, allow_pickle=False)
            if y_times is None:
                if "y_times" not in payload:
                    raise ValueError("y_times is None and not found in npz.")
                y_times = payload["y_times"].tolist()

        self.K = len(y_times)
        self.y_times = torch.tensor(y_times, dtype=torch.float32, device=device)

        if obs_list is not None:
            assert len(obs_list) == self.K, "obs_list must have length K."
            raw_list = obs_list
        else:
            obs_days = payload["obs_days"].tolist()
            assert len(obs_days) == self.K, "Mismatch between y_times and obs_days."
            raw_list = [payload[f"obs_x_day_{day}"] for day in obs_days]


        for y in raw_list:
            if isinstance(y, torch.Tensor):
                y_np = y.detach().cpu().numpy().astype(np.float32)
            else:
                y_np = np.asarray(y, dtype=np.float32)

            assert y_np.ndim == 2 and y_np.shape[1] == self.dim, \
                "Each snapshot must have shape (M_k, dim)."

            if max_points_per_time is not None and y_np.shape[0] > max_points_per_time:
                idx = rng.choice(y_np.shape[0], size=max_points_per_time, replace=False)
                y_np = y_np[idx]

            self.y_list.append(torch.from_numpy(y_np).to(device))

        self.gaussian_const = 0.5 * self.dim * math.log(2.0 * math.pi * self.sigma2)

    def _sqdist(self, x, y):
        return torch.cdist(x, y).pow(2)

    def _neg_log_mu(self, x, y):
        """
        x: (N, D)
        y: (M, D)
        returns: (N,)
        """
        assert x.ndim == 2 and y.ndim == 2
        M = y.shape[0]

        running = None
        for y_chunk in y.split(self.obs_chunk_size, dim=0):
            logits = -self._sqdist(x, y_chunk) / (2.0 * self.sigma2)   # (N, m)
            chunk_lse = torch.logsumexp(logits, dim=1)                 # (N,)
            running = chunk_lse if running is None else torch.logaddexp(running, chunk_lse)

        out = math.log(M) - running
        if self.include_constants:
            out = out + self.gaussian_const

        return out

    def attraction_cost(self, xt, t):
        """
        Training case:
            xt: (N, D)
            t:  (N,)
            returns: (N,)

        Eval / spline-fitting case:
            xt: (..., T, D)
            t:  (T,)
            returns: (..., T)
        """
        if xt.ndim == 2:
            t = t.reshape(-1).long().to(xt.device)
            assert xt.shape[0] == t.shape[0]

            out = torch.zeros(xt.shape[0], device=xt.device, dtype=xt.dtype)
            active_times = torch.unique(t).detach().cpu().tolist()

            for k in active_times:
                idx = (t == int(k))
                out[idx] = self._neg_log_mu(xt[idx], self.y_list[int(k)])

            return out

        T, D = xt.shape[-2:]
        assert D == self.dim
        assert t.shape == (T,)

        t = t.long().to(xt.device)
        out = torch.zeros(xt.shape[:-1], device=xt.device, dtype=xt.dtype)

        for j in range(T):
            xj = xt[..., j, :].reshape(-1, self.dim)
            out[..., j] = self._neg_log_mu(
                xj,
                self.y_list[int(t[j].item())],
            ).reshape(xt.shape[:-2])

        return out

    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        V = self.attr * self.attraction_cost(xt, t)

        cost_times = self.y_times[t.long().to(self.y_times.device)]

        if imf_train:
            if self.ent > 0:
                V = V + self.ent * batch_entropy_cost(
                    xt, cost_times, cond_sampler, self.num_s_per_t
                )
            elif self.cgst > 0:
                V = V + self.cgst * batch_congestion_cost(
                    xt, cost_times, cond_sampler, self.num_s_per_t
                )
        else:
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, cost_times, cond_sampler)
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt)

        return V

