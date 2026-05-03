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
        #assert self.attr > 0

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
        assert t.shape == (T,) # and D == 2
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
        "stunnel": obstacle_cost_stunnel_mog,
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


#def obstacle_cfg_gmm():
    #centers = [[6, 6], [6, -6], [-6, -6]]
    #radius = 1.5
    #return centers, radius

def obstacle_cfg_gmm(dim=2):
    base_centers = [[6., 6.], [6., -6.], [-6., -6.]]

    if dim == 2:
        centers = base_centers
    else:
        centers = [[cx] * (dim - 1) + [cy] for cx, cy in base_centers]

    return centers


#def obstacle_cfg_stunnel():
    #a, b, c = 20, 1, 90
    #centers = [[5, 6], [-5, -6]]
    #return a, b, c, centers

def obstacle_cfg_stunnel(dim=2):
    a, b, c = 20, 1, 90
    if dim == 2:
        centers = [[5., 6.], [-5., -6.]]  # old 2D behavior
    #elif dim==5:
        #centers=[[5,6,0,0,0], [-5,-6,0,0,0]]
    else:
        centers = [[5.]*(dim-1) + [6.] , [-5.]*(dim-1) + [-6.] ]

    return a, b, c, centers



def obstacle_cfg_vneck():
    c_sq = 0.36
    coef = 5
    return c_sq, coef


def obstacle_cost_gmm_old(xt):
    Bs, D = xt.shape[:-1], xt.shape[-1]
    #assert D == 2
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

def obstacle_cost_gmm( xt, mult_const=1000.0, scale_x=1.5,scale_y=1.5,   radius=1.5,width_mult=1.0, ):
    shape_batch, D = xt.shape[:-1], xt.shape[-1]

    centers = obstacle_cfg_gmm(D)
    centers = torch.as_tensor(centers, dtype=xt.dtype, device=xt.device)

    if D==2:
        amp = mult_const / (2.0 * math.pi * scale_x * scale_y)

        cost = xt.new_zeros(shape_batch)

        for center in centers:
            if D == 1:
                sq_dist = ((xt[..., 0] - center[0]) / scale_x).square()
            else:
                x_sq = xt.new_zeros(shape_batch)

                for d in range(D - 1):
                    diff_d = (xt[..., d] - center[d]) / scale_x
                    x_sq = x_sq + diff_d.square()

                x_rms_sq = x_sq / (D - 1)
                y_sq = ((xt[..., -1] - center[-1]) / scale_y).square()
                sq_dist = x_rms_sq + y_sq

            cost = cost + torch.exp(-0.5 * sq_dist)

        dim_scale = 2.0 * math.sqrt(D / 2.0)
        return dim_scale * amp * cost
    else:
        amp = mult_const / (2.0 * math.pi * scale_x * scale_y)

        sx = scale_x * width_mult
        sy = scale_y * width_mult

        cost = xt.new_zeros(shape_batch)

        for center in centers:
            diff = xt - center

            scaled_sq = (diff[..., :D - 1] / sx).square().sum(dim=-1)
            scaled_sq = scaled_sq + (diff[..., -1] / sy).square()

            # D=2 recovers old 2D scaled Euclidean distance.
            # D>2 uses RMS-normalized distance so repeated coordinates do not explode.
            sq_dist = (2.0 / D) * scaled_sq

            cost = cost + torch.exp(-0.5 * sq_dist)

        # Keep old D=2 amplitude convention.
        return 2.0 * amp * cost.reshape(*shape_batch)


def obstacle_cost_stunnel(xt, beta=1.0, threshold=20.):
    """
    xt: (*, 2) -> (*,)
    """

    a, b, c, centers = obstacle_cfg_stunnel()

    Bs, D = xt.shape[:-1], xt.shape[-1]
    #assert D == 2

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

def obstacle_cost_stunnel_mog(xt, mult_const=1000., scale_x=2.0, scale_y=8.0,width_mult=1.0, ):
    shape_batch, D = xt.shape[:-1], xt.shape[-1]

    _, _, _, centers = obstacle_cfg_stunnel(D)
    centers = torch.as_tensor(centers, dtype=xt.dtype, device=xt.device)

    if D==2:
        amp = mult_const / (2.0 * math.pi * scale_x * scale_y)

        cost = xt.new_zeros(shape_batch)

        for center in centers:
            if D == 1:
                x_rms_sq = ((xt[..., 0] - center[0]) / scale_x).square()
                sq_dist = x_rms_sq
            else:
                # Treat dimensions other than y=dim 1 as repeated x-like coordinates.
                # For D=2 this is exactly the old 2D cost.
                x_sq = xt.new_zeros(shape_batch)
                # final coordinate is the y-like coordinate
                for d in range(D - 1):
                    diff_d = (xt[..., d] - center[d]) / scale_x
                    x_sq = x_sq + diff_d.square()

                x_rms_sq = x_sq / (D - 1)
                y_sq = ((xt[..., -1] - center[-1]) / scale_y).square()

                sq_dist = x_rms_sq + y_sq

            cost = cost + torch.exp(-0.5 * sq_dist)

        dim_scale = math.sqrt(D / 2.0)
        return dim_scale * amp * cost
    else: 
        amp = mult_const / (2.0 * math.pi * scale_x * scale_y)

        sx = scale_x * width_mult
        sy = scale_y * width_mult

        cost = xt.new_zeros(shape_batch)

        for center in centers:
            diff = xt - center

            scaled_sq = (diff[..., :D - 1] / sx).square().sum(dim=-1)
            scaled_sq = scaled_sq + (diff[..., -1] / sy).square()

            # D=2 recovers old 2D scaled Euclidean distance.
            # D>2 uses RMS-normalized distance.
            sq_dist = (2.0 / D) * scaled_sq

            cost = cost + torch.exp(-0.5 * sq_dist)

        return amp * cost.reshape(*shape_batch)


def obstacle_cost_vneck(xt, mult_const=1.0, margin_scale=5.0, inside_scale=5.0, beta=5.0,):
    """
    xt: (*, D) -> (*,)

    High-D vneck:
    - coordinates 0, ..., D-2 are repeated x-like coordinates
    - final coordinate is the transverse / y-like coordinate
    - RMS x-like scaling so D=2 has the same geometry and high-D distances stay stable
    """
    shape_batch, D = xt.shape[:-1], xt.shape[-1]
    c_sq, coef = obstacle_cfg_vneck()

    if D==2:
        x_sq = xt[..., :D - 1].square().mean(dim=-1)
        transverse_sq = xt[..., -1].square()

        margin = transverse_sq - coef * x_sq - c_sq

        boundary_cost = torch.exp(-0.5 * (margin / margin_scale).square())

        positive_margin = F.softplus(margin, beta=beta, threshold=20)
        inside_cost = torch.expm1(positive_margin / inside_scale)

        dim_scale = math.sqrt(D - 1.0)
        return dim_scale * mult_const * (boundary_cost + inside_cost).reshape(*shape_batch)
    else: 
        opening_sq = xt[..., :D - 1].square().mean(dim=-1)
        transverse_sq = xt[..., -1].square()

        margin = transverse_sq - coef * opening_sq - c_sq

        boundary_cost = torch.exp(-0.5 * (margin / margin_scale).square())
        positive_margin = F.softplus(margin, beta=beta, threshold=20)
        inside_cost = torch.expm1(positive_margin / inside_scale)
        dim_scale= D-1.0

        return dim_scale * mult_const * (boundary_cost + inside_cost).reshape(*shape_batch)


# INTERACTION cost functions: BATCHED versions (Markovian projection)

def batch_entropy_cost_wrong(xt, t, 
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

def batch_entropy_cost(xt, t, cond_sampler, S, stabilize=True):
    """
    Entropy cost for Markovian projection training.

    Supports:
    - xt: (B*S, D), t: (B*S,)      for TSBM sampled cost times
    - xt: (B, D),   t: (B,)        for GSBM-style training
    - xt: (..., T, D), t: (T,)     if the same T times are shared across leading dims

    Returns shape xt.shape[:-1].
    """
    D = xt.shape[-1]
    out_shape = xt.shape[:-1]
    x_flat = xt.reshape(-1, D)

    if t.ndim == 1 and xt.ndim >= 3 and t.numel() == xt.shape[-2]:
        # xt is (..., T, D), t is (T,): repeat the T times for every leading sample.
        num_leading = x_flat.shape[0] // t.numel()
        t_flat = t.view(1, -1).expand(num_leading, -1).reshape(-1)
    else:
        t_flat = t.reshape(-1)

    if t_flat.numel() != x_flat.shape[0]:
        raise ValueError(
            f"batch_entropy_cost got incompatible shapes: "
            f"xt.shape={tuple(xt.shape)}, t.shape={tuple(t.shape)}. "
            f"After flattening: {x_flat.shape[0]} states but {t_flat.numel()} times."
        )

    mean_t = cond_sampler.mean(t_flat).detach()
    gamma_t = cond_sampler.gamma(t_flat).detach()

    B = mean_t.shape[0]
    M = x_flat.shape[0]

    if mean_t.shape != (B, M, D):
        raise ValueError(
            f"cond_sampler.mean(t) returned {tuple(mean_t.shape)}, expected {(B, M, D)}. "
            f"xt.shape={tuple(xt.shape)}, t.shape={tuple(t.shape)}."
        )
    if gamma_t.shape != (B, M, 1):
        raise ValueError(
            f"cond_sampler.gamma(t) returned {tuple(gamma_t.shape)}, expected {(B, M, 1)}. "
            f"xt.shape={tuple(xt.shape)}, t.shape={tuple(t.shape)}."
        )

    #normals = Normal(
        #mean_t,
        #gamma_t.expand(-1, -1, D),
    #)
    #indep_normals = Independent(normals, 1)

    #x_eval = x_flat.unsqueeze(0).expand(B, -1, -1)
    #log_pt_01 = indep_normals.log_prob(x_eval)

    #if stabilize:
        #log_pt = torch.logsumexp(log_pt_01 - math.log(B), dim=0)
    #else:
        #log_pt = log_pt_01.exp().mean(dim=0).log()
    log_pt = chunked_mixture_log_prob(x_flat.unsqueeze(0), mean_t, gamma_t, chunk_size=64,).squeeze(0)

    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (M,)

    return log_pt.reshape(out_shape)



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

def chunked_mixture_log_prob(x, mean, gamma, chunk_size=128):
    # x: (M, T, D)
    # mean: (B, T, D)
    # gamma: (B, T, 1)
    M, T, D = x.shape
    B = mean.shape[0]
    running = None
    log_2pi = math.log(2.0 * math.pi)

    for start in range(0, B, chunk_size):
        mean_c = mean[start:start + chunk_size]
        gamma_c = gamma[start:start + chunk_size].clamp_min(1e-12)

        diff = x.unsqueeze(1) - mean_c.unsqueeze(0)      # (M, C, T, D)
        sq = (diff.square() / gamma_c.unsqueeze(0).square()).sum(-1)
        log_det = D * torch.log(gamma_c.squeeze(-1)).unsqueeze(0)
        log_prob = -0.5 * (D * log_2pi + sq) - log_det  # (M, C, T)

        chunk_lse = torch.logsumexp(log_prob, dim=1)    # (M, T)
        running = chunk_lse if running is None else torch.logaddexp(running, chunk_lse)

    return running - math.log(B)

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

    #normals = Normal(
        #mean_t.reshape(B * T, D),
        #gamma_t.reshape(B * T, 1) * torch.ones(B * T, D, device=spline_sampler.device),
    #)
    #indep_normals = Independent(normals, 1)

    # evaluate log-prob of all `B*N` samples at each timestep w.r.t. `B` Gaussians
    #xxt = xt.unsqueeze(2).expand(-1, -1, B, -1, -1)
    #assert xxt.shape == (B, N, B, T, D)

    #log_pt_01 = indep_normals.log_prob(xxt.reshape(B * N, B * T, D)).reshape(B * N, B, T)
    # B*N : all xt, B : nb of couplings, T: nb of timesteps

    #if stabilize:
        #log_pt = torch.logsumexp(log_pt_01 - math.log(B), dim=1).reshape(B, N, T)
    #else:
        #pt = log_pt_01.exp().mean(dim=1)  # (B*N, T)
        #log_pt = pt.log().reshape(B, N, T)

    log_pt = chunked_mixture_log_prob( xt.reshape(B * N, T, D), mean_t, gamma_t, chunk_size=64,).reshape(B, N, T)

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
    Discrete KL snapshot cost.

    For snapshot k:
        mu_k(x) = (1/M_k) sum_m N(x; y_m^(k), sigma^2 I)

    This class returns the pointwise cross-entropy potential

        -log mu_k(x)
        = d/2 log(2 pi sigma^2)
          + log M_k
          - logsumexp_m(-||x-y_m^(k)||^2 / (2 sigma^2))

    If ent > 0, the existing entropy estimator adds ent * log p_t(x).
    Thus attr=1, ent=1, include_constants=True corresponds to the
    pointwise KL decomposition log p_t(x) - log mu_k(x).
    """

    def __init__(self, dim, t_final, kernel_std=None, y_times=None, device=None, data_path=None, obs_list=None, 
                 attr=1.0, ent=0.0, cgst=0.0, num_s_per_t=1, max_points_per_time=None, obs_chunk_size=1024, seed=0, 
                 include_constants=True, obs_keys=None, cost_std=None,  y_cfg=None, ):
        
        super().__init__()
        self.dim = int(dim)
        self.t_final = float(t_final)
        self.device = device
        self.attr = float(attr)
        self.ent = float(ent)
        self.cgst = float(cgst)
        self.num_s_per_t = int(num_s_per_t)

        self.kernel_std = float(kernel_std)
        self.sigma2 = self.kernel_std ** 2
        self.obs_chunk_size = int(obs_chunk_size)
        self.include_constants = bool(include_constants)

        self.K = len(y_times)
        self.y_times = torch.tensor(y_times, dtype=torch.float32, device=device)

        raw_list = self._load_snapshots(data_path, obs_list, obs_keys, y_cfg, seed)
        rng = np.random.default_rng(seed)

        self.y_list = []
        for k, y in enumerate(raw_list):
            y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
            y_np = y_np.astype(np.float32)
            if max_points_per_time is not None and y_np.shape[0] > max_points_per_time:
                idx = rng.choice(y_np.shape[0], size=max_points_per_time, replace=False)
                y_np = y_np[idx]
            self.y_list.append(torch.from_numpy(y_np).to(device))

        self.gaussian_const = 0.5 * self.dim * math.log(2.0 * math.pi * self.sigma2)

    def _load_snapshots(self, data_path, obs_list, obs_keys, y_cfg, seed):
        if obs_list is not None:
            return obs_list

        if y_cfg is not None:
            return self._build_gaussian_snapshots(y_cfg, seed)

        payload = np.load(data_path, allow_pickle=False)
        files = list(payload.files)

        if obs_keys is not None:
            keys = [str(k) for k in obs_keys]
            return [payload[k] for k in keys]

        numeric_keys = sorted([k for k in files if k.isdigit()], key=lambda x: int(x))
        if numeric_keys:
            if len(numeric_keys) == self.K + 2:
                numeric_keys = numeric_keys[1:-1]

            return [payload[k] for k in numeric_keys]

        raise ValueError("Could not infer snapshots from npz.")

    def _build_gaussian_snapshots(self, y_cfg, seed):
        y_types = y_cfg["y_types"]
        y_centers = y_cfg["y_centers"]
        y_vars = y_cfg["y_vars"]
        y_nbs = y_cfg["y_nbs"]

        raw_list = []
        for i in range(self.K):
            distr = Gaussian if y_types[i] == "gaussian" else GaussianMixture
            generator = torch.Generator()
            generator.manual_seed(seed + i)

            p = distr(y_centers[i], y_vars[i], device="cpu", generator=generator)
            y = p(y_nbs[i])

            raw_list.append(y)

        return raw_list

    def _sqdist(self, x, y):
        x2 = (x ** 2).sum(dim=-1, keepdim=True)
        y2 = (y ** 2).sum(dim=-1).unsqueeze(0)
        return (x2 + y2 - 2.0 * x @ y.T).clamp_min(0.0)

    def _neg_log_mu(self, x, y):
        y = y.to(device=x.device, dtype=x.dtype)
        running = None

        for y_chunk in y.split(self.obs_chunk_size, dim=0):
            logits = -self._sqdist(x, y_chunk) / (2.0 * self.sigma2)
            chunk_lse = torch.logsumexp(logits, dim=1)
            running = chunk_lse if running is None else torch.logaddexp(running, chunk_lse)

        out = math.log(y.shape[0]) - running
        if self.include_constants:
            out = out + self.gaussian_const
        return out

    def attraction_cost(self, xt, t):
        """
        Accepted shapes:
        1. xt: (N, D), t: scalar / (1,) / (N,)
           Many particles evaluated at one or several discrete snapshot indexes.

        2. xt: (..., K_eval, D), t: (K_eval,)
           A tensor with an explicit cost-time axis in the second-to-last dimension.
           Each xt[..., j, :] is evaluated against snapshot index t[j].

        Ambiguous calls like xt=(B, S, D), t=scalar are rejected. If I want many
        samples at one cost time I should flatten first: xt.reshape(B*S, D), t.expand(B*S).
        """
        if xt.shape[-1] != self.dim:
            raise ValueError(f"Expected xt.shape[-1] == dim={self.dim}, got xt.shape={tuple(xt.shape)}.")

        t = torch.as_tensor(t, device=xt.device).reshape(-1).long()

        # Case 1: many particles, no explicit time axis.
        if xt.ndim == 2:
            n = xt.shape[0]

            if t.numel() == 1:
                t = t.expand(n)
            elif t.numel() != n:
                raise ValueError("For xt with shape (N, D), t must be scalar, length 1, " f"or length N. Got xt.shape={tuple(xt.shape)}, t.shape={tuple(t.shape)}." )

            if torch.any((t < 0) | (t >= self.K)):
                raise ValueError(f"Discrete KL snapshot indexes must be in [0, {self.K - 1}].")

            out = torch.zeros(n, device=xt.device, dtype=xt.dtype)
            for k in torch.unique(t).detach().cpu().tolist():
                idx = t == int(k)
                out[idx] = self._neg_log_mu(xt[idx], self.y_list[int(k)])
            return out

        # Case 2: explicit cost-time axis.
        if xt.ndim < 3:
            raise ValueError( f"Expected xt to have shape (N, D) or (..., K_eval, D), got {tuple(xt.shape)}." )

        K_eval, D = xt.shape[-2:]
        if D != self.dim:
            raise ValueError(f"Expected last dimension D={self.dim}, got xt.shape={tuple(xt.shape)}." )

        if t.numel() != K_eval:
            raise ValueError(
                "For xt with shape (..., K_eval, D), t must have length K_eval. "
                f"Got xt.shape={tuple(xt.shape)}, K_eval={K_eval}, t.shape={tuple(t.shape)}. "
                "If this is many samples at one cost time, flatten xt to (N, D)."
            )

        if torch.any((t < 0) | (t >= self.K)):
            raise ValueError(f"Discrete KL snapshot indexes must be in [0, {self.K - 1}].")

        out = torch.zeros(xt.shape[:-1], device=xt.device, dtype=xt.dtype)
        batch_shape = xt.shape[:-2]

        for j in range(K_eval):
            k = int(t[j].item())
            xj = xt[..., j, :].reshape(-1, self.dim)
            out[..., j] = self._neg_log_mu(xj, self.y_list[k]).reshape(batch_shape)

        return out


    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        V = self.attr * self.attraction_cost(xt, t)

        cost_times = self.y_times[t.long().to(self.y_times.device)]

        if imf_train:
            if self.ent > 0:
                V = V + self.ent * batch_entropy_cost(xt, cost_times, cond_sampler, self.num_s_per_t)
            elif self.cgst > 0:
                V = V + self.cgst * batch_congestion_cost(xt, cost_times, cond_sampler, self.num_s_per_t)
        else:
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, cost_times, cond_sampler)
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt)

        if V.shape != xt.shape[:-1]:
            raise RuntimeError(
                f"KLStateCost returned shape {tuple(V.shape)}, expected {tuple(xt.shape[:-1])}.")

        return V


class TrajNetPotential_Old(torch.nn.Module):
    def __init__(self, dim, t_final, h=0.1, beta=1, device=None, data_path=None, obs_list=None,
                 y_cfg=None, y_times=None, obs_keys=None, include_endpoints=True,
                 max_points_per_time=None, ratio_obs=None, chunk_size=2048, seed=0, amp=1, neighbor_order=5,):

        super().__init__()
        self.dim = int(dim)
        self.t_final = float(t_final)
        self.device = device
        self.chunk_size = int(chunk_size)
        self.K = len(y_times)
        self.y_times = torch.tensor(y_times, dtype=torch.float32, device=device)
        self.include_endpoints = bool(include_endpoints)

        self.beta = float(beta)
        self.h = float(h)
        self.amp = float(amp)
        self.ratio_obs= ratio_obs

        self.neighbor_order = int(neighbor_order)
        
        raw_list = self._load_snapshots(data_path, obs_list, obs_keys, y_cfg, seed)
        rng = np.random.default_rng(seed)

        self.y_list = []
        for y in raw_list:
            y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
            y_np = y_np.astype(np.float32)

            # This is applied per observation day before the days are aggregated.
            if ratio_obs is not None:
                idx = rng.choice(y_np.shape[0], size=int(y_np.shape[0]*ratio_obs), replace=False)
                y_np = y_np[idx]

            self.y_list.append(torch.from_numpy(y_np))

        #self.y_list = (self.y_list).to(device)

    def _load_snapshots(self, data_path, obs_list, obs_keys, y_cfg, seed):
        if obs_list is not None:
            return obs_list

        if y_cfg is not None:
            return self._build_gaussian_snapshots(y_cfg, seed)

        payload = np.load(data_path, allow_pickle=False)
        files = list(payload.files)

        if obs_keys is not None:
            keys = [str(k) for k in obs_keys]
            return [payload[k] for k in keys]

        numeric_keys = sorted([k for k in files if k.isdigit()], key=lambda x: int(x))
        if numeric_keys:
            if (not self.include_endpoints) and len(numeric_keys) == self.K + 2:
                numeric_keys = numeric_keys[1:-1]
            return [payload[k] for k in numeric_keys]

    def _build_gaussian_snapshots(self, y_cfg, seed):
        y_types = y_cfg["y_types"]
        y_centers = y_cfg["y_centers"]
        y_vars = y_cfg["y_vars"]
        y_nbs = y_cfg["y_nbs"]

        raw_list = []
        for i in range(self.K):
            distr = Gaussian if y_types[i] == "gaussian" else GaussianMixture
            generator = torch.Generator()
            generator.manual_seed(seed + i)

            p = distr(y_centers[i], y_vars[i], device="cpu", generator=generator)
            y = p(y_nbs[i])

            raw_list.append(y)

        return raw_list
    
    def density_potential(self, xt, t):
            shape = xt.shape[:-1]
            x_flat = xt.reshape(-1, self.dim)

            obs = self.y_list.to(device=x_flat.device, dtype=x_flat.dtype)

            out_chunks = []
            chunk_size = self.chunk_size
            order = self.neighbor_order

            for x_chunk in x_flat.split(self.chunk_size, dim=0):
                x2 = (x_chunk ** 2).sum(dim=1, keepdim=True)
                z2 = (obs ** 2).sum(dim=1).unsqueeze(0)
                sqdist = (x2 + z2 - 2.0 * x_chunk @ obs.T).clamp_min(0.0)
                dist=torch.sqrt(sqdist)
                r = F.softplus((dist - self.h ) / math.sqrt(self.dim))

                eps = 1e-6
                logits = -self.beta * r  # (B, L)
                cumulative_w = torch.zeros_like(r)  # (B, L)

                for _ in range(self.neighbor_order):
                    log_remaining = torch.log1p(-cumulative_w.clamp_max(1.0 - eps))
                    # then cumulative_w max value is 1-eps
                    log_w_unnorm = log_remaining + logits  # (B, L)

                    w = torch.softmax(log_w_unnorm, dim=1)  # (B, L)

                    cumulative_w = cumulative_w + w  # (B, L)

                    U = ((cumulative_w * r).sum(dim=1)) / self.neighbor_order  # (B,) 
                out_chunks.append(U)

            return torch.cat(out_chunks, dim=0).reshape(shape)

    
    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        return self.amp * self.density_potential(xt)


class TrajNetPotential(torch.nn.Module):
    def __init__(self, dim, t_final, h=0.1, beta=1, device=None, data_path=None, obs_list=None,
                 y_cfg=None, y_times=None, obs_keys=None, include_endpoints=True,
                 ratio_obs=None, obs_chunk_size=8192, seed=0,
                 amp=1, neighbor_order=4):

        super().__init__()

        self.dim = int(dim)
        self.t_final = float(t_final)
        self.device = device

        self.beta = float(beta)
        self.h = float(h)
        self.amp = float(amp)
        self.ratio_obs = ratio_obs
        self.obs_chunk_size = int(obs_chunk_size)
        self.neighbor_order = int(neighbor_order)
        self.include_endpoints = bool(include_endpoints)

        self.K = len(y_times)
        self.y_times = torch.tensor(y_times, dtype=torch.float32, device=device)  # (K,)

        raw_list = self._load_snapshots(data_path, obs_list, obs_keys, y_cfg, seed)

        rng = np.random.default_rng(seed)

        self.y_list = []     # list of K tensors, each (L_k, D), kept on CPU
        self.y_sq_list = []  # list of K tensors, each (L_k,), kept on CPU
        for y in raw_list:
            y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
            y_np = y_np.astype(np.float32)  # (L_k, D)

            if ratio_obs is not None:
                n_obs = int(y_np.shape[0] * float(ratio_obs))
                idx = rng.choice(y_np.shape[0], size=n_obs, replace=False)  # (n_obs,)
                y_np = y_np[idx]  # (n_obs, D)

            y_cpu = torch.from_numpy(y_np)  # (L_k, D)
            self.y_list.append(y_cpu)
            self.y_sq_list.append((y_cpu ** 2).sum(dim=1))  # (L_k,)

    def _load_snapshots(self, data_path, obs_list, obs_keys, y_cfg, seed):
        if obs_list is not None:
            return obs_list

        if y_cfg is not None:
            return self._build_gaussian_snapshots(y_cfg, seed)

        payload = np.load(data_path, allow_pickle=False)
        files = list(payload.files)

        if obs_keys is not None:
            keys = [str(k) for k in obs_keys]
            return [payload[k] for k in keys]

        numeric_keys = sorted([k for k in files if k.isdigit()], key=lambda x: int(x))
        if numeric_keys:
            if (not self.include_endpoints) and len(numeric_keys) == self.K + 2:
                numeric_keys = numeric_keys[1:-1]
            return [payload[k] for k in numeric_keys]

    def _build_gaussian_snapshots(self, y_cfg, seed):
        y_types = y_cfg["y_types"]
        y_centers = y_cfg["y_centers"]
        y_vars = y_cfg["y_vars"]
        y_nbs = y_cfg["y_nbs"]

        raw_list = []
        for i in range(self.K):
            distr = Gaussian if y_types[i] == "gaussian" else GaussianMixture
            generator = torch.Generator()
            generator.manual_seed(seed + i)

            p = distr(y_centers[i], y_vars[i], device="cpu", generator=generator)
            raw_list.append(p(y_nbs[i]))  # (L_i, D)

        return raw_list

    def _density_potential_at_time(self, x, k, eps=1e-6):
        """Compute the density potential at one discrete cost time.

        Args:
        - x: (*, D) -> points evaluated at cost time index k.
        - k: int -> index of the snapshot in self.y_list, between 0 and K-1.
        - eps: float -> numerical precision used in sqrt/log operations.

        Returns:
        - U: (*) -> density potential evaluated at x.
        """
        shape = x.shape[:-1]  # (*,)
        x_flat = x.reshape(-1, self.dim)  # (B, D)

        obs = self.y_list[k].to(device=x_flat.device, dtype=x_flat.dtype)  # (L_k, D)
        obs_sq = self.y_sq_list[k].to(device=x_flat.device, dtype=x_flat.dtype).unsqueeze(0)  # (1, L_k)

        out_chunks = []

        for x_chunk in x_flat.split(self.obs_chunk_size, dim=0):  # (C, D)
            x_sq = (x_chunk ** 2).sum(dim=1, keepdim=True)  # (C, 1)
            sqdist = (x_sq + obs_sq - 2.0 * x_chunk @ obs.T).clamp_min(0.0)  # (C, L_k)

            dist = torch.sqrt(sqdist + eps)  # (C, L_k)
            r = F.softplus(dist - self.h)  # (C, L_k)

            logits = -self.beta * r  # (C, L_k)
            cumulative_w = torch.zeros_like(r)  # (C, L_k)

            for _ in range(self.neighbor_order):
                log_remaining = torch.log1p(-cumulative_w.clamp_max(1.0 - eps))  # (C, L_k)
                log_w_unnorm = log_remaining + logits  # (C, L_k)

                w = torch.softmax(log_w_unnorm, dim=1)  # (C, L_k)

                cumulative_w = cumulative_w + w  # (C, L_k)

            U = (cumulative_w * r).sum(dim=1) / self.neighbor_order  # (C,)

            out_chunks.append(U)

        return torch.cat(out_chunks, dim=0).reshape(shape)  # (*,)

    def attraction_cost(self, xt, t):
        """Vectorized version of the trajectory-network state cost.

        Args:
        - xt: (*, T, D) -> particles evaluated at discrete cost times.
        - t: (T,) -> cost time indexes, between 0 and K-1.

        Returns:
        - cost: (*, T) -> attraction cost.
        """
        T, D = xt.shape[-2:]
        assert D == self.dim

        t = torch.as_tensor(t, device=xt.device).long()  # (T,)
        assert t.shape == (T,)

        cost = torch.zeros(xt.shape[:-1], device=xt.device, dtype=xt.dtype)  # (*, T)
        batch_shape = xt.shape[:-2]  # (*,)

        for j in range(T): # T: number of cost times in xt
            k = int(t[j].item()) # index of obs time
            xj = xt[..., j, :].reshape(-1, self.dim)  # (B, D)
            cost[..., j] = self._density_potential_at_time(xj, k).reshape(batch_shape)  # (*,)

        return cost  # (*, T)

    def forward(self, xt, t, cond_sampler=None, imf_train=False):
        """
        Args:
        - xt: (*, T, D)
        - t: (T,) -> cost time indexes, not continuous times.

        Returns:
        - V: (*, T)
        """
        V = self.amp * self.attraction_cost(xt, t)  # (*, T)
        return V  # (*, T)
