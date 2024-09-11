import torch
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from .data.utils import Gaussian, GaussianMixture


# Inspired by https://github.com/facebookresearch/generalized-schrodinger-bridge-matching/blob/main/gsbm/state_cost.py

# ------------------------------ Zero State Cost ---------------------------------------
class ZeroStateCost(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, xt, t, mask=None, gpath=None, imf_train=False):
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


# ------------------------------ Quadratic State Cost ---------------------------------------

class QuadraticStateCost(torch.nn.Module):
    def __init__(self, dim, t_final, cost_std, y_times, device, sample_cfg, attr=1.0, ent=0., cgst=0.):
        super().__init__()
        """Mean square attraction cost given prior samples.
        
        By default: combined with Gaussian/GMM samples."""
        self.attr = attr
        self.ent = ent
        self.cgst = cgst

        self.dim = dim
        self.t_final = t_final
        self.cost_std = cost_std

        self.device = device

        self.K = len(y_times)  # nb of cost times
        self.y_times = torch.tensor(y_times).float().to(self.device)  # fixed cost times (K,)
        self.y_list = []  # list of y samples per cost time -> to be filled on cpu

        # building Gaussian/GMM samples: DEFAULT setting
        assert sample_cfg['setting'] == 'default', 'The quadratic cost only works with Gaussian samples.'
        self.build_gaussian_samples(sample_cfg['y_types'], sample_cfg['y_centers'], sample_cfg['y_vars'],
                                    sample_cfg['y_nbs'], sample_cfg['seed'])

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

    def attraction_cost(self, xt, t, mask):
        """ Vectorized version of the quadratic state cost function.
        - xt: (*, T, D)
        - t: (T,):   -> cost time indexes (between 0 and K-1)
        - mask: (T,) -> does t has to be taken into account in the final cost ? (necessary due to vectorization)

        ---> (*, T) -> filled of zeros according to ~mask """
        cost = 0.5 * (xt ** 2).sum(dim=-1) / self.cost_std ** 2  # (*, T)
        cost += 0.5 * self.mean_sq_norm_y[t] / self.cost_std ** 2  # (T,)
        cost -= (xt * self.mean_y[t]).sum(dim=-1) / self.cost_std ** 2  # (*, T)
        cost *= mask  # (*, T)
        return cost

    def forward(self, xt, t, mask, gpath=None, imf_train=False):
        """
        xt: (*, T, D)
        t: (T,)
        ===
        cost: (*, T)
        """
        (T, D) = xt.shape[-2:]
        assert t.shape == (T,)
        assert self.attr > 0

        V = self.attr * self.attraction_cost(xt, t, mask)

        eval_cost_times = self.y_times[t]  # (T,)

        if imf_train:
            # used in Markovian projection training
            if self.ent > 0 and gpath is not None:
                V = V + self.ent * batch_entropy_cost(xt, eval_cost_times, gpath) * mask
            elif self.cgst > 0 and gpath is not None:
                V = V + self.cgst * batch_congestion_cost(xt, eval_cost_times, gpath) * mask
        else:
            # used in general loss evaluation or Gaussian path training
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, eval_cost_times, gpath) * mask
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt) * mask

        assert V.shape == xt.shape[:-1]
        return V


# ------------------------------ Navigation State Cost ---------------------------------------

class CrowdNavStateCost(torch.nn.Module):
    def __init__(self, name, obs=1500., ent=0., cgst=0):
        """State cost for navigation.

        - obs: float. Reweighting of the obstacle cost.
        - ent: float. Reweighting of the entropy cost.
        - cgst: float. Reweighting of the congestion cost."""
        super().__init__()
        self.obs = obs
        self.ent = ent
        self.cgst = cgst
        self.obstacle_cost = build_obstacle_cost(name)

    def forward(self, xt, t, mask=None, gpath=None, imf_train=False):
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
            if self.ent > 0 and gpath is not None:
                V = V + self.ent * batch_entropy_cost(xt, t, gpath)
            elif self.cgst > 0 and gpath is not None:
                V = V + self.cgst * batch_congestion_cost(xt, t, gpath)
        else:
            # used in general loss evaluation or Gaussian path training
            if self.ent > 0:
                V = V + self.ent * entropy_cost(xt, t, gpath)
            elif self.cgst > 0:
                V = V + self.cgst * congestion_cost(xt)

        assert V.shape == xt.shape[:-1]
        return V


# OBSTACLE cost functions

def build_obstacle_cost(name):
    return {
        "gmm": obstacle_cost_gmm,
        "stunnel": obstacle_cost_stunnel,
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


def obstacle_cost_stunnel(xt):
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
    c1 = F.softplus(c - d, beta=1, threshold=20)

    d = a * (x - centers[1][0]) ** 2 + b * (y - centers[1][1]) ** 2
    # c2 = 1500 * (d < c)
    c2 = F.softplus(c - d, beta=1, threshold=20)

    cost = (c1 + c2).reshape(*Bs)
    return cost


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


# INTERACTION cost functions: BATCHED versions

def batch_entropy_cost(xt, t, gpath, stabilize=True):
    """
    xt: (B, D)
    t: (B,)
    -> each xt[i] is sampled from gpath built from batch[i] at time t[i]
    --> (B,)

    The distribution at time t is approximated by the balanced mixture of Gaussian conditional distributions
    given by gpath(t) defined on the given batch.
    """
    B, D = xt.shape
    assert len(t) == B

    # build independent Gaussians
    mean_t = gpath.mean(t).detach()
    gamma_t = gpath.gamma(t).detach()
    # 0: (x0,x1) indexes, 1: time indexes
    assert mean_t.shape == (B, B, D)
    assert gamma_t.shape == (B, B, 1)

    normals = Normal(mean_t, gamma_t * torch.ones((B, B, D), device=gpath.device), )
    indep_normals = Independent(normals, 1)

    xxt = xt.unsqueeze(0).expand(B, -1, -1)
    assert xxt.shape == (B, B, D)

    log_pt_01 = indep_normals.log_prob(xxt)
    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - torch.FloatTensor([B]).log(), dim=0)  # shape: (B,)
    else:
        pt = log_pt_01.exp().mean(dim=0)
        log_pt = pt.log()

    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (B,)
    return log_pt


def batch_congestion_cost(xt, t, gpath, N=5):
    """
    xt: (B, D)
    t: (B,)
    N: int -> number of samples used to compute the expectation
    -> each xt[i] is sampled from gpath built from batch[i] at time t[i]
    --> (B,)
    """

    B, D = xt.shape
    assert len(t) == B

    samples = gpath.sample_xt(t, N)  # (B,N,B,D), first B -> x batch, second B -> t batch
    assert samples.shape == (B, N, B, D)

    samples = samples.permute(1, 2, 0, 3).reshape(N * B, B, D)
    indexes = torch.randint(0, B, (N, B)).reshape(N * B)  # select one x sample per simulation (t,n)
    yt = samples[torch.arange(N * B), indexes].reshape(N, B, D)

    dd = xt - yt
    dist = torch.sum(dd * dd, dim=-1)
    congestion = (2.0 / (dist + 1.0)).mean(dim=0)
    assert congestion.shape == (B,)
    return congestion


# INTERACTION cost functions: GENERAL versions
def entropy_cost(xt, t, gpath, stabilize=True, std=0.2):
    """
    xt: (B, *, T, D), t: (T,) --> (B, *, T)
    """
    if gpath is not None:
        return spline_entropy_cost(xt, t, gpath, stabilize)
    else:
        return est_entropy_cost(xt, std, stabilize)


def spline_entropy_cost(xt, t, gpath, stabilize=True):
    """
    xt: (B, N, T, D), t: (T,) --> (B, N, T)

    The distribution at time t is approximated by the balanced mixture of Gaussian conditional distributions
    given by gpath(t) defined on the given batch.
    """
    B, N, T, D = xt.shape
    assert t.shape == (T,)

    # build B*T indep Gaussians
    mean_t = gpath.mean(t).detach()
    gamma_t = gpath.gamma(t).detach()
    assert mean_t.shape == (B, T, D)
    assert gamma_t.shape == (B, T, 1)

    normals = Normal(
        mean_t.reshape(B * T, D),
        gamma_t.reshape(B * T, 1) * torch.ones(B * T, D, device=gpath.device),
    )
    indep_normals = Independent(normals, 1)

    # evaluate log-prob of all `B*N` samples at each timestamps w.r.t. `B` Gaussians
    xxt = xt.unsqueeze(2).expand(-1, -1, B, -1, -1)
    assert xxt.shape == (B, N, B, T, D)

    log_pt_01 = indep_normals.log_prob(xxt.reshape(B * N, B * T, D)).reshape(B * N, B, T)

    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - torch.FloatTensor([B]).log(), dim=1).reshape(B, N, T)
    else:
        pt = log_pt_01.exp().mean(dim=1)  # (B*N, T)
        log_pt = pt.log().reshape(B, N, T)

    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (B, N, T)
    return log_pt


@torch.no_grad()
def est_entropy_cost(xt, std=0.2, stabilize=True):
    """
    xt: (B, T, D) --> (B, T)

    The distribution at time t is approximated by the balanced mixture of Gaussian conditional distributions
    with centers given by xt[:, t] and fixed std.

    Note: the use of std may be dependent to the problem.
    """
    B, T, D = xt.shape

    # build B*T indep Gaussians with given std / bandwidth
    normals = Normal(
        xt.reshape(B * T, D),
        std * torch.ones(B * T, D).to(xt),
    )
    indep_normals = Independent(normals, 1)

    # evaluate log-prob of all `B` samples at each timestamp w.r.t. `B` Gaussians
    xxt = xt.unsqueeze(1).expand(-1, B, -1, -1)
    assert xxt.shape == (B, B, T, D)

    log_pt_01 = indep_normals.log_prob(xxt.reshape(B, B * T, D)).reshape(B, B, T)
    if stabilize:
        log_pt = torch.logsumexp(log_pt_01 - torch.FloatTensor([B]).log(), dim=1).reshape(B, T)  # (B, T)
    else:
        pt = log_pt_01.exp().mean(dim=1)  # (B, T)
        log_pt = pt.log()
    assert not torch.isnan(log_pt).any()
    assert log_pt.shape == (B, T)
    return log_pt


def congestion_cost(xt):
    """
    xt: (*, T, D) --> (*, T)
    """

    T, D = xt.shape[-2:]

    yt = xt.reshape(-1, T, D)
    yt = yt[torch.randperm(yt.shape[0])].reshape_as(xt)  # detach?

    dd = xt - yt
    dist = torch.sum(dd * dd, dim=-1)
    congestion = 2.0 / (dist + 1.0)
    assert congestion.shape == xt.shape[:-1]
    return congestion
