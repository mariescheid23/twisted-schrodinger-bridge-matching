import torch
import torch.nn as nn
import numpy as np
from ot.sliced import sliced_wasserstein_distance
from geomloss import SamplesLoss

SINKHORN_CFG = {"p": 2, "blur": 0.05, "scaling": 0.95}


def add_metric_to_metric_list(list_metric_dict, new_metric_dict):
    for metric_name, _ in list_metric_dict.items():
        list_metric_dict[metric_name].append(new_metric_dict[metric_name])
    return list_metric_dict


def average_all_metrics(list_metric_dict):
    for metric_name, _ in list_metric_dict.items():
        list_metric_dict[metric_name] = np.mean(list_metric_dict[metric_name])
    return list_metric_dict


@torch.no_grad()
def compute_distance_boundary_metrics(x_sample, x_target, target):
    """
    - x_sample: (B_1, D)
    - x_target: (B_2, D)
    - target: 'final' or 'init'

    Returns 3 metrics: Sliced Wasserstein, Sinkhorn divergence, Maximum Mean Discrepancy.
    """
    _, D = x_sample.shape
    assert x_target.shape[1] == D
    assert target in ['final', 'init']

    metrics = dict()
    metrics["SWD_" + target] = sliced_wasserstein_distance(x_sample, x_target).item()

    sinkhorn = SamplesLoss("sinkhorn", **SINKHORN_CFG)
    metrics["Sinkhorn_" + target] = sinkhorn(x_sample, x_target).item()

    mmd = MMD_loss()
    metrics["MMD_" + target] = mmd(x_sample, x_target).item()
    return metrics


@torch.no_grad()
def compute_kl_path_metric(all_x, all_pred, ts, state_cost):
    """ Designed for continuous time state cost functions.

    - all_x: (B,T,D) : values of x along the trajectory
    - all_pred: (B,T,D) : values of velocity along the trajectory
    - ts: (T,) : corresponding times
    """
    B, T, D = all_x.shape
    assert all_pred.shape == (B, T, D)
    assert ts.shape == (T,)

    cost_c = 0.5 * (all_pred ** 2).sum(dim=-1)
    cost_s = state_cost(all_x.unsqueeze(1), ts).squeeze(1)
    assert cost_c.shape == cost_s.shape == (B, T)

    metrics = dict()
    metrics["control_cost"] = cost_c.mean().item()
    metrics["state_cost"] = cost_s.mean().item()
    metrics["total_cost"] = metrics["control_cost"] + metrics["state_cost"]
    return metrics


@torch.no_grad()
def compute_kl_path_metric_discrete(all_x, all_pred, ts, state_cost):
    """Designed for discrete time state cost functions.

    - all_x: (B,T,D) : values of x along the trajectory
    - all_pred: (B,T,D) : values of velocity along the trajectory
    - ts: (T,) : corresponding times
    """
    B, T, D = all_x.shape
    assert all_pred.shape == (B, T, D)
    assert ts.shape == (T,)

    K = state_cost.K  # nb of cost times
    cost_times = state_cost.y_times  # discrete cost times
    assert cost_times.shape == (K,)

    # get the x to eval with the state cost
    ts_ = ts.view(T, 1).expand(-1, K)
    cost_indexes = ((ts_ - cost_times).abs()).argmin(dim=0)
    x_eval = all_x[:, cost_indexes]
    assert x_eval.shape == (B, K, D)

    cost_c = 0.5 * (all_pred ** 2).sum(dim=-1)
    assert cost_c.shape == (B, T)
    # all cost times are visited exactly once
    cost_s = state_cost(x_eval.unsqueeze(1), torch.arange(K))
    cost_s = cost_s.squeeze(1)
    assert cost_s.shape == (B, K)

    metrics = dict()
    metrics["control_cost"] = cost_c.mean().item()
    metrics["state_cost"] = cost_s.sum(dim=-1).mean().item()
    metrics["total_cost"] = metrics["control_cost"] + metrics["state_cost"]
    return metrics


@torch.no_grad()
def compute_gaussian_kl_metric(sample_means, sample_vars, true_means, true_vars, ts):
    """
    Used only in gaussian_sb setting.

    - sample_means: (T, D) -> estimated means
    - sample_vars: (T, D) -> estimated diagonal covariances
    - true_means: (T, D) -> true Gaussian means
    - true_vars: (T, D) -> true diagonal covariances
    - ts: (T,)

    Returns the mean of KL(sample_distr|true_distr) taken at timesteps.
    """
    T, D = sample_means.shape
    assert true_means.shape == (T, D)
    assert sample_vars.shape == true_vars.shape == (T, D)
    res = 0.5 * torch.log(true_vars.prod(dim=-1) / sample_vars.prod(dim=-1))
    res += 0.5 * (sample_vars / true_vars).sum(dim=-1)
    res += 0.5 * ((true_means - true_vars) ** 2 / true_vars).sum(dim=-1)
    res -= 0.5 * D

    metrics = dict()
    metrics["gaussian_kl_mean"] = res.mean().item()

    return metrics


class MMD_loss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        return

    def gaussian_kernel(
            self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None
    ):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1))
        )
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1))
        )
        L2_distance = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [
            torch.exp(-L2_distance / bandwidth_temp)
            for bandwidth_temp in bandwidth_list
        ]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.gaussian_kernel(
            source,
            target,
            kernel_mul=self.kernel_mul,
            kernel_num=self.kernel_num,
            fix_sigma=self.fix_sigma,
        )
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY - YX)
        return loss


import os
import matplotlib.pyplot as plt


@torch.no_grad()
def compute_conditional_bridge_kl(x0, x1, gpath, ts, sigma=None, T=None, eps=1e-8):
    """
    Forward KL: KL(Q_BB(. | x0, x1) || Q_psi(. | x0, x1))
    """
    device = x0.device
    dtype = x0.dtype

    #ts = ts.to(device=device, dtype=dtype)
    #x1 = x1.to(device=device, dtype=dtype)

    B, D = x0.shape
    S = ts.shape[0]

    if sigma is None:
        sigma = gpath.sigma
    if T is None:
        T = gpath.t_final

    # learned path marginals using gpath
    mean_est = gpath.mean(ts)              # mean batches des stochastic interp (B, S, D)
    std_est = gpath.gamma(ts)              # idem var (B, S, 1)

    # true Brownian bridge conditionals
    alpha = (ts / T).view(1, S, 1)
    mean_bb = (1.0 - alpha) * x0[:, None, :] + alpha * x1[:, None, :]
    std_bb = sigma * torch.sqrt(ts * (T - ts) / T)
    std_bb = std_bb.view(1, S, 1).expand(B, S, 1)

    var_est = std_est.square()
    var_bb = std_bb.square()

    mean_err = (mean_est - mean_bb).square().sum(dim=-1)  # (B, S)

    # KL(N_bb || N_psi), with scalar covariance at each time.
    var_est=var_est.squeeze(-1)
    var_bb=var_bb.squeeze(-1)
    kl_bs = 0.5 * ( D * torch.log(var_est / var_bb)+ D * var_bb / var_est+ mean_err / var_est- D)

    kl_t = kl_bs.mean(dim=0)

    return kl_t, kl_bs


def plot_conditional_bridge_kl(ts, kl_t, save_dir, name="conditional_bridge_kl"):
    """
    Simple plot for the KL curve returned by compute_conditional_bridge_kl.
    """
    os.makedirs(save_dir, exist_ok=True)

    ts = ts.detach().cpu()
    kl_t = kl_t.detach().cpu()

    plt.figure(figsize=(4, 3))
    plt.plot(ts, kl_t)
    plt.xlabel("t")
    plt.ylabel("KL(Q_BB || Q^psi")
    plt.yscale("log")
    plt.grid(alpha=0.3)

    path = os.path.join(save_dir, name + ".png")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    return path
