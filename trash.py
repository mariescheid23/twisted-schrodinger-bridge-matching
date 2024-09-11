import os
import hydra
import torch
import numpy as np
from bridge.data.utils import Gaussian, GaussianMixture
import matplotlib.pyplot as plt
from matplotlib import colormaps as cm
from torch.distributions import Normal, Independent
import torch.autograd as autograd
import math


def batch_congestion_cost(xt, t, gpath, N=5):
    """
    xt: (B, D) and t (B,)--> (B,)
    Using gpath when evaluating the cost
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
    samples = normals.sample((N,)).permute(0, 2, 1, 3).reshape(N * B, B, D)
    indexes = torch.randint(0, B, (N, B)).reshape(N * B)
    yt = samples[torch.arange(N * B), indexes].reshape(N, B, D)

    dd = xt - yt
    dist = torch.sum(dd * dd, dim=-1)
    congestion = (2.0 / (dist + 1.0)).mean(dim=0)
    assert congestion.shape == (B,)
    return congestion


if __name__ == "__main__":
    x = 0.5*torch.ones((100,))

