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

if __name__ == "__main__":
    print(0.)
