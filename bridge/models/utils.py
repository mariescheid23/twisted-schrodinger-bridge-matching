import torch
import math
from collections import OrderedDict

init_weight_scale = 1e-6


def init_bias_uniform_zeros(m, weight):
    fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(weight)
    if fan_in > 0:
        bound = init_weight_scale / math.sqrt(fan_in)
        torch.nn.init.uniform_(m, -bound, bound)
    else:
        torch.nn.init.zeros_(m)


def kaiming_uniform_zeros_(m):
    return torch.nn.init.kaiming_uniform_(m, a=math.sqrt((6. / init_weight_scale ** 2) - 1))


def get_state_dict(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "")  # remove "module."
        new_state_dict[name] = v
    return new_state_dict


class DirectionalScoreWrapper(torch.nn.Module):
    """Wrapper to evaluate a score network net in time direction fb."""

    def __init__(self, net, fb):
        super().__init__()
        self.net = net
        self.fb = fb

    def forward(self, x, t):
        return self.net(x, t, fb=self.fb)
