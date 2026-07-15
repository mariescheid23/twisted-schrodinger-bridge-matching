import torch
import math

"""Taken from https://github.com/facebookresearch/generalized-schrodinger-bridge-matching/blob/main/gsbm/nn.py"""


def get_timestep_embedding(timesteps, embedding_dim=128, max_period=10000):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: [N x 1] Tensor
    :param embedding_dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = embedding_dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps.float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedding_dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
