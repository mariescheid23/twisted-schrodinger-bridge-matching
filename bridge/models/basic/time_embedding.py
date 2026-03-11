import torch
import math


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


if __name__ == "__main__":
    import torch
    import matplotlib.pyplot as plt

    test = get_timestep_embedding(torch.linspace(0, 1., 100).reshape(-1, 1))
    plt.subplot(1, 2, 1)
    plt.plot(test.T[:test.shape[1] // 2])
    plt.subplot(1, 2, 2)
    plt.plot(test.T[test.shape[1] // 2:])
    plt.show()
