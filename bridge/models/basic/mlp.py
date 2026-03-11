import torch
from .layers import MLP
from .time_embedding import get_timestep_embedding


class ScoreNetwork(torch.nn.Module):
    """Same Score Network as in GSBM."""
    def __init__(self, data_dim, hidden_dim=128, num_hidden_layers=2, time_embed_dim=128, step_scale=1000,
                 activate_final=False, activation_fn=torch.nn.functional.silu):
        super().__init__()
        self.step_scale = step_scale
        self.time_embed_dim = time_embed_dim
        self.net_t = MLP(input_dim=time_embed_dim, output_dim=hidden_dim, hidden_dim=hidden_dim,
                         num_hidden_layers=num_hidden_layers - 1,
                         activate_final=activate_final, activation_fn=activation_fn)
        self.net_x = MLP(input_dim=data_dim, output_dim=hidden_dim, hidden_dim=hidden_dim,
                         num_hidden_layers=num_hidden_layers,
                         activate_final=activate_final, activation_fn=activation_fn)
        self.net_out = MLP(input_dim=hidden_dim, output_dim=data_dim, hidden_dim=hidden_dim,
                           num_hidden_layers=num_hidden_layers - 1,
                           activate_final=activate_final, activation_fn=activation_fn)

    def forward(self, x_input, t):
        steps = t * self.step_scale
        t_emb = get_timestep_embedding(steps, embedding_dim=self.time_embed_dim)
        t_out = self.net_t(t_emb)
        x_out = self.net_x(x_input)
        inputs = x_out + t_out
        return self.net_out(inputs)
