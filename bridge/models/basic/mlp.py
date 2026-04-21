import torch
import math
from .layers import MLP
from .time_embedding import get_timestep_embedding
from bridge.models.utils import init_bias_uniform_zeros, kaiming_uniform_zeros_
from ...spline.interp1d import *


class ScoreNetwork(torch.nn.Module):
    """Same Score Network as in GSBM."""

    def __init__(self, data_dim, hidden_dim=128, num_hidden_layers=2, time_embed_dim=128, step_scale=1000,
                 activate_final=False, activation_fn=torch.nn.functional.silu, t_final=1.0,
                 shared_fb_embedding=False):
        """Constructor fot ScoreNetwork with Fourier time embedding.
py
        Args:
            * data_dim (int): Input data dimension
            * hidden_dim (int): Width of MLP layers (default is 128)
            * num_hidden_layers (int): Number of hidden MLP layers (default is 2)
            * time_embed_dim (int): Fourier time embedding dimension (default is 128)
            * step_scale (int) : Scaling factor to apply to time inputs (default is 1000)
            * activate_final (boolean) : Whether to apply a final activation step (default is False)
            * activation_fn (constructor): Activation function (default is torch.nn.functional.silu)
            * t_final (float) : Time horizon in SB setting (default is 1.)
        """
        super().__init__()

        self.T = t_final
        self.step_scale = step_scale
        self.time_embed_dim = time_embed_dim
        self.shared_fb_embedding = shared_fb_embedding
        self.activate_final = activate_final
        self.activation_fn = activation_fn

        def make_embedding():
            return torch.nn.ModuleDict({
                "net_t": MLP(input_dim=time_embed_dim, output_dim=hidden_dim, hidden_dim=hidden_dim,
                             num_hidden_layers=1,
                             activate_final=activate_final, activation_fn=activation_fn),
                "net_x": MLP(input_dim=data_dim, output_dim=hidden_dim, hidden_dim=hidden_dim,
                             num_hidden_layers=0,
                             activate_final=activate_final, activation_fn=activation_fn),
            })


        def make_net_out():
            return torch.nn.ModuleDict({
                "layers": torch.nn.ModuleList([
                    torch.nn.Linear(hidden_dim, hidden_dim)
                    for _ in range(num_hidden_layers)
                ]),
                "layers_post_time_skip": torch.nn.ModuleList([
                    torch.nn.Linear(hidden_dim, hidden_dim)
                    for _ in range(num_hidden_layers)
                ]),
                "out_layer": torch.nn.Linear(hidden_dim, data_dim),
            })
        
        if self.shared_fb_embedding:
            self.embedding = make_embedding() # called once so f and b use the same embedding
        else:
            self.embedding = torch.nn.ModuleDict({
                "f": make_embedding(),
                "b": make_embedding(),
            })

        self.net_out = torch.nn.ModuleDict({
            "f": make_net_out(),
            "b": make_net_out(),
        })


    def apply_net_out(self, net_out, inputs, t_out):
        """
        This function takes one head with net_out and applies it to our current hidden state
        """
        h = inputs # our current hidden state

        for layer, layer_post_time_skip in zip(net_out["layers"], net_out["layers_post_time_skip"]):
            # we iterate on the number of hidden layers
            h = t_out + layer(self.activation_fn(h)) # we just inject time to our transformed hidden state
            h = inputs + layer_post_time_skip(self.activation_fn(h)) # now a skip connection for the input

        if len(net_out["layers"]) > 0:
            h = self.activation_fn(h) # one last nonlinearity to be applied at the end of our iterations

        h = net_out["out_layer"](h) # we map h back to data_dim

        if self.activate_final:
            h = self.activation_fn(h)

        return h

    def forward(self, x_input, t, fb=None):
        assert fb in ("f", "b")

        steps = (t / self.T) * self.step_scale
        t_emb = get_timestep_embedding(steps, embedding_dim=self.time_embed_dim)

        embedding = self.embedding if self.shared_fb_embedding else self.embedding[fb]

        t_out = embedding["net_t"](t_emb)
        x_out = embedding["net_x"](x_input)
        inputs = x_out + t_out

        return self.apply_net_out(self.net_out[fb], inputs, t_out)


class TimeNet(torch.nn.Module):
    """Build a time dependent neural network.

    The embedding is the same as the one used in ScoreNetwork with an additional learnable phase."""

    def __init__(self, dim_out,
                 activation_fn=torch.nn.functional.tanh,
                 num_hidden_layers=2,
                 time_embed_dim=128,
                 last_bias_init=init_bias_uniform_zeros,
                 last_weight_init=kaiming_uniform_zeros_,
                 max_period=10000,
                 step_scale=1000,
                 t_final=1.0
                 ):

        """Constructor for TimeNet with learnable Fourier embedding.

        Args:
            * dim_out (int): Output dimension
            * activation_fn (constructor): Activation function (default is torch.nn.functional.tanh)
            * num_hidden_layers (int): Number of hidden MLP layers (default is 2)
            * time_embed_dim (int): Width of MLP layers (default is 128)
            * last_bias_init (callable): Initialization function for last bias (default is zero init)
            * last_weight_init (callable): Initialization function for last weights (default is zero init)
            * max_period (int) : Controls the minimum frequency of the embeddings (default is 10000)
            * step_scale (int) : Scaling factor to apply to time inputs (default is 1000)
            * t_final (float) : Time horizon in SB setting (default is 1.)
        """
        assert time_embed_dim % 2 == 0, 'Time embedding dimension should be even.'
        super().__init__()
        self.T = t_final
        self.activation = activation_fn
        self.step_scale = step_scale
        self.embedding_dim = time_embed_dim
        half = self.embedding_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        )
        self.register_buffer(
            "timestep_coeff",
            freqs.unsqueeze(0),
            persistent=False,
        )
        self.timestep_phase = torch.nn.Parameter(torch.randn(1, half))
        self.hidden_layer = torch.nn.ModuleList([torch.nn.Linear(self.embedding_dim, self.embedding_dim)])
        self.hidden_layer += [
            torch.nn.Linear(self.embedding_dim, self.embedding_dim) for _ in range(num_hidden_layers)
        ]
        self.out_layer = torch.nn.Linear(self.embedding_dim, dim_out)
        if last_bias_init:
            if ((hasattr(last_bias_init, '__code__') and 'weight' in last_bias_init.__code__.co_varnames)) \
                    or ((hasattr(last_bias_init, 'func') and 'weight' in last_bias_init.func.__code__.co_varnames)):
                last_bias_init(self.out_layer.bias, weight=self.out_layer.weight)
            else:
                last_bias_init(self.out_layer.bias)
        if last_weight_init is not None:
            last_weight_init(self.out_layer.weight)

        # OLD CODE : learnable scale to apply on the output
        # init_scale_tensor = torch.full((dim_out,), init_scale)
        # if learnable_scale:
        #    self.log_coeff_scale = torch.nn.Parameter(init_scale_tensor.log())
        # else:
        #    self.register_buffer("log_coeff_scale", init_scale_tensor.log())

    def forward(self, t):
        steps = (t / self.T) * self.step_scale
        steps = steps.float()
        sin_embed_t = torch.sin((self.timestep_coeff * steps) + self.timestep_phase)
        cos_embed_t = torch.cos((self.timestep_coeff * steps) + self.timestep_phase)
        embed_t = torch.cat([cos_embed_t, sin_embed_t], dim=1)
        for layer in self.hidden_layer:
            embed_t = self.activation(layer(embed_t))
        out = self.out_layer(embed_t)
        # out = self.activation(out)
        # coeff_scale = torch.exp(self.log_coeff_scale)
        coeff_scale = 1.0
        return coeff_scale * out


class ControlVariateNetwork(torch.nn.Module):
    """Light neural network for modeling time-dependent control variate, building upon TimeNet.

    The control variate is defined by alpha(t,s) with t in [0, t_final]
    - if forward_or_backward=='f' : s>t, u = (s-t)/(T-t)
      -> alpha(t,s) = (T-s) (time_net_0(t) + time_net_1(t)*u + ... + time_net_d(t)*u^d)
      -> eta(t,s) = (T-s) alpha(t,s) --> eta(t,t) = (T-t)^2*time_net_0(t)
    - if forward_or_backward=='b' : s<t, u = (s-t)/t
      -> alpha(t,s) = s (time_net_0(t) + time_net_1(t)*u + ... + time_net_d(t)*u^d)
      -> eta(t,s) = s alpha(t,s) --> eta(t,t) = t^2*time_net_0(t)

    """
    def __init__(self,
                 num_hidden_layers=2,
                 time_embed_dim=128,
                 t_final=1.0,
                 degree=2):
        """Constructor for ControlVariateNetwork.

        Args:
            * num_hidden_layers (int): Number of hidden MLP layers in TimeNet (default is 2)
            * time_embed_dim (int): Width of MLP layers (default is 128)
            * t_final (float) : Time horizon in SB setting (default is 1.)
            * degree (int) : Degree of polynomial in s in CV modeling (default is 2)
            * forward_or_backward ('f' or 'b') : SDE direction associated to the network (default is 'f')
        """
        super().__init__()
        assert degree >= 0, 'Polynomial degree should be non-negative.'
        self.max_rank = degree + 1
        self.time_net = TimeNet(dim_out=self.max_rank,
                                num_hidden_layers=num_hidden_layers,
                                time_embed_dim=time_embed_dim,
                                t_final=t_final)
        self.T = t_final

        # needed for CV in discrete time
        self.compute_C_cv_discrete_batched_t_s_forward = torch.vmap(
            self.compute_C_cv_discrete_scalar_t_s_forward, in_dims=(0, 0, None))
        self.compute_C_cv_discrete_batched_t_s_backward = torch.vmap(
            self.compute_C_cv_discrete_scalar_t_s_backward, in_dims=(0, 0, None))


    def alpha(self, t, s, fb):
        """
        Value of control variate at time (t,s).

        Args:
            * t (B,1) : time input
            * s (B,1) : time input (s > t if self.fb=='f' else s <t)

        Returns :
            * alpha (B,1) : alpha(t,s)
        """

        B = t.shape[0]
        assert t.shape == s.shape == (B, 1)

        u = (s - t) / (self.T - t) if fb == 'f' else (s - t) / t
        coeffs_t = self.time_net(t).unsqueeze(-1)  # (B, max_rank, 1)
        assert coeffs_t.shape == (B, self.max_rank, 1)

        powers = torch.arange(self.max_rank, device=s.device)  # (0, 1, ..., max_rank-1)
        u_powers = torch.pow(u.unsqueeze(1), powers.view(1, self.max_rank, 1))  # (B, max_rank, 1)
        polynomial = torch.sum(coeffs_t * u_powers, dim=1)  # (B,1)
        alpha = (self.T - s) * polynomial if fb == 'f' else s * polynomial
        return alpha

    def integral_alpha(self, t, s, fb):
        """
        Value of int_t^s alpha(t,u) du.

        Args:
            * t (B,1) : time input
            * s (B,1) : time input (s > t if self.fb=='f' else s <t)

        Returns :
            * res (B,1)
        """
        B = t.shape[0]
        assert t.shape == s.shape == (B, 1)
        u = (s - t) / (self.T - t) if fb == 'f' else (s - t) / t

        coeffs_t = self.time_net(t).unsqueeze(-1)  # (B, max_rank, 1)
        assert coeffs_t.shape == (B, self.max_rank, 1)
        powers = torch.arange(self.max_rank, device=s.device)  # (0, 1, ..., max_rank-1)

        u_powers_int = torch.pow(u.unsqueeze(1),
                                 (powers + 1).view(1, self.max_rank, 1))  # (B, max_rank, 1)
        indexes_int = torch.arange(1, self.max_rank + 1, device=s.device)
        indexes_int = indexes_int.view(1, self.max_rank, 1).expand(B, -1, -1)  # (B, max_rank, 1)
        u_powers_int /= indexes_int

        u_powers_int_2 = torch.pow(u.unsqueeze(1),
                                   (powers + 2).view(1, self.max_rank, 1))  # (B, max_rank, 1)
        indexes_int_2 = torch.arange(2, self.max_rank + 2, device=s.device)
        indexes_int_2 = indexes_int_2.view(1, self.max_rank, 1).expand(B, -1, -1)  # (B, max_rank, 1)
        u_powers_int_2 /= indexes_int_2

        if fb == 'f':
            res = (self.T - t) ** 2 * torch.sum(coeffs_t * (u_powers_int - u_powers_int_2), dim=1)  # (B, 1)
        else:
            res = t ** 2 * torch.sum(coeffs_t * (u_powers_int + u_powers_int_2), dim=1)  # (B, 1)

        return res

    def forward(self, t, s,fb, target_s=None, disc_cost_times=None):
        """
        Args:
            * t (B,1) : time input
            * s (B,1) : time input -> associated to [x1-xs] terms (B_cv)
            * target_s: (B,1): time/index input or None -> associated to target terms (C_cv)
            * disc_cost_times: (K,) or None

        Returns:
            * res_1 : (B,1) : alpha(t,t)
            * res_2 : (B,1) : (partial_s eta(t,s))/(T-s) if self.fb=='f' else (partial_s eta(t,s))/s
            * if target_s is not None:
                (continuous time case : disc_cost_times is None)
                * res_3 : (B,1) -> int^t_s alpha(t,u)/(T-u) du if self.fb=='f' else int^t_s alpha(t,u)/u du
                (discrete time case: disc_cost_times is not None)
                * res_3 : (B,1) -> int^t_s alpha(t,u)/K(u) du,
                  where K(u) is the number of cost times after t ('f') or before t ('b')
        """
        B = t.shape[0]
        assert t.shape == s.shape == (B, 1)

        u = (s - t) / (self.T - t) if fb == 'f' else (s - t) / t
        coeffs_t = self.time_net(t).unsqueeze(-1)  # (B, max_rank, 1)
        assert coeffs_t.shape == (B, self.max_rank, 1)
        powers = torch.arange(self.max_rank, device=s.device)  # (0, 1, ..., max_rank-1)

        # computing res_1 'f' : (T-t) * time_net_0(t)
        # computing res_1 'b' : t * time_net_0(t)
        res_1 = (self.T - t) * coeffs_t[:, 0] if fb == 'f' else t * coeffs_t[:, 0]  # (B,1)

        # computing res_2 'f' : -2 * sum_k=0^d time_net_k(t)u^k + (1-u) * sum_k=1^d k time_net_k(t)u^{k-1}
        # computing res_2 'b' : 2 * sum_k=0^d time_net_k(t)u^k + (1+u) * sum_k=1^d k time_net_k(t)u^{k-1}
        u_powers = torch.pow(u.unsqueeze(1), powers.view(1, self.max_rank, 1))  # (B, max_rank, 1)
        indexes = powers[1:].view(1, self.max_rank - 1, 1).expand(B, -1, -1)  # (B, max_rank-1, 1)
        polynomial = torch.sum(coeffs_t * u_powers, dim=1)  # (B,1)
        polynomial_ds = torch.sum(indexes * coeffs_t[:, 1:] * u_powers[:, :-1], dim=1)  # (B,1)
        if fb == 'f':
            res_2 = -2 * polynomial + (1. - u) * polynomial_ds
        else:
            res_2 = 2 * polynomial + (1. + u) * polynomial_ds

        # continuous time case
        if target_s is not None and disc_cost_times is None:
            # compute res_3 'f' : (T-t) * sum_k=1^d+1 time_net_{k-1}(t)u^k/k
            # compute res_3 'b' : t * sum_k=1^d+1 time_net_{k-1}(t)u^k/k
            u_powers_int = torch.pow(u.unsqueeze(1),
                                     (powers + 1).view(1, self.max_rank, 1))  # (B, max_rank, 1)
            indexes_int = torch.arange(1, self.max_rank + 1, device=s.device)
            indexes_int = indexes_int.view(1, self.max_rank, 1).expand(B, -1, -1)  # (B, max_rank, 1)
            coeff_int = (self.T - t) if fb == 'f' else t
            res_3 = coeff_int * torch.sum(coeffs_t * u_powers_int / indexes_int, dim=1)  # (B, 1)
            return res_1, res_2, res_3
        # discrete time case : s are indexes
        elif target_s is not None:
            batched = ( self.compute_C_cv_discrete_batched_t_s_forward if fb == "f"
                else self.compute_C_cv_discrete_batched_t_s_backward )
            res_3 = batched(t, target_s, disc_cost_times)
            return res_1, res_2, res_3
        # no V to be used with CV
        else:
            return res_1, res_2

    def compute_C_cv_discrete_scalar_t_s_forward(self, t, s_index, disc_cost_times):
        """
        Value of int_t^s_index alpha(t,u)/K(u) du (s_index > t).
        Since K(u) is discontinuous, we need to compute it by part on intervals [s_k, s_k+1].

        Args:
            * t (B,1) : time input
            * s_index (B,1) : index input associated to disc_cost_times
            * disc_cost_times: (K,)

        Returns :
            * res (B,1)
        """
        assert disc_cost_times is not None
        K = disc_cost_times.shape[0]
        device, dtype = t.device, t.dtype

        idx = torch.arange(K, device=device)  # (K,)
        min_index = torch.searchsorted(disc_cost_times, t, right=True)  # scalar, = K if t with no valid cost

        # mask for min_index <= j < s_index
        mask_between = (idx >= min_index) & (idx < s_index)  # (K,), may be all False

        k_minus = K - idx
        k_plus = K - idx - 1

        # weights k_plus/k_minus only meaningful for idx < s_index, 0 otherwise
        weights = torch.zeros(K, device=device, dtype=dtype)

        valid_weight = idx < (K - 1)
        weights[valid_weight] = (
                1.0 / k_minus[valid_weight].to(dtype) - 1.0 / k_plus[valid_weight].to(dtype)
        )

        integral_all = self.integral_alpha(
            t.expand(K, 1),
            disc_cost_times.unsqueeze(-1), 
            fb='f'
        ).squeeze(-1)  # (K,)

        integral_between = torch.sum(
            integral_all * weights * mask_between.to(dtype),
            dim=0
        )  # may be equal to 0, scalar

        # boundary term: only when min_index < K
        valid_boundary = (min_index < K)
        integral_cost = integral_all[s_index]
        integral_cost = integral_cost / (K - s_index).to(dtype)
        integral_cost = integral_cost * valid_boundary.to(dtype)

        # if min_index == K, original function returns 0
        out = integral_between + integral_cost
        return out

    def compute_C_cv_discrete_scalar_t_s_backward(self, t, s_index, disc_cost_times):
        """
        Value of int_t^s_index alpha(t,u)/K(u) du (s_index < t).
        Since K(u) is discontinuous, we need to compute it by part on intervals [s_k, s_k+1].

        Args:
            * t (1,) : time input
            * s_index (1,) : index input associated to disc_cost_times
            * disc_cost_times: (K,)

        Returns :
            * res (B,1)
        """
        assert disc_cost_times is not None
        K = disc_cost_times.shape[0]
        device, dtype = t.device, t.dtype

        idx = torch.arange(K, device=device)  # (K,)
        max_index = torch.searchsorted(disc_cost_times, t, right=False) - 1  # scalar, = -1 if t with no valid cost

        # mask for max_index >= j > s_index
        mask_between = (idx <= max_index) & (idx > s_index)  # (K,), may be all False

        k_minus = idx
        k_plus = idx + 1

        # weights k_plus/k_minus only meaningful for idx > s_index, 0 otherwise
        weights = torch.zeros(K, device=device, dtype=dtype)

        valid_weight = idx > 0
        weights[valid_weight] = (
                - 1.0 / k_minus[valid_weight].to(dtype) + 1.0 / k_plus[valid_weight].to(dtype)
        )

        integral_all = self.integral_alpha(
            t.expand(K, 1),
            disc_cost_times.unsqueeze(-1),
            fb="b"
        ).squeeze(-1)  # (K,)

        integral_between = torch.sum(
            integral_all * weights * mask_between.to(dtype),
            dim=0
        )  # may be equal to 0, scalar

        # boundary term: only when max_index > -1
        valid_boundary = (max_index >= 0)
        integral_cost = integral_all[s_index]
        integral_cost = integral_cost / (s_index + 1).to(dtype)
        integral_cost = integral_cost * valid_boundary.to(dtype)

        # if max_index == -1, we return 0
        out = integral_between + integral_cost
        return out


class SplineWeightNetwork(torch.nn.Module):
    """
    Time-only weight w(t) in (0, 1), using spline interpolation.

    Supports:
        - linear_interp1d
        - cubic_interp1d

    Expected convention:
        query_t: (S, 1)
        returns: (S, 1)

    Internal parameterization:
        - fixed knot locations t_knots: (K,)
        - learnable knot logits: (K, 1)
        - w(t) = sigmoid(interp(t))
    """

    def __init__(
            self,
            num_knots: int = 25,
            t_min: float = 0.0,
            t_max: float = 1.0,
            init_w: float = 0.,
            spline_type: str = "linear",  # "linear" or "cubic"
    ):
        super().__init__()

        assert num_knots >= 2
        assert t_max > t_min
        assert 0.0 < init_w < 1.0  # 0 : full GSBM, 1 : full TSBM
        assert spline_type in {"linear", "cubic"}

        self.num_knots = num_knots
        self.t_min = t_min
        self.t_max = t_max
        self.spline_type = spline_type

        # Knot times: shape (K,)
        t_base = torch.linspace(t_min, t_max, num_knots)
        self.register_buffer("t_base", t_base)

        # Learnable knot values in logit space: shape (K, 1)
        init_logit = torch.logit(torch.tensor(init_w))
        self.logit_base = torch.nn.Parameter(
            torch.full((num_knots, 1), init_logit)
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s: query times, shape (S, 1)

        Returns:
            w(s): shape (S, 1)
        """
        K = self.num_knots

        # Broadcast to use built-in functions
        t = self.t_base[:, None]
        xt = self.logit_base[:, None, :]
        mask = torch.ones(K, 1, dtype=torch.bool, device=s.device)

        if self.spline_type == "linear":
            g = linear_interp1d(t=t, xt=xt, mask=mask, s=s)  # (S, 1, 1)
        else:
            g = cubic_interp1d(t=t, xt=xt, mask=mask, s=s)  # (S, 1, 1)
        g = g.squeeze(1)

        return torch.sigmoid(g)
