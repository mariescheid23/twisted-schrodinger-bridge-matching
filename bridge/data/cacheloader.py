from torch.utils.data import Dataset


class ZeroCostDataset(Dataset):
    def __init__(self, x0, x1, expand_factor=1):
        """
        x0: (B, D)
        x1: (B, D)
        """
        (B, D) = x0.shape
        assert x1.shape == (B, D)

        self.x0 = x0  # .detach().cpu().clone()
        self.x1 = x1  # .detach().cpu().clone()

        self.expand_factor = expand_factor

    def __len__(self):
        return self.x0.shape[0] * self.expand_factor

    def __getitem__(self, idx):
        _idx = idx % self.x0.shape[0]

        x0 = self.x0[_idx]
        x1 = self.x1[_idx]

        return {
            "x0": x0,
            "x1": x1,
        }


class SplineDataset(Dataset):
    def __init__(self, mean_xt, gamma_xs, F_grid_xs=None, expand_factor=1):
        """
        mean_xt: (B, T, D)
        gamma_xt: (B, S, 1)
        F_grid_xs: (B, G) or None
        """
        (B, T, D) = mean_xt.shape
        (B_, S, D_) = gamma_xs.shape
        assert T > 2 and S > 2
        assert B == B_ and D_ == 1

        self.mean_xt = mean_xt  # .detach().cpu().clone()
        self.gamma_xs = gamma_xs  # .detach().cpu().clone()
        self.F_grid_xs = F_grid_xs

        self.expand_factor = expand_factor

    def __len__(self):
        return self.mean_xt.shape[0] * self.expand_factor

    def __getitem__(self, idx):
        _idx = idx % self.mean_xt.shape[0]

        x0 = self.mean_xt[_idx, 0]
        x1 = self.mean_xt[_idx, -1]
        mean_xt = self.mean_xt[_idx]
        gamma_xs = self.gamma_xs[_idx]

        out = {
            "x0": x0,
            "x1": x1,
            "mean_xt": mean_xt,
            "gamma_xs": gamma_xs,
        }
        if self.F_grid_xs is not None:
            out["F_grid_xs"] = self.F_grid_xs[_idx]
        return out
