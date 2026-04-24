import time
import os, sys
import matplotlib.pyplot as plt
from matplotlib import colormaps as cm
from matplotlib.patches import Circle, Ellipse, Rectangle
from PIL import Image
from ..data.metrics import *
from ..data.utils import GaussianSB, QuadraticCondDistr
from ..sde.diffusion_bridge import Twisted_BM
from ..state_cost import obstacle_cfg_stunnel, obstacle_cfg_gmm, obstacle_cfg_vneck, obstacle_cfg_drunken_spider

# matplotlib.use('Agg')
DPI = 200
CMAP = "Spectral"
fontsize = 10
plt.rcParams.update({"font.size": fontsize})

cpuize = lambda t: t.cpu() if isinstance(t, torch.Tensor) else t

batched_cov = torch.func.vmap(lambda x, y: torch.matmul(x.unsqueeze(0).mT, y.unsqueeze(0)))


def fit_pca_2d(x):
    x=x.detach().float().cpu()
    mean=x.mean(dim=0)
    _,_, vh=torch.linalg.svd(x-mean, full_matrices=False)
    components=vh[:2]
    return(mean, components)

def apply_pca_2d(x, mean, components):
    mean = mean.to(device=x.device, dtype=x.dtype)
    components=components.to(device=x.device, dtype=x.dtype)
    return (x-mean)@components.t()

def get_fig_axes(ncol, nrow=1, ax_length_in=2.0, lim_x_up=None, lim_x_down=None, lim_y_up=None, lim_y_down=None):
    figsize = (ncol * ax_length_in, nrow * ax_length_in)
    fig = plt.figure(figsize=figsize)
    axes = fig.subplots(nrow, ncol)

    if (lim_x_down is not None) and (lim_x_up is not None) and (lim_y_down is not None) and (lim_y_up is not None):
        axs = [axes] if nrow == 1 and ncol == 1 else axes.reshape(-1)
        for ax in axs:
            ax.set(xlim=[lim_x_down, lim_x_up], ylim=[lim_y_down, lim_y_up])

    return fig, axes


def get_colors(n_snapshot, start=0., end=1.0, cmap=CMAP):
    cm1 = cm.get_cmap(cmap)
    colors = cm1(np.linspace(start, end, n_snapshot))
    return colors


def save_fig(save_dir, name, pdf=False):
    plt.tight_layout()
    if pdf:
        path = os.path.join(save_dir, f"{name}.pdf")
        plt.savefig(path)
    else:
        path = os.path.join(save_dir, f"{name}.png")
        plt.savefig(path, dpi=DPI)
    plt.close()
    return path

import torch


@torch.no_grad()
def plot_2D_scatter(ax, x, label=None, s=2, c=None, color=None, zorder=0, marker=None, title=None, alpha=1.0, pca=None):
    """
    x: (B, D)

    Only plot the first two coordinates.
    """
    if pca is None: # projection on the first 2 coordinates
        x = x[:, :2]
    else:
        mean, components= pca
        x=apply_pca_2d(x, mean, components)
    
    x=cpuize(x)
    ax.scatter(x[:, 0], x[:, 1], s=s, c=c, color=color, marker=marker, zorder=zorder, alpha=alpha, label=label)
    if title:
        ax.set_title(title)
    if label:
        ax.legend(loc="upper right")


def make_gif(plot_paths, output_directory='./gif', gif_name='gif'):
    frames = [Image.open(fn) for fn in plot_paths]

    frames[0].save(os.path.join(output_directory, f'{gif_name}.gif'),
                   format='GIF',
                   append_images=frames[1:],
                   save_all=True,
                   duration=200,
                   loop=0)


class Plotter(object):

    def __init__(self, imf, args, im_dir='./im', gif_dir='./gif'):
        self.imf = imf
        self.args = args
        self.negative_cost = False

        # to see if we have a zero cost potential to plot the KL
        V = self.imf.V
        self.has_exact_bb_reference = (self.args.cost_name == "zero"
                                       or (hasattr(V, "attr") and hasattr(V, "ent") and hasattr(V, "cgst") and abs(float(V.attr)) < 1e-12 and abs(float(V.ent)) < 1e-12 and abs(float(V.cgst)) < 1e-12))

        self.make_gif = self.args.make_gif
        self.plot_boundary = self.args.plot_boundary

        self.plot_npar = self.imf.plot_npar
        self.sde_ts = self.imf.test_sde_ts
        self.N = self.imf.test_N
        self.T = self.args.T
        self.sigma = self.args.sigma

        if self.imf.accelerator.is_main_process:
            os.makedirs(im_dir, exist_ok=True)
            os.makedirs(gif_dir, exist_ok=True)

        self.im_dir = im_dir
        self.gif_dir = gif_dir
        if 'lim' in self.args.plot:
            self.lim_x_up = self.args.plot.lim
            self.lim_x_down = -self.args.plot.lim
            self.lim_y_up = self.args.plot.lim
            self.lim_y_down = -self.args.plot.lim
        else:
            self.lim_x_up = self.args.plot.lim_x_up
            self.lim_x_down = self.args.plot.lim_x_down
            self.lim_y_up = self.args.plot.lim_y_up
            self.lim_y_down = self.args.plot.lim_y_down

        self.metrics_dict = {}
        self.dir_to_target = {'f': 'final', 'b': 'init'}
        self.dir_to_start = {'f': 'init', 'b': 'final'}

        self.build_target_data_dict()

        self.log_num_times = self.args.log_num_times
        self.log_num_times = min(self.log_num_times, self.N + 1)
        assert self.log_num_times > 1
        # we keep at least init and final iterates
        self.id_to_log = torch.linspace(0, self.N, self.log_num_times).long()
        # ids to save from the Langevin sampler

        self.plot_num_times = self.args.plot_num_times
        self.plot_num_times = min(self.plot_num_times, self.log_num_times)
        assert self.args.plot_num_times > 1
        # we keep at least init and final iterates
        self.id_to_plot = np.linspace(0, self.log_num_times - 1, self.plot_num_times).astype(int)
        # ids to save from the log trajectory

        self.path_metric_keys = None

        self.plot_projection = self.args.plot.get(
            "projection",
            "pca" if self.args.dim > 2 else "first2",
        )

        self.plot_pca = None
        if self.args.dim > 2 and self.plot_projection == "pca":
            x0 = self.imf.init_ds.tensors[0]
            x1 = self.imf.final_ds.tensors[0]
            self.plot_pca = fit_pca_2d(torch.cat([x0, x1], dim=0))

    def __call__(self, i, n, fb):
        out = {}
        self.step = self.imf.compute_current_step(i, n)

        if self.imf.accelerator.is_main_process:
            out['fb'] = fb
            out['imf_iter'] = n

        x_target = self.target_data[fb]
        dl_start = self.imf.save_dls_dict[self.dir_to_start[fb]]
        init_path_metrics = self.get_init_path_metrics()

        # Generate trajectories and path metrics
        x_start, x_tot, ts, path_metrics = self.generate_sequence_joint(dl_start, fb, init_path_metrics)
        out.update(path_metrics)

        # Compute boundary metrics
        boundary_metrics = self.compute_boundary_metrics(x_tot[-1], x_target, fb)
        out.update(boundary_metrics)

        # Save trajectory plot
        if self.imf.accelerator.is_main_process:
            self.plot_sequence_joint(x_tot[:, :self.plot_npar], ts, x_target[:self.plot_npar], i, n, fb)

            if fb == "f":
                x0 = x_start[:self.plot_npar]
                x1 = self.target_data["f"][:self.plot_npar]
                xf = x_tot[:, :self.plot_npar]
                self.plot_final_sde_bb_check(x0, x1, xf, ts, i, n)

        torch.cuda.empty_cache()
        return out

    def build_target_data_dict(self):
        """Transforms the save dataloaders into tensors."""
        self.target_data = {}
        for dir, target in self.dir_to_target.items():
            dl = self.imf.save_dls_dict[target]
            all_batch_x = []
            for batch_x_ in dl:
                gather_batch_x = self.imf.accelerator.gather(batch_x_[0])
                all_batch_x.append(gather_batch_x.cpu())
            all_batch_x = torch.cat(all_batch_x, dim=0)
            self.target_data[dir] = all_batch_x

    def generate_sequence_joint(self, dl, fb, init_path_metrics):

        all_batch_x = []
        all_x_tot = []
        times = []
        all_metric_results = {}
        path_metrics = init_path_metrics
        ts = None

        for batch_x_ in dl:
            start = time.time()
            batch_x = batch_x_[0]

            with torch.no_grad():
                sample_net = self.imf.get_sample_net(fb)
                all_x, all_pred, ts = self.imf.langevin.sample_sde(batch_x, sample_net, fb, self.sde_ts,
                                                                   self.id_to_log, save_pred=True)
                path_metrics = self.update_path_metrics(all_x, all_pred, ts, path_metrics)
                stop = time.time()
                times.append(stop - start)

                gather_batch_x = self.imf.accelerator.gather(batch_x)

                all_batch_x.append(gather_batch_x.cpu())
                all_x_tot.append(all_x.cpu())

        all_batch_x = torch.cat(all_batch_x, dim=0)
        all_x_tot = torch.cat(all_x_tot, dim=0)

        shape_len = len(all_x_tot.shape)
        all_x_tot = all_x_tot.permute(1, 0, *list(range(2, shape_len)))

        path_metrics = average_all_metrics(path_metrics)

        all_metric_results['batch_sample_time'] = np.mean(times)
        all_metric_results.update(path_metrics)

        return all_batch_x, all_x_tot, ts, all_metric_results

    def get_init_path_metrics(self):
        assert self.path_metric_keys is not None
        metric_dict = {}
        for key in self.path_metric_keys:
            metric_dict[key] = []
        return metric_dict

    def update_path_metrics(self, all_x, all_pred, ts, path_metrics):
        new_path_metrics = self.compute_path_metrics(all_x, all_pred, ts)
        return add_metric_to_metric_list(path_metrics, new_path_metrics)

    def compute_boundary_metrics(self, x_sample, x_target, fb):
        metrics = dict()
        target = self.dir_to_target[fb]
        metrics.update(compute_distance_boundary_metrics(x_sample, x_target, target))

        target_mean = x_target.mean(dim=0)
        target_var = x_target.var(dim=0)
        sample_mean = x_sample.mean(dim=0)
        sample_var = x_sample.var(dim=0)

        metrics["error_L2_mean_" + target] = ((sample_mean - target_mean) ** 2).sum().item()
        metrics["error_L2_var_" + target] = ((sample_var - target_var) ** 2).sum().item()
        return metrics

    def compute_path_metrics(self, all_x, all_pred, ts):
        raise NotImplementedError

    def plot_state_cost(self, ax, give_label=True):
        raise NotImplementedError

    def plot_sequence_joint(self, all_x_plot, ts, x_target, i, n, fb, ground_truth=False):
        """
        all_x_plot: (log_num_times, plot_npar, D)
        ts: (log_num_times,)
        x_target: (plot_npar, D)
        """
        if ground_truth:
            name = 'ground_truth_' + fb
        else:
            name = 'imf_iter_' + str(n) + fb + '_inner_iter_' + str(i)
        im_dir = os.path.join(self.im_dir, name)
        gif_dir = self.gif_dir

        os.makedirs(im_dir, exist_ok=True)
        os.makedirs(gif_dir, exist_ok=True)

        x_plot = all_x_plot[self.id_to_plot]
        t_plot = ts[self.id_to_plot]
        colors_plot = get_colors(self.plot_num_times)
        if fb == 'b':
            colors_plot = np.flip(colors_plot, axis=0)

        # Plot the full trajectory with target
        fig, ax = get_fig_axes(ncol=1, nrow=1, ax_length_in=5, lim_x_up=self.lim_x_up, lim_x_down=self.lim_x_down,
                               lim_y_up=self.lim_y_up, lim_y_down=self.lim_y_down)
        self.plot_state_cost(ax)
        for j in range(self.plot_num_times):
            plot_2D_scatter(ax, x_plot[j], color=colors_plot[j], pca=self.plot_pca)
        if self.plot_boundary:
            target_label = r'Target: $\pi_T$' if fb == 'f' else r'Target: $\pi_0$'
            plot_2D_scatter(ax, x_target, marker="x", color='black', label=target_label, pca=self.plot_pca)
        ax.set_title('Full trajectory: direction ' + fb)
        save_fig(im_dir, 'full_traj')

        if self.make_gif:
            # Plot each time and make gif
            plot_paths = []
            for j in range(self.plot_num_times):
                fig, ax = get_fig_axes(ncol=1, nrow=1, ax_length_in=5, lim_x_up=self.lim_x_up,
                                       lim_x_down=self.lim_x_down, lim_y_up=self.lim_y_up, lim_y_down=self.lim_y_down)
                self.plot_state_cost(ax)
                plot_2D_scatter(ax, x_plot[j], color=colors_plot[j],
                                title=f"Step {j + 1}/{self.plot_num_times}, t={t_plot[j]:.2f}", pca=self.plot_pca)
                if self.plot_boundary:
                    target_label = r'Target: $\pi_T$' if fb == 'f' else r'Target: $\pi_0$'
                    plot_2D_scatter(ax, x_target, marker="x", color='black', label=target_label, pca=self.plot_pca)
                path = save_fig(im_dir, f"step_{j}")
                plot_paths.append(path)

            make_gif(plot_paths, output_directory=gif_dir, gif_name=name)

    @torch.no_grad()
    def plot_final_sde_bb_check(self, x0, x1, xf, ts, i, n):
        """
        x0: (B, D), initial samples
        x1: (B, D), paired final samples
        xf: (L, B, D), learned forward SDE samples in increasing time
        ts: (L,), increasing times
        """
        if not self.has_exact_bb_reference:
            return

        device = self.imf.device
        x0 = x0.to(device)
        x1 = x1.to(device)
        xf = xf.to(device)
        ts = ts.to(device)

        sample_net_b = self.imf.get_sample_net("b")

        xb, _, ts_b = self.imf.langevin.sample_sde(x1, sample_net_b, "b",self.sde_ts,self.id_to_log,save_pred=False, )

        # sample_sde gives backward logs in backward-time order; sort them by absolute time.
        sort_b = torch.argsort(ts_b)
        ts_b = ts_b[sort_b]
        xb = xb[:, sort_b]          # (B, L, D)

        assert torch.allclose(ts, ts_b, atol=1e-6), (ts, ts_b)

        # Ensure xf has shape (B, L, D)
        if xf.shape[0] == len(ts):
            xf = xf.permute(1, 0, 2)
        elif xf.shape[1] == len(ts):
            pass
        else:
            raise ValueError(f"Unexpected xf shape {xf.shape} for len(ts)={len(ts)}")

        bb_mean, bb_var = brownian_bridge_marginal_mean_var(x0, x1, ts, self.sigma, self.T)

        kl_f_bb = []
        kl_b_bb = []
        mean_err_f_bb = []
        mean_err_b_bb = []
        var_err_f_bb = []
        var_err_b_bb = []

        for k in range(len(ts)):
            xfk = xf[:, k]
            xbk = xb[:, k]
            bb_mean_k = bb_mean[k]
            bb_var_k = bb_var[k]

            kl_f_bb.append(gaussian_kl_to_mean_var(xfk, bb_mean_k, bb_var_k).cpu())
            kl_b_bb.append(gaussian_kl_to_mean_var(xbk, bb_mean_k, bb_var_k).cpu())

            mean_err_f_bb.append(torch.linalg.norm(xfk.mean(0) - bb_mean_k).cpu())
            mean_err_b_bb.append(torch.linalg.norm(xbk.mean(0) - bb_mean_k).cpu())

            var_err_f_bb.append(torch.linalg.norm(
                xfk.var(0, unbiased=False) - bb_var_k
            ).cpu())
            var_err_b_bb.append(torch.linalg.norm(
                xbk.var(0, unbiased=False) - bb_var_k
            ).cpu())

        kl_f_bb = torch.stack(kl_f_bb)
        kl_b_bb = torch.stack(kl_b_bb)
        mean_err_f_bb = torch.stack(mean_err_f_bb)
        mean_err_b_bb = torch.stack(mean_err_b_bb)
        var_err_f_bb = torch.stack(var_err_f_bb)
        var_err_b_bb = torch.stack(var_err_b_bb)

        im_dir = os.path.join(self.im_dir, f"imf_iter_{n}_final_sde_bb_check")
        os.makedirs(im_dir, exist_ok=True)

        ts_cpu = ts.cpu()
        fig, axs = get_fig_axes(ncol=4, ax_length_in=2.5)

        axs[0].plot(ts_cpu, kl_f_bb)
        axs[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
        axs[0].set_title(r"$\mathrm{KL}(q_f \| BB)$")

        axs[1].plot(ts_cpu, kl_b_bb)
        axs[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
        axs[1].set_title(r"$\mathrm{KL}(q_b \| BB)$")

        axs[2].plot(ts_cpu, mean_err_f_bb, label="f")
        axs[2].plot(ts_cpu, mean_err_b_bb, label="b")
        axs[2].axhline(0.0, color="black", linestyle="--", linewidth=1)
        axs[2].set_title(r"$\|\mu - \mu_{BB}\|$")
        axs[2].legend()

        axs[3].plot(ts_cpu, var_err_f_bb, label="f")
        axs[3].plot(ts_cpu, var_err_b_bb, label="b")
        axs[3].axhline(0.0, color="black", linestyle="--", linewidth=1)
        axs[3].set_title(r"$\|var - var_{BB}\|$")
        axs[3].legend()

        save_fig(im_dir, f"step_{i}")


    @torch.no_grad()
    def plot_gpath_2d(self, vi_results, n, fb, index_batch, cmap='Greens'):
        """
        - vi_results: dict -> all on cpu
            - init_mean: (B, T_mean, D)
            - init_gamma: (B, T_std, 1)
            - final_mean: (B, T_mean, D)
            - final_gamma: (B, T_std, 1)
            - gpath
            - losses: list
        """
        name = 'imf_iter_' + str(n) + fb + '_cache'
        im_dir = os.path.join(self.im_dir, name)
        os.makedirs(im_dir, exist_ok=True)

        fig, axs = get_fig_axes(ncol=5, ax_length_in=2.5, lim_x_up=self.lim_x_up, lim_x_down=self.lim_x_down,
                                lim_y_up=self.lim_y_up, lim_y_down=self.lim_y_down)
        for ax in [axs[0], axs[1], axs[4]]:
            self.plot_state_cost(ax, give_label=False)
        for ax in [axs[2], axs[3]]:
            ax.relim()
            ax.autoscale()

        B, T, D = vi_results["init_mean"].shape

        ## Plot mean & std (only the first pair)
        colors = get_colors(T, start=0.2, end=0.8, cmap=cmap)
        plot_2D_scatter(axs[0], vi_results["init_mean"][0], c=colors, title="Mean: init", pca=self.plot_pca)
        plot_2D_scatter(axs[1], vi_results["final_mean"][0], c=colors, title="Mean: optimized", pca=self.plot_pca)
        axs[2].plot(vi_results["gpath"].gamma.t, vi_results["init_gamma"][0], "-x")
        axs[2].plot(vi_results["gpath"].gamma.t, vi_results["final_gamma"][0], "-x")
        axs[2].set_xlabel('Control times')
        axs[2].set_title(r"Std: init vs optimized")

        ## Plot loss
        losses = vi_results["losses"]
        axs[3].plot(losses)
        axs[3].set_xlabel('Nb of iterations')
        if not self.negative_cost:
            axs[3].set_yscale('log')
        axs[3].set_title(f"Spline Loss")

        ## Plot marginal xt
        mB, S, N = 512, 10, 64
        colors = get_colors(S, start=0.2, end=0.8, cmap="Greens")
        with torch.no_grad():
            xt = vi_results["gpath"].sample_xt(torch.linspace(0, self.T, S), N=N)  # (B, N, S, D)
            xt = xt.permute(2, 0, 1, 3).reshape(S, B * N, D)
        for i, x in enumerate(xt):
            rand_idx = torch.randperm(B * N)[:64]
            plot_2D_scatter(axs[4], x[rand_idx], color=colors[i], s=1, pca=self.plot_pca)
        axs[4].set_title(r"Optimized $X_t$")

        save_fig(im_dir, f'spline_optimization_batch_{index_batch + 1}')


class AllTimeStateCostPlotter(Plotter):
    def __init__(self, imf, args, im_dir='./im', gif_dir='./gif'):
        super().__init__(imf, args, im_dir, gif_dir)
        self.V = self.imf.V
        self.path_metric_keys = ['control_cost', 'state_cost', 'total_cost']
        self.cost_name = self.args.cost_name
        if 'crowd_navig_cost' in args:
            if args.crowd_navig_cost.ent > 0.: self.negative_cost = True

    def plot_state_cost(self, ax, give_label=True, zorder=0):
        if self.cost_name == "gmm":
            centers, radius = obstacle_cfg_gmm()
            for c in centers:
                circle = Circle(xy=np.array(c[:2]), radius=radius, zorder=zorder)

                ax.add_artist(circle)
                circle.set_clip_box(ax.bbox)
                circle.set_facecolor("darkgray")
                circle.set_edgecolor(None)

        elif self.cost_name == "vneck":
            c_sq, coef = obstacle_cfg_vneck()
            x = np.linspace(-6, 6, 100)
            y1 = np.sqrt(c_sq + coef * np.square(x))
            y2 = np.ones_like(x) * y1[0]

            ax.fill_between(x, y1, y2, color="darkgray", edgecolor=None, zorder=zorder)
            ax.fill_between(x, -y1, -y2, color="darkgray", edgecolor=None, zorder=zorder)

        elif self.cost_name == "stunnel":
            a, b, cc, centers = obstacle_cfg_stunnel(self.args.dim)

            centers_tensor = torch.as_tensor(centers, dtype=torch.float32)

            if self.plot_pca is not None:
                centers_2d = apply_pca_2d(centers_tensor, *self.plot_pca).cpu().numpy()
            else:
                centers_2d = centers_tensor[:, :2].cpu().numpy()

            for c in centers_2d:
                elp = Ellipse(
                    xy=np.array(c),
                    width=2 * np.sqrt(cc / a),
                    height=2 * np.sqrt(cc / b),
                    zorder=zorder,
                )

                ax.add_artist(elp)
                elp.set_clip_box(ax.bbox)
                elp.set_facecolor("darkgray")
                elp.set_edgecolor(None)


        elif self.cost_name == "drunken_spider":
            xys, widths, heights = obstacle_cfg_drunken_spider()

            for xy, width, height in zip(xys, widths, heights):
                rec = Rectangle(xy=xy, width=width, height=height, zorder=0)
                ax.add_artist(rec)
                rec.set_clip_box(ax.bbox)
                rec.set_facecolor("darkgray")
                rec.set_edgecolor(None)

    def compute_path_metrics(self, all_x, all_pred, ts):
        """
        all_x: (B,T,D)
        all_pred: (B,T,D)
        ts: (T,)
        """
        return compute_kl_path_metric(all_x, all_pred, ts, self.V)


class SparseTimeStateCostPlotter(Plotter):
    def __init__(self, imf, args, im_dir='./im', gif_dir='./gif'):
        super().__init__(imf, args, im_dir, gif_dir)
        self.path_metric_keys = ['control_cost', 'state_cost', 'total_cost']
        self.V = self.imf.V

    def plot_state_cost(self, ax, give_label=True):
        colors = get_colors(self.V.K, start=0.2, end=0.8, cmap='cool')
        for i, (t, y) in enumerate(zip(self.V.y_times, self.V.y_list)):
            label = f'Prior samples: t={t.item():.2f}' if give_label else None
            plot_2D_scatter(ax, y, color=colors[i], marker='*', label=label, s=25, alpha=0.5, pca=self.plot_pca)

    def compute_path_metrics(self, all_x, all_pred, ts):
        """
        all_x: (B,T,D)
        all_pred: (B,T,D)
        ts: (T,)
        """
        return compute_kl_path_metric_discrete(all_x, all_pred, ts, self.V)


class GaussianSBPlotter(SparseTimeStateCostPlotter):
    def __init__(self, imf, args, im_dir='./im', gif_dir='./gif'):
        super().__init__(imf, args, im_dir, gif_dir)
        self.path_metric_keys = ['gaussian_kl_mean', 'error_cov', 'control_cost', 'state_cost', 'total_cost']

        assert self.V.K == 1, 'The Gaussian SB setting is only valid with one set of prior samples.'
        self.t_sample = self.V.y_times[0].item()
        self.y = self.V.y_list[0]
        self.cost_std = self.V.cost_std

        self.bridge = GaussianSB(args, self.t_sample, self.cost_std, self.y)
        self.cov_0_T = self.bridge.cov_0_T

        self.langevin = Twisted_BM(self.T, self.sigma, (self.args.dim,), self.args.loss_param, self.args.device)

        # plotting the ground truth
        print('Plotting ground truth...')
        # self.plot_ground_truth('f')
        # self.plot_ground_truth('b')
        print('Plotting ground truth: DONE')

    def compute_path_metrics(self, all_x, all_pred, ts):
        """
        - all_x: (B, T, D)
        - all_pred: (B, T, D)
        - ts: (T,)
        """
        B, T, D = all_x.shape

        # Gaussian KL metric averaged on timesteps ts
        sample_means = all_x.mean(dim=0)
        sample_vars = all_x.var(dim=0)

        true_mean_and_vars = self.bridge.get_SB_means_and_vars(ts)
        true_means = true_mean_and_vars['means']
        true_vars = true_mean_and_vars['vars']

        metrics = compute_gaussian_kl_metric(sample_means, sample_vars, true_means, true_vars, ts)

        # Error on covariance between init and final
        x0, x1 = all_x[:, 0], all_x[:, 1]
        x0_, x1_ = x0 - x0.mean(dim=0), x1 - x1.mean(dim=0)
        sample_cov = batched_cov(x0_, x1_).sum(dim=0) / (B - 1)
        metrics["error_cov"] = ((sample_cov - self.cov_0_T) ** 2).sum().item()

        # Path metrics
        metrics.update(compute_kl_path_metric_discrete(all_x, all_pred, ts, self.V))
        return metrics

    def plot_ground_truth(self, fb):
        dl_start = self.imf.save_dls_dict[self.dir_to_start[fb]]
        iter_dl_start = iter(dl_start)
        x_start = next(iter_dl_start)[0]

        if fb == 'f':
            x_final = self.bridge.sample_x1_given_x0(x_start)
            x0, x1 = x_start, x_final
        else:
            x_final = self.bridge.sample_x0_given_x1(x_start)
            x0, x1 = x_final, x_start

        twisted_BB = QuadraticCondDistr(self.T, self.sigma, self.cost_std, self.t_sample,
                                        self.y, x0, x1)
        eval_sde_drift = twisted_BB.eval_sde_drift_forward if fb == 'f' else twisted_BB.eval_sde_drift_backward

        all_x, _, ts = self.langevin.sample_sde(x_start, eval_sde_drift, fb, self.sde_ts, self.id_to_log)
        all_x = all_x.permute(1, 0, 2)

        if self.imf.accelerator.is_main_process:
            self.plot_sequence_joint(all_x[:, :self.plot_npar], ts, x_final[:self.plot_npar], 0, 0, fb,
                                     ground_truth=True)
