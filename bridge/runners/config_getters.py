import torch
import hydra
from omegaconf import OmegaConf
import numpy as np
from ..models import *
from ..data.utils import Gaussian, GaussianMixture
from ..state_cost import ZeroStateCost, CrowdNavStateCost, QuadraticStateCost, KLStateCost, TrajNetPotential
from .plotters import *
from torch.utils.data import TensorDataset
import os
from .logger import CSVLogger, WandbLogger, Logger


def worker_init_fn(worker_id):
    np.random.seed(worker_id)
    torch.manual_seed(worker_id)
    torch.cuda.manual_seed_all(worker_id)


def get_plotter(runner, args):
    state_cost_tag = getattr(args, COST_NAME)
    if state_cost_tag in [ZERO, GMM, STUNNEL, VNECK, DRUNKEN_SPIDER]:
        return AllTimeStateCostPlotter(runner, args)
    elif state_cost_tag == QUADRATIC:
        if args.quad_cost.compute_ground_truth:
            return GaussianSBPlotter(runner, args)
        else:
            return SparseTimeStateCostPlotter(runner, args)
    elif state_cost_tag == KL_div or state_cost_tag==TRAJ_NET:
        return SparseTimeStateCostPlotter(runner, args)




# State cost
# --------------------------------------------------------------------------------
COST_NAME = 'cost_name'
ZERO = 'zero'
GMM = 'gmm'
STUNNEL = 'stunnel'
VNECK = 'vneck'
DRUNKEN_SPIDER = 'drunken_spider'
QUADRATIC = 'quadratic'
KL_div = 'kl_div'
TRAJ_NET = 'traj_net'


def get_state_cost(args):
    state_cost_tag = getattr(args, COST_NAME)
    if state_cost_tag == ZERO:
        V = ZeroStateCost()
        V.max_t_cost = args.T
        V.min_t_cost = 0.
    elif state_cost_tag == QUADRATIC:
        V = QuadraticStateCost(dim=args.dim,
                               t_final=args.T,
                               cost_std=args.quad_cost.cost_std,
                               y_times=args.quad_cost.y_times,
                               device=args.device,
                               y_cfg=args.quad_cost.y_cfg,
                               attr=args.quad_cost.attr,
                               ent=args.quad_cost.ent,
                               cgst=args.quad_cost.cgst,
                               num_s_per_t=args.num_s_per_t
                               )
        V.max_t_cost = args.max_t_cost
        V.min_t_cost = args.min_t_cost
    elif state_cost_tag in [GMM, STUNNEL, VNECK, DRUNKEN_SPIDER]:
        V = CrowdNavStateCost(cost_name=state_cost_tag,
                              obs=args.crowd_navig_cost.obs,
                              ent=args.crowd_navig_cost.ent,
                              cgst=args.crowd_navig_cost.cgst,
                              num_s_per_t=args.num_s_per_t)
        V.max_t_cost = args.max_t_cost
        V.min_t_cost = args.min_t_cost
    elif state_cost_tag == KL_div:
        V = KLStateCost(
            dim=args.dim,
            t_final=args.T,
            kernel_std=args.kl_div.kernel_std,
            y_times=args.kl_div.y_times,
            device=args.device,
            data_path=(
                hydra.utils.to_absolute_path(args.kl_div.data_path)
                if args.kl_div.get("data_path", None) is not None
                else None ),
            y_cfg=args.kl_div.get("y_cfg", None),
            attr=args.kl_div.attr,
            ent=args.kl_div.ent,
            cgst=args.kl_div.cgst,
            num_s_per_t=args.num_s_per_t,
            max_points_per_time=args.kl_div.max_points_per_time,
            obs_chunk_size=args.kl_div.obs_chunk_size,
            seed=args.seed,
            include_constants=args.kl_div.include_constants,
            obs_keys=args.kl_div.get("obs_keys", None),
        )
        V.max_t_cost = args.T
        V.min_t_cost = 0.
    
    elif state_cost_tag == TRAJ_NET:
        V = TrajNetPotential(
            dim=args.dim,
            t_final=args.T,
            h=args.traj_net.h,
            beta=args.traj_net.beta,
            amp=args.traj_net.get("weight", args.traj_net.get("amp", 1.0)),
            device=args.device,
            data_path=(
                hydra.utils.to_absolute_path(args.traj_net.data_path)
                if args.traj_net.get("data_path", None) is not None
                else None
            ),
            obs_list=None,
            y_cfg=args.traj_net.get("y_cfg", None),
            y_times=args.traj_net.y_times,
            ratio_obs=args.traj_net.get("ratio_obs", None),
            neighbor_order=args.traj_net.get("neighbor_order", 4),
            obs_keys=args.traj_net.get("obs_keys", None),
            include_endpoints=args.traj_net.get("include_endpoints", False),
            obs_chunk_size=args.traj_net.get("obs_chunk_size", 1024),
            seed=args.seed,
        )
        V.max_t_cost = args.max_t_cost
        V.min_t_cost = args.min_t_cost


    return V


# Model
# --------------------------------------------------------------------------------

MODEL = 'Model'
BASIC_MLP = 'Basic'

def get_control_variate_model(args):
    return ControlVariateNetwork(num_hidden_layers=args.control_variate.num_hidden_layers,
                                 time_embed_dim=args.control_variate.time_embed_dim,
                                 t_final=args.T,
                                 degree=args.control_variate.degree,
                                 )


def get_model(args, fb=None, shared_fb_embedding=None):
    model_tag = getattr(args, MODEL)

    if model_tag == BASIC_MLP:
        shared_score = bool(
            getattr(args, "shared_fb_embedding", False)
            if shared_fb_embedding is None
            else shared_fb_embedding
        )
        net = ScoreNetwork(
            data_dim=args.dim,
            hidden_dim=args.model.hidden_dim,
            num_hidden_layers=args.model.num_hidden_layers,
            time_embed_dim=args.model.time_embed_dim,
            activate_final=args.model.activate_final,
            t_final=args.T,
            shared_fb_embedding=shared_score,
        )

        control_variate_net = get_control_variate_model(args)

    return net, control_variate_net


# Optimizer
# --------------------------------------------------------------------------------

def get_optimizer(net, cv_net, args):
    sbm_lr = args.sbm_lr
    cv_lr = args.cv_lr
    weight_decay = float(getattr(args, "weight_decay", 0.0))

    optimizer_args = [
        {"params": net.parameters(), "lr": sbm_lr, "weight_decay": weight_decay},
    ]
    if cv_net is not None:
        optimizer_args.append({"params": cv_net.parameters(), "lr": cv_lr})
    return torch.optim.Adam(optimizer_args)


# Dataset
# --------------------------------------------------------------------------------

DATASET = 'data_name'
DATASET_GAUSSIAN = 'gaussian'
DATASET_GMM = 'gmm'

DATASET_EB_NPZ = 'eb_npz'

def _sample_rows(x, n, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    if x.shape[0] >= n:
        idx = torch.randperm(x.shape[0], generator=g)[:n]
    else:
        idx = torch.randint(0, x.shape[0], (n,), generator=g)
    return x[idx]

def _split_train_test_rows(x, train_n, test_n, seed):
    train_n = int(train_n)
    test_n = int(test_n)

    g = torch.Generator()
    g.manual_seed(seed)

    if x.shape[0] >= train_n + test_n:
        idx = torch.randperm(x.shape[0], generator=g)
        return x[idx[:train_n]], x[idx[train_n:train_n + test_n]]

    return (
        _sample_rows(x, train_n, seed),
        _sample_rows(x, test_n, seed + 1000),
    )

def get_train_and_test_datasets(args):
    #dataset_tag = getattr(args.dataset, DATASET)

    load_data = args.dataset.load_data
    data_dir = hydra.utils.to_absolute_path(args.paths.data_dir_name)

    # To support different tags 0 and 1 
    dataset_tag = getattr(args.dataset, DATASET, None)
    dataset_tag_0 = getattr(args.dataset, "data_name_0", dataset_tag)
    dataset_tag_1 = getattr(args.dataset, "data_name_1", dataset_tag)

    if dataset_tag_0 in [DATASET_GAUSSIAN, DATASET_GMM] and dataset_tag_1 in [DATASET_GAUSSIAN, DATASET_GMM]:
        Distr0 = Gaussian if dataset_tag_0 == DATASET_GAUSSIAN else GaussianMixture
        Distr1 = Gaussian if dataset_tag_1 == DATASET_GAUSSIAN else GaussianMixture

        shape_x = (args.dim,)

        generator = torch.Generator()
        generator.manual_seed(args.seed)
        p0 = Distr0(args.dataset.mu_0, args.dataset.var_0, device="cpu", generator=generator)

        generator = torch.Generator()
        generator.manual_seed(args.seed + 1)
        p1 = Distr1(args.dataset.mu_1, args.dataset.var_1, device="cpu", generator=generator)
        x0 = p0(args.dataset.dataset_size + args.dataset.test_dataset_size)
        init_ds = TensorDataset(x0[:args.dataset.dataset_size])
        test_init_ds = TensorDataset(x0[args.dataset.dataset_size:])

        x1 = p1(args.dataset.dataset_size + args.dataset.test_dataset_size)
        final_ds = TensorDataset(x1[:args.dataset.dataset_size])
        test_final_ds = TensorDataset(x1[args.dataset.dataset_size:])


    # GAUSSIAN/GAUSSIAN MIXTURE DATASET
    elif dataset_tag in [DATASET_GAUSSIAN, DATASET_GMM]:
        Distr = Gaussian if dataset_tag == DATASET_GAUSSIAN else GaussianMixture

        shape_x = (args.dim,)

        generator = torch.Generator()
        generator.manual_seed(args.seed)
        p0 = Distr(args.dataset.mu_0, args.dataset.var_0, device='cpu', generator=generator)
        x0 = p0(args.dataset.dataset_size + args.dataset.test_dataset_size)
        init_ds = TensorDataset(x0[:args.dataset.dataset_size])
        test_init_ds = TensorDataset(x0[args.dataset.dataset_size:])

        generator = torch.Generator()
        generator.manual_seed(args.seed + 1)
        p1 = Distr(args.dataset.mu_1, args.dataset.var_1, device='cpu', generator=generator)
        x1 = p1(args.dataset.dataset_size + args.dataset.test_dataset_size)
        final_ds = TensorDataset(x1[:args.dataset.dataset_size])
        test_final_ds = TensorDataset(x1[args.dataset.dataset_size:])

    elif dataset_tag == DATASET_EB_NPZ:
        payload = np.load(hydra.utils.to_absolute_path(args.dataset.npz_path), allow_pickle=False)
        shape_x = (args.dim,)

        train_n = args.dataset.dataset_size
        test_n = args.dataset.test_dataset_size

        if all(k in payload.files for k in ["x0_train", "x0_test", "xT_train", "xT_test"]):
            x0_train = torch.from_numpy(payload["x0_train"]).float()
            x0_test = torch.from_numpy(payload["x0_test"]).float()
            xT_train = torch.from_numpy(payload["xT_train"]).float()
            xT_test = torch.from_numpy(payload["xT_test"]).float()
        else:
            numeric_keys = sorted([k for k in payload.files if k.isdigit()], key=lambda k: int(k))
            if len(numeric_keys) < 2:
                raise ValueError(
                    "EB npz must either contain x0_train/x0_test/xT_train/xT_test "
                    "or numeric snapshot keys like '0', '1', ..., '4'."
                )

            boundary_keys = args.dataset.get("boundary_keys", None)
            if boundary_keys is None:
                start_key, end_key = numeric_keys[0], numeric_keys[-1]
            else:
                start_key, end_key = str(boundary_keys[0]), str(boundary_keys[1])

            x0_all = torch.from_numpy(payload[start_key]).float()
            xT_all = torch.from_numpy(payload[end_key]).float()

            x0_train, x0_test = _split_train_test_rows(x0_all, train_n, test_n, args.seed)
            xT_train, xT_test = _split_train_test_rows(xT_all, train_n, test_n, args.seed + 1)

        init_ds = TensorDataset(_sample_rows(x0_train, train_n, args.seed))
        final_ds = TensorDataset(_sample_rows(xT_train, train_n, args.seed + 1))
        test_init_ds = TensorDataset(_sample_rows(x0_test, test_n, args.seed + 2))
        test_final_ds = TensorDataset(_sample_rows(xT_test, test_n, args.seed + 3))


    return init_ds, final_ds, test_init_ds, test_final_ds, shape_x


# Logger
# --------------------------------------------------------------------------------

LOGGER = 'LOGGER'
CSV_TAG = 'CSV'
WANDB_TAG = 'Wandb'
NOLOG_TAG = 'NONE'


def get_logger(args, name):
    logger_tag = getattr(args, LOGGER)

    if logger_tag == CSV_TAG:
        kwargs = {'save_dir': args.CSV_log_dir, 'name': name, 'flush_logs_every_n_steps': 1}
        return CSVLogger(**kwargs)

    if logger_tag == WANDB_TAG:
        log_dir = os.getcwd()
        if not args.use_default_wandb_name:
            run_name = os.path.normpath(os.path.relpath(log_dir, os.path.join(
                hydra.utils.to_absolute_path(args.paths.experiments_dir_name), args.name))).replace("\\", "/")
        else:
            run_name = None
        data_tag = args.data.dataset
        config = OmegaConf.to_container(args, resolve=True)

        wandb_entity = os.environ['WANDB_ENTITY']
        assert len(wandb_entity) > 0, "WANDB_ENTITY not set"

        kwargs = {'name': run_name, 'project': 'tsbm_' + args.name, 'prefix': name, 'entity': wandb_entity,
                  'tags': [data_tag], 'config': config, 'id': str(args.wandb_id) if args.wandb_id is not None else None}
        return WandbLogger(**kwargs)

    if logger_tag == NOLOG_TAG:
        return Logger()
