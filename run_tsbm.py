import torch
import hydra
import os

from bridge.trainer_tsbm import TSBM_Spline, TSBM_MCMC, DSBM
from bridge.runners.config_getters import get_train_and_test_datasets
from accelerate import Accelerator

ZERO_COST = 'zero'
SPLINE_SAMPLER = 'spline'
MCMC_SAMPLER = 'mcmc'


def run(args):
    accelerator = Accelerator(cpu=args.device == 'cpu', split_batches=True)
    accelerator.print('Directory: ' + os.getcwd())

    assert args.cond_sampler_name in [SPLINE_SAMPLER, MCMC_SAMPLER], 'The conditional sampler is not defined.'

    init_ds, final_ds, test_init_ds, test_final_ds, shape_x = get_train_and_test_datasets(args)
    assert len(init_ds) == len(final_ds), 'Test and final train datasets should be of same length.'
    assert len(test_init_ds) == len(test_final_ds), 'Test and final train datasets should be of same length.'

    if args.cost_name == ZERO_COST:
        imf = DSBM(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)
    elif args.cond_sampler_name == SPLINE_SAMPLER:
        imf = TSBM_Spline(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)
    elif args.cond_sampler_name == MCMC_SAMPLER:
        imf = TSBM_MCMC(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)

    accelerator.print(accelerator.state)
    accelerator.print(imf.net['f'])
    accelerator.print('Number of parameters:', sum(p.numel() for p in imf.net['f'].parameters() if p.requires_grad))
    imf.train()
