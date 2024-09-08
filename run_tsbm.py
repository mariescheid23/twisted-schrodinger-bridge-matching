import torch
import hydra
import os

from bridge.trainer_tsbm import TSBM_Spline, DSBM
from bridge.runners.config_getters import get_train_and_test_datasets
from accelerate import Accelerator


def run(args):
    accelerator = Accelerator(cpu=args.device == 'cpu', split_batches=True)
    accelerator.print('Directory: ' + os.getcwd())

    init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size = get_train_and_test_datasets(args)
    if args.cost_name == 'zero':
        imf = DSBM(init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                   accelerator=accelerator)
    elif 'spline' in args:
        imf = TSBM_Spline(init_ds, final_ds, test_init_ds, test_init_size, test_final_ds, test_final_size, args,
                          accelerator=accelerator)
    accelerator.print(accelerator.state)
    accelerator.print(imf.net['f'])
    accelerator.print('Number of parameters:', sum(p.numel() for p in imf.net['f'].parameters() if p.requires_grad))
    imf.train()
