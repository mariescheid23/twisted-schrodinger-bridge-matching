import torch
import hydra
import os

from bridge.trainer_tsbm import TSBM_Spline, DSBM
from bridge.runners.config_getters import get_train_and_test_datasets
from accelerate import Accelerator

ZERO_COST = 'zero'
SPLINE_SAMPLER = 'spline'


def run(args):
    accelerator = Accelerator(cpu=args.device == 'cpu', split_batches=True)
    accelerator.print('Directory: ' + os.getcwd())

    assert args.cond_sampler_name == SPLINE_SAMPLER, 'The conditional sampler is not well defined.'

    init_ds, final_ds, test_init_ds, test_final_ds, shape_x = get_train_and_test_datasets(args)
    assert len(init_ds) == len(final_ds), 'Test and final train datasets should be of same length.'
    assert len(test_init_ds) == len(test_final_ds), 'Test and final train datasets should be of same length.'

    #if args.cost_name == ZERO_COST:
        #imf = DSBM(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)
    #else:
        #imf = TSBM_Spline(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)

    if args.cost_name == ZERO_COST and args.spline.vi_loss != "gsbm":
        imf = DSBM(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)
    else:
        imf = TSBM_Spline(init_ds, final_ds, test_init_ds, test_final_ds, shape_x, args, accelerator=accelerator)

    accelerator.print(accelerator.state)
    score_net = imf.net if imf.use_bidir else imf.net['f']

    accelerator.print(score_net)
    accelerator.print('Number of parameters for velocity drift:',
                      sum(p.numel() for p in score_net.parameters()) )

    if args.use_control_variate:
        cv_net = imf.cv_net['f']
        accelerator.print(cv_net)
        accelerator.print(
            'Number of parameters for control variate:',
            sum(p.numel() for p in cv_net.parameters())
        )
        
    imf.train()
