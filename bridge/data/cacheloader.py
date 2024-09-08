import time
import torch
from torch.utils.data import TensorDataset


def TSBM_CacheLoader(sample_direction, sample_net, indexes_to_save, init_dl, final_dl, num_batches, langevin, imf):
    """Returns a Dataset with evaluations of the SDE at the control points given by indexes_to_save."""
    start = time.time()
    all_traj = []

    for b in range(num_batches):

        batch_x = next(init_dl)[0] if sample_direction == "f" else next(final_dl)[0]

        with torch.no_grad():
            traj, _, _ = langevin.sample_sde(batch_x, sample_net, sample_direction, imf.N, imf.sde_ts, imf.dt,
                                             indexes_to_save)
            # put the traj forward in time
            if sample_direction == "b":
                traj = torch.flip(traj, dims=[1])

            # store traj
            all_traj.append(traj)

    all_traj = torch.cat(all_traj, dim=0)
    # size : cache_npar x len(indexes_to_save) x dim

    stop = time.time()
    imf.accelerator.print('Cache size: {0}'.format(all_traj.shape))
    imf.accelerator.print("Load time: {0}".format(stop - start))

    return TensorDataset(all_traj)
