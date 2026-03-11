# Twisted Schr&ouml;dinger Bridge Matching

This repository contains the `PyTorch` implementation for the submission Twisted Schr&ouml;dinger Bridge Matching.

## Mathematical framework

Throughout this work, we consider a time-dependent potential $V:[0,T]\times \mathbb{R}^d \to \mathbb{R}_+$,
**that is assumed to be continuously differentiable with respect to the position input**.

We propose solving two generalized versions of the Schrödinger Bridge problem:
- a continuous time version, where $V$ is assumed to be continuous with respect to time
$$
  \min_{u} \int_{0}^T \mathbb{E}[\frac{1}{2}\|u_t(X^u_t)\|^2 + V_t(X^u_t)] \mathrm{d}t \quad \text{such that } \mathrm{d}X_t^{u} = u_t(\mathrm{d}X_t^{u})\mathrm{d} t +  \sigma\mathrm{d}B_t,\, X_0^{u} \sim \mu,  \, X_T^{u} \sim \nu
$$
- a discrete time version, where $V$ is observed at $K$ sparse times, $K$ being relatively small
$$
  \min_{u} \int_{0}^T \mathbb{E}[\frac{1}{2}\|u_t(X^u_t)\|^2] \mathrm{d}t + \sum_{k=1}^K V_{t_k}(X^u_{t_k})\quad\text{such that } \mathrm{d}X_t^{u} = u_t(\mathrm{d}X_t^{u})\mathrm{d} t +  \sigma\mathrm{d}B_t,\, X_0^{u} \sim \mu,  \, X_T^{u} \sim \nu
$$

Here, $\mu$ and $\nu$ are prescribed marginal constraints on time interval $[0,T]$. 
If $V \equiv 0$, we return to the traditional SB problem in both cases. Applications of this SB formulation
include complex trajectory inference problems over population dynamics:
- in continuous time: $V$ can be a navigation state cost translating 
physical obstacles to avoid (in this case, independent of time), enhanced with an additional mean-field cost (entropy or congestion) involving the marginal $p^u_t$.
- in discrete time: $V$ can be a distance cost to snapshot data that we aim to be close to,
but that are too sparse to form a real dataset (and therefore cannot be used into multi-marginal SB framework). For instance, we may consider the quadratic cost: given a timestep $t_k$,
with observed data samples $\{y_m\}_{m=1}^M$, we consider the following cost
$$
V_{t_k}(x)= \frac{1}{M}\sum_{m=1}^M \frac{\|x-y_m\|^2}{2 \gamma^2}
$$
where $\gamma>0$ is a prescribed bandwidth. When taking $\gamma \to 0$, this forces trajectory alignment to the mean $\frac{1}{M}\sum_{m=1}^M y_m$.

## Description of the method

The idea of TSBM is to implement a rigorous IMF scheme to solve these two problems.
It builds upon the previous method GSBM (the code is [here](https://github.com/facebookresearch/generalized-schrodinger-bridge-matching/)) which only gives surrogates of the true IMF updates.
We assume access to training samples of the independent coupling between $\mu$ and $\nu$ at initialization, and 
we iterate over the two following steps for each direction (first, forward; then, backward; then, forward...):
1. *Reciprocal projection*: we learn a Gaussian stochastic interpolant batched on the pairs via a variational loss. Although we could use a neural network to model the mean (as a deformation of the linear interpolant),
we rather use the spline parameterization of GSBM, which is more lightweight and already effective : we learn `N_mean` mean control points, associated to `N_mean` uniformly spaced timesteps (then, the mean at time $t$ is a $d$-spline) 
and `N_std` std control points, associated to `N_std` uniformly spaced timesteps  (then, the std at time $t$ is a $1d$-spline). Once learning is done, we have, for each training pair,
(i) an approximation of the marginals of the twisted bridge via Gaussian distributions (we can sample from it efficiently), (ii) an approximation of conditional distributions between two timesteps of the twisted bridge via an SDE. 
- To initialize the mean control points, we follow the strategy from GSBM. If we are at the very first stage (independent coupling), 
we sample from the linear interpolant (we do not have better approximation of the twisted interpolant). Otherwise, we take samples picked at the control timesteps during the simulation of the previous SDE (i.e., in the previous direction), the one that gave the coupled pair $(x_0,x_1)$.
- The std control points are systematically initialized as the std of the Brownian bridge taken at the control timesteps.

Globally, this learning step is fast to run, and enables to obtain very good results, as shown below : the different shades of green indicate increasing timesteps.
On the first two figures on the left, we show the learning of the mean control points for a given pair; the learning of the std control points is on the third figure.
The last figure shows samples obtained marginally at 10 timesteps for a batch $(x_0,x_1)$.
![Demo](assets/spline_optimization_batch_1.png)

Two versions of the loss exist: the original one from GSBM, and the one derived in my manuscript, which I prove to be an actual variational loss.
They differ in the quadratic term : in TSBM, we regress wrt to the drift of the Brownian bridge.

In the current implementation, we apply the Reciprocal projection to all dataset samples, sequentially considering large data batches to run variational optimization.
By doing so, we equip the training dataset with additional information of the learned mean control points, and the learned std control points.

2. *Markovian projection* (**this is the most important part!**) : we learn the drift of an SDE that is expected to preserve the marginals of the mixture between the couplings and the twisted bridge. 
To compute the Markovian loss, 
- we sample pairs $(x_0,x_1)$: for each of these pairs, we sample timesteps $(t,s)$ where $s>t$ in forward direction, and $s<t$ in backward direction;
then, we sample marginally at time $t$ from the associated spline-based twisted bridge to get $x_t$ (immediate), and from $s|t$ by simulating the conditional SDE induced by the spline to get $x_s$ (this is costly, but we cannot avoid it unfortunately).
- once we have the tuple $(x_0,x_1,x_t,x_s)$, we can evaluate the loss, which amounts to align the approximated velocity drift $v^\theta_t(x_t)$
with a linear combination of the standard Brownian bridge drift (the one in DSBM) and a term proportional to $\nabla V(x_s)$, that adds the information of the potential.

For one timestep $t$, we sample multiple values of $s$ :
- in continuous time, we sample `num_s_per_t` $s$ per $t$, uniformly in $U(t,T)$ in forward direction or $U(0,t)$ in backward direction.
- in discrete time, we sample all valid values of $s$ that are associated to non-zero potential function


## Installation

```bash
conda env create -f environment.yml
conda activate bridge_matching
pip install -e .
```

The current code supports `mps` device.

## Presentation of the code

### Python files

The core file of TSBM training is [trainer_tsbm](bridge/trainer_tsbm.py): we define there a parent class `TSBM`, which has two child classes `DSBM` and `TSBM_Spline` (which includes the GSBM algorithm). They share the global structure of TSBM/DBSM pipeline but differ by:
- the reciprocal projection step (immediate for DSBM)
- how samples for the Markovian losses are obtained
- how the Markovian losses are computed (linked with [diffusion_bridge](bridge/sde/diffusion_bridge.py))

The implementation of the spline is in folder `spline/`.

The file for setting the plots is [here](bridge/runners/plotters.py).


### Config files
The main config file is `config.yaml` where you can choose the values of the main hyperparameters. Inside each config file of folder `/setting`, `setting_name` is the name of the folder of results created for the chosen experiment.

### Remarks
- The time discretization of SDEs is systematically chosen to be uniform in training (with `train_num_steps` steps) and 
test (with `test_num_steps` steps) settings. We consider the time interval $[2\eps, T-2\eps]$ for both settings,
to allow for evaluations of timestep pairs $(s,t)$ in training losses.
- Two params for the Markovian loss exist : `denoiser` (we learn the predicted $x_T$ or $x_0$ by parameterizing the drift as the standard Brownian drift) and `velocity` (we directly learn the drifts of the SDEs).
For the `velocity` case, I implemented a loss scaling, activated with parameter `loss_scale`, that compensates the pathological behaviour
of the brownian drift at the boundaries (proposed by DSBM): it works well, and should always be used.
For the `denoiser` case, I directly hardcoded the loss scaling.
In my early tests, the most accurate setting is `velocity` combined with the loss scaling.
- Training the spline bridge is done by batches of size `cache_batch_size`, which can be chosen pretty large since training is lightweight.
- The code perfectly works when taking $\sigma=0$.
- The learning of the spline works very well, no worry on this part.
- The horizon time $T$ should not be chosen too small since it acts like a regularizer. If this is too small, the induced trajectories are sparser (the velocity is increased), and way more complex to model. 

## Reproducing experiments

The following experiments can be run with TSBM or GSBM (except for the first one with is linked to DSBM). In `cond_sampler/spline.yaml`, 
set `vi_loss` to `ours` for TSBM, and `gsbm` for GSBM.

### DSBM experiment

Change `setting` in config file `config.yaml` to `dsbm_toy` and run
```bash
python main.py
```
Here is the result after 300 SGD epochs of the Markovian loss in the forward direction (left) and backward direction (right) with $\sigma=0$:
<p align="center">
  <img src="assets/dsbm_first_markovian_iteration_f.gif" width="45%" />
  <img src="assets/dsbm_first_markovian_iteration_b.gif" width="45%" />
</p>

### Gaussian experiment (discrete time potential)

Change `setting` in config file `config.yaml` to `gaussian_sb` or `gaussian_generalized` and run
```bash
python main.py
```
On the left, the result after 100 SGD iterations of the Markovian loss in the forward direction;
on the right the ground truth:
<p align="center">
  <img src="assets/gaussian_first_markovian_iteration.gif" width="45%" />
  <img src="assets/gaussian_ground_truth.gif" width="45%" />
</p>

Same with $\sigma=0$:
<p align="center">
  <img src="assets/gaussian_first_markovian_iteration_sigma_0.gif" width="45%" />
  <img src="assets/gaussian_ground_truth_sigma_0.gif" width="45%" />
</p>


### Stunnel crowd navigation experiment (continuous time potential)

Change `setting` in config file `config.yaml` to `stunnel` and run
```bash
python main.py
```
Here is the result after 100 SGD iterations of the Markovian loss in the forward direction:
![Demo](assets/stunnel_first_markovian_iteration.gif)

### Remarks
- The original crowd navigation costs used in GSBM do not work within the TSBM setting: this is due
to the fact that using the `softplus` function to define the obstacles is not informative enough when computing
the gradient of the state cost. For `stunnel` experiment, I replaced the original cost with a novel cost built upon Gaussian densities,
and this works better. 
- The setting `gaussian_sb` is tractable : we can compute the exact twisted SB solution. Additional metrics related to the true solution are provided.

## TODO

1. Alternating forward and backward directions is not optimal at all. It is inherited from DSBM and GSBM implementations but needs to be updated. 
We should replace the alternating scheme (during `outer_iters` iterations) by the sequence detailed in [Algorithm 1 of this paper](https://arxiv.org/pdf/2409.09347), where forward and backward directions
are learnt *together* with the *same neural network* (up to an input that indicates the direction). This is really easy to implement:
we simply need to compute the average between forward and backward Markovian losses. Instead of many f/b phases, we have
only two main steps depending on how the pairs $(x_0,x_1)$ are obtained :
- first pretraining, based on the independent coupling (moderate number of epochs)
- then finetuning, based on the simulation of the Markovian SDEs in both directions (large number of epochs)
For each of these stages, given a pair $(x_0,x_1)$, we need to learn first the spline bridge (this does not change compared to the current code).
In this setting, we should have two values for the parameter `cache_refresh_stride` depending on the stage: in pretraining,
this is the number of pretraining epochs; in the second stage, it should be very carefully chosen to inform the bridge about the 
update of the Markovian SDEs.

2. The major issue in TSBM is that the TSBM Markovian losses have very high variance. Until now, I tested
with moderate batch sizes (for instance, $128$ sampled timesteps $t$, with $8$ sampled timesteps $s$ for each $t$, 
so $1024$ in total). Although, I have good optimization results at the beginning (see the GIFs above), it degrades after more optimization steps. This causes unstable training. Possible improvements:
- Should we take a larger batch size ?
- Currently, only one timestep $t$ is sampled per pair $(x_0,x_1)$. Maybe we should sample $N$ timesteps
as done in the training of the spline ?
- We should solve the tradeoff between `batch_size` (the number of sampled $t$) and `num_s_per_t` (the number of sampled $s$ per $t$):
this controls the balance on how much the state cost should be taken into account in the loss. This requires a careful ablation study.
- Maybe we should use EMA ?
- Maybe doing the simultaneous forward/backward training (see 1.) will solve the issue.


3. About the crowd navigation costs : all costs relying on `softplus` should be replaced by smoother costs, where the hyperaparameters are not hardcoded.
Check if mean-field potential functions are correctly implemented : they depend on spline parameterization, they may hold error due to the parallelization.
All of these functions are implemented [here](bridge/state_cost.py)


4. About the comparison with GSBM. For now, GSBM is implemented as in the original work (their reciprocal projection, their Markovian projection).
We should precisely study what is the impact of using our Reciprocal projection in their framework in terms of metrics (does it bring something better ?).
More generally, we should also investigate numerically the differences between GSBM and TSBM variational losses for Reciprocal projection, maybe with a ground truth example (quadratic cost).
In my early experiments, I did not find visually many differences, but this should be investigated more deeply (ablation on hyperparameters, quantitative metrics...).
   

5. Write in the paper the ground truth computations for the ``gaussian_sb`` setting, which are given in the class ``Gaussian SB`` : check the computations.
I don't find anymore the PDF with the computations.


6. We should find a real-world application, for instance in single-cell dynamics, which are luckily low-dimensional.
I don't think working on images is worth it, it is not really useful for trajectory inference.
This implies non-toy potential cost : for instance, the quadratic cost is not satisfying as it forces in the extreme case to have a Dirac mass.
We should investigate mean-field costs.


7. With Yazid, we had the hope of implementing a MCMC sampler in discrete case to appriximate the bridge.
This is not done yet. Only do this if the time permits, first deal with the spline training, that works in discrete case too.
