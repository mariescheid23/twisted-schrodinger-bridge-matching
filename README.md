# Twisted Schr&ouml;dinger Bridge Matching

## Mathematical framework

Throughout this work, we consider a time-dependent potential $V:[0,T]\times \mathbb{R}^d \to \mathbb{R}_+$,
**that is assumed to be continuously differentiable with respect to the position input**.

We propose solving two generalized versions of the Schrödinger Bridge problem:
- a continuous time version, where $V$ is assumed to be continuous with respect to time
![Demo](assets/latex/gsb_continuous.png)
- a discrete time version, where $V$ is observed at $K$ sparse times, $K$ being relatively small
![Demo](assets/latex/gsb_discrete.png)

Here, $\mu$ and $\nu$ are prescribed marginal constraints on time interval $[0,T]$. 
If $V \equiv 0$, we return to the traditional SB problem in both cases. Applications of this SB formulation
are trajectory inference problems for population dynamics.

## Installation

```bash
conda env create -f environment.yml
conda activate bridge_matching
pip install -e .
```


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
In my early tests, the most accurate setting is `velocity`.
- Training the spline bridge is done by batches of size `cache_batch_size`, which can be chosen pretty large since training is lightweight.
- The code perfectly works when taking $\sigma=0$.
- The learning of the spline works very well, no worry on this part.
- The horizon time $T$ should not be chosen too small since it acts like a regularizer. If this is too small, the induced trajectories are sparser (the velocity is increased), and way more complex to model. 

## Reproducing DSBM experiment

Change `setting` in config file `config.yaml` to `dsbm_toy`, set
```
sigma: 0.
batch_size: 256  
use_control_variate: False
loss_scale: True   
```
and run
```bash
python main.py
```
Here is the result after training (from scratch) for 300 epochs the Markovian loss in the forward direction (left) and backward direction (right) with $\sigma=0$:
<p align="center">
  <img src="assets/dsbm_first_markovian_iteration_f.gif" width="45%" />
  <img src="assets/dsbm_first_markovian_iteration_b.gif" width="45%" />
</p>

## Reproducing TSBM experiments

The following experiments can be run with TSBM or GSBM. In the config, set `gsb_method` to `tsbm` or `gsbm`

### Gaussian SB experiment (discrete time potential)

In this setting, we can also plot the ground truth. Change `setting` in config file `config.yaml` to `gaussian_sb`, set
```
sigma: 2.
train_num_steps: 100 
batch_size: 128  
num_s_per_t: 16 
use_control_variate: True
use_target_annealing: False
```
and run
```bash
python main.py
```
On the left, the result after training (from scratch) the backward Markovian loss for 400 epochs ;
on the right, the result after training (from scratch) the forward Markovian loss for 1800 epochs:
<p align="center">
  <img src="assets/gaussian_sb_b_400_epochs.gif" width="45%" />
  <img src="assets/gaussian_sb_f_1800_epochs.gif" width="45%" />
</p>

We observe that the forward setting clearly underperforms compared to the backward setting : the particles do not get exactly to the prior samples.

To understand the problem, I tested another data setting by modifying `gaussian_sb.yaml` with `y_times: [0.4]`.
On the left, the result after training (from scratch) the backward Markovian loss for 1800 epochs ;
on the right, the result after training (from scratch) the forward Markovian loss for 400 epochs:
<p align="center">
  <img src="assets/gaussian_sb_b_1800_epochs_2.gif" width="45%" />
  <img src="assets/gaussian_sb_f_400_epochs_2.gif" width="45%" />
</p>

Here, we observe that the backward setting underperforms compared to the forward setting.

Conclusion : the discrete time setting underperforms (a lot compared to GSBM) when the time of the potential is far from the starting time.

### Gaussian Generalized experiment (discrete time potential)

Change `setting` in config file `config.yaml` to `gaussian_generalized`, set
```
sigma: 2.
train_num_steps: 100 
batch_size: 128  
num_s_per_t: 16 
use_control_variate: True
use_target_annealing: False
fb_sequence: [ 'b','f' ]
```
and run
```bash
python main.py
```
On the left, the result after training (from scratch) the backward Markovian loss for 2500 epochs ;
on the right, the result after pursuing training the forward Markovian loss for 2500 epochs with the obtained coupling:
<p align="center">
  <img src="assets/gaussian_generalized_sb_b_2500_epochs.gif" width="45%" />
  <img src="assets/gaussian_generalized_sb_f_2500_epochs.gif" width="45%" />
</p>

The results are pretty good, however worse than GSBM for the same computational budget. In this case, the potential times are sufficiently close to teh time boundaries, 
so we do not observe the same issue as in the Gaussian SB case.

To isolate the effect of control variate, I ran the same experiment by just changing `use_control_variate: False`.
Here is the result after training (from scratch) the forward Markovian loss for 2500 epochs:
<p align="center">
  <img src="assets/gaussian_generalized_sb_f_2500_epochs_no_cv.gif" width="45%" />
</p>

It clearly shows that TSBM simply does not work without control variates :)


### Stunnel crowd navigation experiment (continuous time potential)

Change `setting` in config file `config.yaml` to `stunnel`, set
```
sigma: 2.
train_num_steps: 100 
batch_size: 256  
num_s_per_t: 16 
use_control_variate: True
use_target_annealing: True
max_epoch_annealing: 1200
max_ratio_annealing: 0.9 
max_t_cost: 0.9
min_t_cost: 0.1
fb_sequence: [ 'f','b' ]
```
and run
```bash
python main.py
```
On the left, the result after training (from scratch) the forward Markovian loss for 2500 epochs ;
on the right, the result after pursuing training the backward Markovian loss for 2500 epochs with the obtained coupling:
<p align="center">
  <img src="assets/stunnel_f_2500_epochs.gif" width="45%" />
  <img src="assets/stunnel_b_2500_epochs.gif" width="45%" />
</p>

In this setting, the annealing strategy is necessary to stabilize training from scratch (so only at the initialization forward and backward iterations). 
I found out that this setting better preserves the boundary marginals rather than the canonical setting 
(`max_ratio_annealing: 1.0`, `max_t_cost: 1.0`, `min_t_cost: 0.`). Good sign : the total cost decreases between the two steps !

To isolate the effect of control variate, I ran the same experiment by just changing `use_control_variate: False`.
Here is the result after training (from scratch) the forward Markovian loss for 2500 epochs:
<p align="center">
  <img src="assets/stunnel_f_2500_epochs_no_cv.gif" width="45%" />
</p>

It clearly shows that using control variates is useful; this is also confirmed by metrics.

**Overall TSBM conclusions**: 
- continuous time (TSBM >= GSBM): **always use control variates !**,  use annealing if training from scratch (do not make it too fast), control carefully when to delete the potential terms in the loss on $[0,T]$, control carefully the rescaling parameter before the potential term (`max_ratio_annealing`)
- discrete time (TSBM < GSBM) : **always use control variates !**, annealing is not necessary. However, there is the TSBM issue reported above : when the observation time is far from the starting time, the state cost is not well minimized. I hope the bidirectional strategy will improve on this (typically, forward and backward performances are inverse of each other, so doing bidirectional to average the two performances make sense).
- objective value (TSBM > GSBM) : exploiting directly the state cost really helps
- marginal constraint (GSBM > TSBM) : GSBM is always better on this point, I don't really know how to fix it...

### Remarks
- The original crowd navigation costs used in GSBM do not work within the TSBM setting: this is due
to the fact that using the `softplus` function to define the obstacles is not informative enough when computing
the gradient of the state cost. For `stunnel` experiment, I replaced the original cost with a novel cost built upon Gaussian densities,
and this works better. 
- The setting `gaussian_sb` is tractable : we can compute the exact twisted SB solution. Additional metrics related to the true solution are provided.
- Using control variates always improve the performance.

## TODO Code
- implémenter le SB bidirectionnel
- adaptation du control variate dans le cas bidirectionnel : utiliser uniquement un seul neural network, passer forward/backward en argument lors des évaluations
- vérifier l’implémentation actuelle de log p_t
- sur le potential KL(p_t | mu) : implémenter l’approximation MOG de particules pour mu, et le score exact pour le calcul de nabla V
- reprendre l’initialisation de la Std spline avec la trajectoire précédente (comme pour les moyennes) pour permettre de diminuer le nb de SGD steps de la VI
- rajouter les temps des couts discrets dans les control points en V discret (sinon la spline linéaire de la moyenne peut casser)
- implémenter la possibilité de faire cout continu et discret en temps : attention à la gestion des max_t_cost et min_t_cost (à mettre seulement actif sur V continu)
- vérifier les enregistrements de réseaux, les resume...
- écrire des configs auto-contenues (ne pas avoir à modifier un fichier global de config pour différentes expés)

## TODO Général
- avoir accès à une infrastructure SLURM pour lancer du code à grande échelle
- investiguer dans la littérature les potentiels pour du single cell
- améliorer TSBM avec un potentiel en temps discret (le bidirectionnel devrait déjà pas mal aider)
- trouver comment respecter mieux les boundary marginal constraints avec TSBM
- faire une ablation study du setting ground_truth sb TSBM vs GSBM avec dimension croissante pour voir si TSBM gagne qqch
- faire une ablation study spécifique sur la projection réciproque GSBM vs TSBM (a priori pas de différence dans un cas gaussien)
- faire une ablation study avec/sans control variate
- reprendre certaines expés de GSBM pour montrer la comparaison (exemple : stunnel)
- tester les settings avec du GSBM pretraining (actuellement implémenté dans le code)
- mettre sur le papier le calcul du cas Gaussian SB


## Attention points
About the crowd navigation costs : all costs relying on `softplus` should be replaced by smoother costs to be used with TSBM.