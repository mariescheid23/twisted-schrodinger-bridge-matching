#!/usr/bin/env bash
set -euo pipefail

python main.py \
  setting=traj_net_real \
  spline.vi_loss=ours \
  T=2.0 \
  sigma=2.0 \
  use_target_annealing=False \
  max_ratio_annealing=1.0 \
  cache_refresh_stride=50 \
  weight_decay=5e-5 \
  outer_iters=1 \
  use_control_variate=True

python main.py \
  setting=traj_net_real \
  spline.vi_loss=gsbm \
  T=2.0 \
  sigma=2.0 \
  use_target_annealing=False \
  max_ratio_annealing=1.0 \
  cache_refresh_stride=50 \
  weight_decay=5e-5 \
  outer_iters=1 \
  use_control_variate=False

python main.py \
  setting=traj_net_real \
  spline.vi_loss=ours \
  T=2.0 \
  sigma=0.1 \
  use_target_annealing=False \
  max_ratio_annealing=1.0 \
  cache_refresh_stride=50 \
  weight_decay=5e-5 \
  outer_iters=1 \
  use_control_variate=True

python main.py \
  setting=traj_net_real \
  spline.vi_loss=gsbm \
  T=2.0 \
  sigma=0.1 \
  use_target_annealing=False \
  max_ratio_annealing=1.0 \
  cache_refresh_stride=50 \
  weight_decay=5e-5 \
  outer_iters=1 \
  use_control_variate=False
