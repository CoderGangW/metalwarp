#!/bin/sh
# Paired training runs of the MicroDuck task with tools/ppo_times.py: with the scratch memory of the convex
# collisions sized for <nccdmax> pairs in each environment, which --env.sim.nccdmax of the patch to mjlab
# 1.3.0 sets (new), and for the 35 pairs of the task's nconmax as before (old). MJLAB_ENV_WORKERS processes
# step the environments, three unless it is set. Prints the medians of each run; compare the wall time of
# an iteration. The runs go to logs/rsl_rl/ab14 of microduck_rl, which is also where a checkpoint to resume
# must be.
# Usage: ab14.sh <nccdmax> <iterations> <pairs> [more arguments of train, such as
#            --agent.resume True --agent.load-run <run> --agent.load-checkpoint model_2999.pt]
S="$(cd "$(dirname "$0")" && pwd)"
limit=$1; iterations=$2; pairs=$3; shift 3
p=1
while [ $p -le $pairs ]; do
  # the order alternates, so that neither setting always runs on the warmer machine
  if [ $((p % 2)) -eq 1 ]; then order="new old"; else order="old new"; fi
  for arm in $order; do
    setting=""; [ $arm = new ] && setting="--env.sim.nccdmax $limit"
    echo "pair $p, $arm"
    MJLAB_ENV_WORKERS=${MJLAB_ENV_WORKERS:-3} MJLAB_RL_DEVICE=mps WANDB_MODE=disabled "$S/microduck.sh" python "$S/ppo_times.py" \
      Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --env.sim.njmax 128 --env.sim.warp-device metal \
      --agent.logger tensorboard --gpu-ids None --agent.max-iterations $iterations \
      --agent.experiment-name ab14 --agent.run-name ${arm}_$p $setting "$@" 2>&1 | sed -n '/^medians over/,$p'
  done
  p=$((p + 1))
done
