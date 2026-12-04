#!/bin/sh
# Paired training runs of the MicroDuck task with tools/ppo_times.py: with the worker processes choosing the
# actions and taking the steps of an iteration on their own, which MJLAB_WORKERS_ACT=1 of the patch to mjlab
# 1.3.0 turns on (new), and with the trainer choosing the actions of every step (old). MJLAB_ENV_WORKERS
# processes step the environments, three unless it is set. Prints the medians of each run; compare the wall
# time of an iteration. The runs go to logs/rsl_rl/ab16 of microduck_rl, which is also where a checkpoint to
# resume must be. Two runs differ by more than the setting gains when the machine does anything else:
# ppo_times.py --alternate then times the two inside one run.
# Usage: ab16.sh <iterations> <pairs> [more arguments of train, such as
#            --agent.resume True --agent.load-run <run> --agent.load-checkpoint model_2999.pt]
S="$(cd "$(dirname "$0")" && pwd)"
iterations=$1; pairs=$2; shift 2
p=1
while [ $p -le $pairs ]; do
  # the order alternates, so that neither setting always runs on the warmer machine
  if [ $((p % 2)) -eq 1 ]; then order="new old"; else order="old new"; fi
  for arm in $order; do
    act=0; [ $arm = new ] && act=1
    echo "pair $p, $arm"
    MJLAB_WORKERS_ACT=$act MJLAB_ENV_WORKERS=${MJLAB_ENV_WORKERS:-3} MJLAB_RL_DEVICE=mps WANDB_MODE=disabled "$S/microduck.sh" python "$S/ppo_times.py" \
      Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --env.sim.njmax 128 --env.sim.nccdmax 8 --env.sim.warp-device metal \
      --agent.logger tensorboard --gpu-ids None --agent.max-iterations $iterations \
      --agent.experiment-name ab16 --agent.run-name ${arm}_$p "$@" 2>&1 | sed -n '/^medians over/,$p'
  done
  p=$((p + 1))
done
