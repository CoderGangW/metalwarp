#!/bin/sh
# Paired training runs of the MicroDuck task with tools/ppo_times.py: with the logger of the trainer
# averaging on the device of the environment, which the patch to mjlab 1.3.0 sets (new), and on the device
# of the policy as before (old). Prints the medians of each run; compare the wall time of an iteration.
# The runs go to logs/rsl_rl/ab12 of microduck_rl, which is also where a checkpoint to resume must be.
# Usage: ab12.sh <iterations> <pairs> [more arguments of train, such as
#            --agent.resume True --agent.load-run <run> --agent.load-checkpoint model_2999.pt]
S="$(cd "$(dirname "$0")" && pwd)"
iterations=$1; pairs=$2; shift 2
p=1
while [ $p -le $pairs ]; do
  # the order alternates, so that neither setting always runs on the warmer machine
  if [ $((p % 2)) -eq 1 ]; then order="new old"; else order="old new"; fi
  for arm in $order; do
    flag=""; [ $arm = old ] && flag="--gpu-log"
    echo "pair $p, $arm"
    MJLAB_RL_DEVICE=mps WANDB_MODE=disabled "$S/microduck.sh" python "$S/ppo_times.py" $flag \
      Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --env.sim.njmax 128 --env.sim.warp-device metal \
      --agent.logger tensorboard --gpu-ids None --agent.max-iterations $iterations \
      --agent.experiment-name ab12 --agent.run-name ${arm}_$p "$@" 2>&1 | sed -n '/^medians over/,$p'
  done
  p=$((p + 1))
done
