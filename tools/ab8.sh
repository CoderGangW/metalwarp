#!/bin/sh
# Paired runs of the stage 7 behavior (one thread per block) and stage 8, with tools/mjlab_metal_env.py.
# Usage: ab8.sh <launcher> <task> <steps> <repeats> <num_envs>...
S="$(cd "$(dirname "$0")" && pwd)"
launcher=$1; task=$2; steps=$3; repeats=$4; shift 4
for n in "$@"; do
  r=1
  while [ $r -le $repeats ]; do
    old=$(WANDB_MODE=disabled "$S/$launcher" python "$S/stage7_ops.py" "$S/mjlab_metal_env.py" --stage7 "$task" --num-envs $n --steps $steps --devices metal 2>&1 | grep "^metal ")
    new=$(WANDB_MODE=disabled "$S/$launcher" python "$S/stage7_ops.py" "$S/mjlab_metal_env.py" "$task" --num-envs $n --steps $steps --devices metal 2>&1 | grep "^metal ")
    echo "$task $n run $r"
    echo "  stage7: $old"
    echo "  stage8: $new"
    r=$((r + 1))
  done
done
