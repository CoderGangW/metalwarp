#!/bin/sh
# Paired runs of the stage 9 tile code (factorization by columns, every shared tile in threadgroup memory),
# of stage 10 with the block sizes of MuJoCo Warp, and of stage 10 with the block sizes that mjlab sets (the
# same unless mjlab changes them for the model), with tools/mjlab_metal_env.py. The stage 9 header comes from
# the commit that ended stage 9.
# Usage: STAGE9_DIR=<directory for the stage 9 header and its kernels> ab10.sh <launcher> <task> <steps>
#        <repeats> <num_envs>...
S="$(cd "$(dirname "$0")" && pwd)"
launcher=$1; task=$2; steps=$3; repeats=$4; shift 4
old_dir="${STAGE9_DIR:?set STAGE9_DIR to a directory for the stage 9 header and its kernels}"
mkdir -p "$old_dir"
git -C "$S/../warp" show 7af81ac8:warp/native/metal_builtin.h > "$old_dir/metal_builtin.h" || exit 1
run() {
  WANDB_MODE=disabled "$S/$launcher" python "$S/stage7_ops.py" "$S/mjlab_metal_env.py" "$@" --devices metal 2>&1 | grep "^metal "
}
for n in "$@"; do
  r=1
  while [ $r -le $repeats ]; do
    echo "$task $n run $r"
    echo "  stage9:          $(run --stage9 "$old_dir/metal_builtin.h" "$task" --num-envs $n --steps $steps)"
    echo "  default blocks:  $(run --default-blocks "$task" --num-envs $n --steps $steps)"
    echo "  stage10:         $(run "$task" --num-envs $n --steps $steps)"
    r=$((r + 1))
  done
done
