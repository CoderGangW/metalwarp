#!/bin/sh
# Paired runs of a MicroDuck task as stage 10 left it and with the changes of stage 11, with
# tools/mjlab_metal_env.py. Stage 10: a site per environment, set_const of the MuJoCo Warp release, a PyTorch
# thread per performance core, and the task's own njmax. Stage 11: none of these sites, an inverse inertia
# matrix shared by the solves of set_const, the launcher's number of threads, and njmax $NJMAX (128 unless set).
# Usage: STAGE10_DIR=<directory for the release's io.py> ab11.sh <task> <steps> <repeats> <num_envs>...
S="$(cd "$(dirname "$0")" && pwd)"
task=$1; steps=$2; repeats=$3; shift 3
old_dir="${STAGE10_DIR:?set STAGE10_DIR to a directory for the io.py of the MuJoCo Warp release}"
mkdir -p "$old_dir"
git -C "$S/../mujoco_warp_v3.8.1" show HEAD:mujoco_warp/_src/io.py > "$old_dir/io_release.py" || exit 1
run() {
  WANDB_MODE=disabled "$S/microduck.sh" python "$S/stage7_ops.py" "$S/mjlab_metal_env.py" "$@" --devices metal 2>&1 | grep "^metal "
}
for n in "$@"; do
  r=1
  while [ $r -le $repeats ]; do
    echo "$task $n run $r"
    echo "  stage10: $(OMP_NUM_THREADS=12 run --stage10 "$old_dir/io_release.py" "$task" --num-envs $n --steps $steps)"
    echo "  stage11: $(run "$task" --num-envs $n --steps $steps --sim njmax=${NJMAX:-128})"
    r=$((r + 1))
  done
done
