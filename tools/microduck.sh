#!/bin/sh
# Run a command in the MicroDuck training environment (microduck_rl and its locked dependencies) with
# the simulation stack replaced by local sources, which come first on the module path:
#   warp                 the Warp fork with the Metal device
#   mjlab_v1.3.0         mjlab 1.3.0, which microduck_rl pins, with the Metal patch (tools/mjlab_v1.3.0_metal.patch)
#   mujoco_warp_v3.8.1   the MuJoCo Warp release that microduck_rl locks
# The two versioned folders are git worktrees:
#     git -C mjlab fetch --depth 1 origin tag v1.3.0 && git -C mjlab worktree add --detach ../mjlab_v1.3.0 v1.3.0
#     git -C mujoco_warp worktree add --detach ../mujoco_warp_v3.8.1 v3.8.1
# Usage: tools/microduck.sh python ../tools/mjlab_metal_env.py Mjlab-Velocity-Flat-MicroDuck
#        tools/microduck.sh train Mjlab-Velocity-Flat-MicroDuck --env.sim.warp-device metal ...
root="$(cd "$(dirname "$0")/.." && pwd)"
# mjlab computes the tensors of the environments with PyTorch on the CPU. They hold some thousands of
# elements, and operations that small run faster on a few threads than on one per performance core,
# which is PyTorch's default. Set OMP_NUM_THREADS to choose another number.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$root/microduck_rl" && PYTHONPATH="$root/warp:$root/mjlab_v1.3.0/src:$root/mujoco_warp_v3.8.1${PYTHONPATH:+:$PYTHONPATH}" \
    exec uv run --no-sync "$@"
