#!/bin/sh
# Run a command with mjlab, the Warp fork, and MuJoCo Warp in one environment.
# MuJoCo Warp is the release that mjlab pins, checked out as a worktree of the local clone:
#     git -C mujoco_warp worktree add --detach ../mujoco_warp_v4.0.1 v4.0.1
# The command runs in the mjlab clone, so that training logs land there and not in the Warp fork.
# Usage: tools/mjlab.sh python script.py [arguments]
#        tools/mjlab.sh train Mjlab-Velocity-Flat-Unitree-G1 --env.sim.warp-device metal
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/mjlab" && exec uv run --project "$root/warp" \
    --with-editable "$root/warp" --with-editable "$root/mjlab" --with-editable "$root/mujoco_warp_v4.0.1" \
    --index https://py.mujoco.org/ "$@"
