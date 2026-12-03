#!/bin/sh
# Compare MuJoCo Warp trajectories on the CPU and the Metal device.
# Usage: tools/step.sh [model.xml] [extra arguments]
root="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:-$root/mujoco_warp/benchmarks/humanoid/humanoid.xml}"
[ $# -gt 0 ] && shift
cd "$root/warp" && PYTHONPATH="$root/mujoco_warp" exec uv run --with absl-py --with "etils[epath]" \
    --with "mujoco-core>=4.0.0" --index https://py.mujoco.org/ \
    python "$root/tools/mjwarp_metal_step.py" "$model" "$@"
