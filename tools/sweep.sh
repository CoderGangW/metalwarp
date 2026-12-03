#!/bin/sh
# Replay several MuJoCo Warp models on the Metal device and print one summary per model.
# The kernel cache is cleared first, because cached Metal sources do not follow code generator changes.
root="$(cd "$(dirname "$0")/.." && pwd)"
(cd "$root/warp" && uv run python -c "import warp as wp; wp.config.quiet = True; wp.clear_kernel_cache()") || exit 1
for model in benchmarks/humanoid/humanoid.xml benchmarks/humanoid/three_humanoids.xml \
    mujoco_warp/test_data/constraints.xml mujoco_warp/test_data/collision.xml \
    mujoco_warp/test_data/primitives.xml mujoco_warp/test_data/pendula.xml "$@"; do
    echo "######## $model"
    "$root/tools/replay.sh" "$root/mujoco_warp/$model" 2>&1 | sed -n '/^kernels launched/,$p' \
        | grep -v "C++17 extension\|if constexpr\|^ *\^$\|^$" | cut -c1-330
done
