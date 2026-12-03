"""Capture the launches of some kernels during a step of an mjlab task and time them on their own.

Each captured launch is repeated with the arguments it had, in batches without a wait in between, once
with the block size that the Metal backend chooses and once with one thread per block.

Usage: tools/microduck.sh python <this file> <task> --num-envs N --kernels part[,part...]
"""

import argparse
import time

import torch
import warp as wp
import warp._src.context as context

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

REPEAT = 10
captured = {}  # kernel key: (launch function, kernel, args, kwargs)
parts = []


def patch(name):
    launch = getattr(wp, name)

    def wrapper(kernel, *args, **kwargs):
        if any(part in kernel.key for part in parts) and kernel.key not in captured:
            captured[kernel.key] = (launch, kernel, args, kwargs)
        return launch(kernel, *args, **kwargs)

    setattr(wp, name, wrapper)


def bench(launch, kernel, args, kwargs):
    # MuJoCo Warp launches inside a device scope
    kwargs = {**kwargs, "device": "metal"}
    launch(kernel, *args, **kwargs)
    times = []
    for _ in range(15):
        wp.synchronize_device("metal")
        start = time.perf_counter()
        for _ in range(REPEAT):
            launch(kernel, *args, **kwargs)
        wp.synchronize_device("metal")
        times.append((time.perf_counter() - start) / REPEAT)
    times.sort()
    return times[len(times) // 2] * 1e3, times[0] * 1e3


@wp.kernel
def noop_kernel(x: wp.array[float]):
    x[wp.tid()] = 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--kernels", default="cholesky,JTDAJ,contact_jac")
    parser.add_argument("--steps", type=int, default=30, help="steps before the capture, so that contacts exist")
    args = parser.parse_args()
    parts.extend(args.kernels.split(","))

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.warp_device = "metal"
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    actions = 0.5 * torch.randn(args.num_envs, env.action_manager.total_action_dim)
    for _ in range(args.steps):
        env.step(actions)
    patch("launch")
    patch("launch_tiled")
    env.step(actions)
    wp.synchronize_device("metal")

    nefc = env.sim.data.nefc.numpy() if hasattr(env.sim, "data") else None
    if nefc is not None:
        print(f"nefc: mean {nefc.mean():.1f}, max {nefc.max()}")

    x = wp.zeros(1, dtype=float, device="metal")
    floor = bench(wp.launch, noop_kernel, (), {"dim": 1, "inputs": [x], "device": "metal"})
    print(f"{args.num_envs} environments, ms per launch: median (fastest); a launch of one thread {floor[0]:.3f}")

    load = context._load_metal_kernel
    print(f"{'kernel':56s} {'block':>5s} {'cooperative':>18s} {'one thread':>18s}")
    for key, (launch, kernel, largs, kwargs) in captured.items():
        used = load(kernel, wp.get_device("metal"), kwargs.get("block_dim"))[1]
        cooperative = bench(launch, kernel, largs, kwargs)
        context._load_metal_kernel = lambda kernel, device, block_dim: load(kernel, device, 1)
        try:
            serial = bench(launch, kernel, largs, kwargs)
        finally:
            context._load_metal_kernel = load
        print(f"{key[-56:]:56s} {used:5d} {cooperative[0]:9.3f} ({cooperative[1]:6.3f}) "
              f"{serial[0]:9.3f} ({serial[1]:6.3f})")
    env.close()


if __name__ == "__main__":
    main()
