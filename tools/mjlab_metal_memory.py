"""Print where the memory of the Metal device goes in an mjlab environment.

The arrays of a simulation are few and small next to the temporary arrays of a step, which a graph keeps
for as long as it exists: mjlab records one graph of a step and one of the forward computation. This
prints the bytes of the arrays that are alive, of the buffers that each graph keeps, and of the idle
buffers of the allocator, then the footprint of the process, before the graphs have run and after some
steps. The system gives a buffer its memory when the GPU first uses it.

Usage: tools/microduck.sh python ../tools/mjlab_metal_memory.py <task> [--num-envs N] [--steps N]
       [--sim key=value ...] [--sizes]    (tools/mjlab.sh for the tasks of mjlab itself)
"""

import argparse
import collections
import os
import subprocess

import torch
import warp as wp
from warp._src.context import MetalAllocator

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

GIB = 2.0**30
alive = {}  # address: bytes of the buffers that arrays hold
allocate, deallocate = MetalAllocator.allocate, MetalAllocator.deallocate


def counted_allocate(self, size):
    ptr = allocate(self, size)
    alive[ptr] = size
    return ptr


def counted_deallocate(self, ptr, size):
    alive.pop(ptr, None)
    deallocate(self, ptr, size)


MetalAllocator.allocate, MetalAllocator.deallocate = counted_allocate, counted_deallocate


def footprint():
    out = subprocess.run(["footprint", str(os.getpid())], check=False, capture_output=True, text=True).stdout
    return next((line.split("Footprint:")[1].split("(")[0].strip() for line in out.splitlines() if "Footprint:" in line), "?")


def report(title, sim):
    """Print the memory of the device, and return the sizes of the buffers that each graph keeps."""
    graphs = {name: getattr(sim, name + "_graph", None) for name in ("step", "forward", "reset")}
    kept = {name: collections.Counter(size for _, size in graph._metal_buffers) for name, graph in graphs.items() if graph}
    print(f"{title}:")
    print(f"  arrays that are alive  {sum(alive.values()) / GIB:6.2f} GiB in {len(alive)} buffers")
    for name, sizes in kept.items():
        total = sum(size * count for size, count in sizes.items())
        print(f"  kept by the {name + ' graph':14s}{total / GIB:5.2f} GiB in {sum(sizes.values())} buffers")
    print(f"  idle in the allocator  {wp.get_device('metal').default_allocator.idle_bytes / GIB:6.2f} GiB")
    print(f"  footprint of the process: {footprint()}")
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--sim", nargs="*", default=[], help="integer settings of cfg.sim, such as njmax=128")
    parser.add_argument("--sizes", action="store_true", help="list the largest buffers that the graph of a step keeps")
    args = parser.parse_args()

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.warp_device = "metal"
    for setting in args.sim:
        key, value = setting.split("=")
        setattr(cfg.sim, key, int(value))
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    data = env.sim.wp_data
    print(
        f"{args.task}, {args.num_envs} environments: room for {data.naconmax / args.num_envs:.0f} contacts and "
        f"{data.naccdmax / args.num_envs:.0f} convex pairs per world, {data.njmax} constraint rows"
    )
    kept = report("before a graph has run", env.sim)
    if args.sizes:
        for size, count in sorted(kept["step"].items(), reverse=True)[:12]:
            print(f"    {count} x {size / 2**20:8.2f} MiB, {size / args.num_envs:9.0f} bytes per world")
    env.reset()
    for _ in range(args.steps):
        env.step(torch.randn(args.num_envs, env.action_manager.total_action_dim))
    report(f"after {args.steps} steps", env.sim)
    env.close()


if __name__ == "__main__":
    main()
