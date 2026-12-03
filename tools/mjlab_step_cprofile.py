"""Profile the Python side of an mjlab environment step with the simulation on the Metal device.

Prints, per environment step, the cumulative time of the functions of mjlab and of the task, which shows
what the managers cost, and the functions with the most time of their own, which shows the PyTorch
operations behind it. The time that a simulation call waits for the GPU is in ``synchronize_device``.

Usage: tools/microduck.sh python <this file> <task> [--num-envs N] [--steps N] [--sim key=value ...]
       (tools/mjlab.sh for the tasks of mjlab main)
"""

import argparse
import cProfile
import pstats
import time

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warm", type=int, default=10, help="steps before the profile starts")
    parser.add_argument("--top", type=int, default=45)
    parser.add_argument("--device", default="metal", help="Warp device of the simulation")
    parser.add_argument("--sim", nargs="*", default=[], help="integer settings of cfg.sim, such as njmax=128")
    parser.add_argument("--threads", type=int, help="torch.set_num_threads")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.warp_device = None if args.device == "cpu" else args.device
    for setting in args.sim:
        key, value = setting.split("=")
        setattr(cfg.sim, key, int(value))
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    actions = 0.5 * torch.randn(args.warm + args.steps, args.num_envs, env.action_manager.total_action_dim)
    for step in range(args.warm):
        env.step(actions[step])

    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    for step in range(args.warm, args.warm + args.steps):
        env.step(actions[step])
    profile.disable()
    elapsed = (time.perf_counter() - start) / args.steps * 1e3
    env.close()

    rows = []
    for (file, line, name), (_, calls, own, cumulative, _) in pstats.Stats(profile).stats.items():
        rows.append((cumulative / args.steps * 1e3, own / args.steps * 1e3, calls / args.steps, file, line, name))

    print(f"{args.task}, {args.num_envs} environments, torch threads {torch.get_num_threads()}: "
          f"{elapsed:.1f} ms per environment step under the profiler")
    print("\ncumulative ms per step, functions of mjlab and of the task")
    print(f"{'cumulative':>10s} {'own':>8s} {'calls':>7s}  function")
    ours = [row for row in rows if "/mjlab" in row[3] or "microduck" in row[3]]
    for cumulative, own, calls, file, line, name in sorted(ours, reverse=True)[: args.top]:
        where = "/".join(file.split("/")[-2:])
        print(f"{cumulative:10.2f} {own:8.2f} {calls:7.1f}  {where}:{line} {name}")

    print("\nown ms per step, all functions")
    print(f"{'own':>8s} {'calls':>7s}  function")
    for _, own, calls, file, line, name in sorted(rows, key=lambda row: -row[1])[: args.top]:
        where = "/".join(file.split("/")[-2:]) if "/" in file else file
        print(f"{own:8.2f} {calls:7.1f}  {where}:{line} {name}")


if __name__ == "__main__":
    main()
