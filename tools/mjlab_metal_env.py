"""Step an mjlab task with the simulation on the CPU and on the Metal device, and compare.

Both runs use the same seed and the same action sequence. Reports observation differences over the
first steps (trajectories with contacts drift apart afterwards) and the time per environment step.

Usage: tools/mjlab.sh python ../tools/mjlab_metal_env.py [task] [--num-envs N] [--steps N]
       (tools/microduck.sh in place of tools/mjlab.sh for the MicroDuck tasks)
           [--devices cpu metal | cpu cpu-perturbed] [--graph-conditional] [--sim key=value ...]
"""

import argparse
import time

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def run(task, warp_device, num_envs, steps, seed, graph_conditional, settings=()):
    cfg = load_env_cfg(task)
    for setting in settings:
        key, value = setting.split("=")
        setattr(cfg.sim, key, int(value))
    if graph_conditional and warp_device != "cpu":
        # the mjlab patch turns the solver's early exit off on Metal unless the configuration sets it
        cfg.sim.graph_conditional = True
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    # "cpu-perturbed" is the CPU with actions that differ in the sixth decimal: how far such a run drifts
    # from the plain CPU run is the difference to expect from another device's rounding.
    perturbed = warp_device == "cpu-perturbed"
    warp_device = "cpu" if perturbed else warp_device
    cfg.sim.warp_device = None if warp_device == "cpu" else warp_device
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    observations, _ = env.reset()
    generator = torch.Generator().manual_seed(seed)
    actions = 0.5 * torch.randn(steps, num_envs, env.action_manager.total_action_dim, generator=generator)
    if perturbed:
        actions += 1.0e-6
    # the group that the policy reads: "actor" in current mjlab, "policy" in older releases
    group = next(iter(observations))
    history = [observations[group].clone()]
    resets = [torch.zeros(num_envs, dtype=torch.bool)]
    times = []
    for step in range(steps):
        start = time.perf_counter()
        observations, _, terminated, truncated, _ = env.step(actions[step])
        times.append(time.perf_counter() - start)
        history.append(observations[group].clone())
        resets.append(resets[-1] | terminated | truncated)
    env.close()
    times.sort()
    return torch.stack(history), torch.stack(resets), times[len(times) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?", default="Mjlab-Velocity-Flat-Unitree-G1")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--devices", nargs="+", default=["cpu", "metal"])
    parser.add_argument("--graph-conditional", action="store_true", help="keep the solver's early exit on Metal")
    parser.add_argument("--sim", nargs="*", default=[], help="integer settings of cfg.sim, such as njmax=128")
    args = parser.parse_args()

    results = {}
    for device in args.devices:
        observations, resets, median = run(
            args.task, device, args.num_envs, args.steps, args.seed, args.graph_conditional, args.sim
        )
        results[device] = (observations, resets)
        rate = args.num_envs / median
        print(f"{device:6s} {median * 1e3:8.2f} ms/step  {rate:10.0f} env steps/s  finite={bool(observations.isfinite().all())}")
    if len(results) == 2:
        (first, first_resets), (second, second_resets) = results.values()
        # An environment that was reset draws a new random state, and a reset that the two runs do not
        # share makes their observations unrelated from then on. Compare the others.
        running = ~(first_resets | second_resets)
        difference = (first - second).abs().amax(dim=2)
        print("step: environments not reset yet, resets in one run only, median / 99th percentile / largest difference")
        for step in range(difference.shape[0]):
            values = difference[step][running[step]]
            unshared = int((first_resets[step] != second_resets[step]).sum())
            if len(values) == 0:
                break
            print(
                f"  {step:3d}: {len(values):6d} {unshared:4d}   {values.median():.1e} / "
                f"{values.quantile(0.99) if len(values) < 16_000_000 else float('nan'):.1e} / {values.max():.1e}"
            )


if __name__ == "__main__":
    main()
