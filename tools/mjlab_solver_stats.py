"""Print how full the constraint and contact arrays of an mjlab task get and how many iterations its solver needs.

Reads, after every physics step and every forward call of the environment, the number of constraint rows
of each world (against njmax), the contacts of each world (against the total that nconmax allows), the
pairs of geoms that the broadphase found, and the iterations that the solver ran for each world. The
convex collisions take some of those pairs, and nccdmax is the room that they have for them in each world.
A loop that stops once every world has converged runs as many iterations as the slowest world of the step,
so that maximum is printed as a distribution too.

Usage: tools/microduck.sh python <this file> <task> [--num-envs N] [--steps N] [--action-scale X]
       [--sim key=value ...] [--device metal|cpu]
"""

import argparse

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sim.sim import Simulation
from mjlab.tasks.registry import load_env_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200, help="environment steps")
    parser.add_argument("--action-scale", type=float, default=0.5, help="standard deviation of the random actions")
    parser.add_argument("--device", default="metal", help="Warp device of the simulation")
    parser.add_argument("--sim", nargs="*", default=[], help="integer settings of cfg.sim, such as njmax=128")
    args = parser.parse_args()

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.warp_device = None if args.device == "cpu" else args.device
    for setting in args.sim:
        key, value = setting.split("=")
        setattr(cfg.sim, key, int(value))

    records = []  # per simulation call: (nefc per world, contacts per world, iterations per world, pairs of all worlds)

    def recorded(call):
        def wrapper(self):
            call(self)
            data = self.data
            contacts = int(data.nacon[0])
            worlds = data.contact.worldid[:contacts].long()
            records.append(
                (
                    data.nefc[:].clone(),
                    torch.bincount(worlds, minlength=args.num_envs),
                    data.solver_niter[:].clone(),
                    int(data.ncollision[0]),
                )
            )

        return wrapper

    Simulation.step = recorded(Simulation.step)
    Simulation.forward = recorded(Simulation.forward)

    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    records.clear()
    generator = torch.Generator().manual_seed(0)
    for _ in range(args.steps):
        env.step(args.action_scale * torch.randn(args.num_envs, env.action_manager.total_action_dim, generator=generator))

    sim = env.sim
    model, data = sim.wp_model, sim.wp_data
    mj_model = sim.mj_model
    print(
        f"{args.task}, {args.num_envs} environments, {args.steps} environment steps, {len(records)} simulation calls, "
        f"action scale {args.action_scale}"
    )
    print(
        f"model: nv {mj_model.nv}, nu {mj_model.nu}, ngeom {mj_model.ngeom}, cone {int(mj_model.opt.cone)}, "
        f"iterations {model.opt.iterations}, ls_iterations {model.opt.ls_iterations}, "
        f"njmax {data.njmax}, contacts allowed in total {data.naconmax} ({data.naconmax / args.num_envs:.0f} per world)"
    )
    env.close()

    nefc = torch.stack([record[0] for record in records]).float()
    contacts = torch.stack([record[1] for record in records]).float()
    iterations = torch.stack([record[2] for record in records])

    def line(name, values, limit):
        per_call = values.max(dim=1).values
        print(
            f"{name}: mean {values.mean():.1f}, 99.9th percentile {values.flatten().kthvalue(int(0.999 * values.numel())).values:.0f}, "
            f"largest of a call: median {per_call.median():.0f}, max {per_call.max():.0f}; limit {limit}"
        )

    line("constraint rows per world", nefc, data.njmax)
    line("contacts per world", contacts, f"{data.naconmax} in total")
    print(f"contacts of all worlds, largest: {contacts.sum(dim=1).max():.0f} of {data.naconmax}")
    pairs = max(record[3] for record in records)
    print(
        f"pairs of the broadphase, all worlds, largest: {pairs} ({pairs / args.num_envs:.2f} per world); the convex "
        f"collisions have room for {data.naccdmax} ({data.naccdmax / args.num_envs:.0f} per world)"
    )

    limit = model.opt.iterations
    counts = torch.bincount(iterations.flatten().long(), minlength=limit + 1)
    share = counts.float() / counts.sum()
    print("solver iterations per world and call, share of worlds:")
    print("  " + ", ".join(f"{i}: {share[i] * 100:.1f}%" for i in range(len(share)) if counts[i]))
    print(f"  mean {iterations.float().mean():.2f} of {limit}")
    slowest = iterations.max(dim=1).values
    counts = torch.bincount(slowest.long(), minlength=limit + 1)
    print("iterations of the slowest world of a call, share of calls:")
    print("  " + ", ".join(f"{i}: {counts[i] / len(slowest) * 100:.1f}%" for i in range(len(counts)) if counts[i]))


if __name__ == "__main__":
    main()
