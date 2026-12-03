"""Roll out a trained MicroDuck velocity policy with fixed commands and print what the robots do.

Every command gets the same number of robots, which hold it for the whole run. The settings are those of
training at the stage that the checkpoint reached (noise, randomization, head commands), and the policy
acts without its exploration noise. --pushes keeps the pushes of training, which are left out otherwise.
Prints, for each command, the mean velocity of the base after the first two seconds, how far the robots
that stayed up got from where they started, and the falls.

Usage: tools/microduck.sh python ../tools/microduck_eval.py <checkpoint> [--pushes] [--robots 128]
       [--seconds 20] [--device metal|cpu] [--task Mjlab-Velocity-Flat-MicroDuck]
"""

import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

# forward m/s, to the left m/s, turn to the left rad/s; training draws from ±0.4, ±0.3 and ±1.0
COMMANDS = [
    (0.0, 0.0, 0.0),
    (0.2, 0.0, 0.0),
    (0.4, 0.0, 0.0),
    (-0.3, 0.0, 0.0),
    (0.0, 0.2, 0.0),
    (0.0, 0.0, 0.5),
    (0.0, 0.0, 1.0),
    (0.3, 0.0, 0.6),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--robots", type=int, default=128, help="robots for each command")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--device", default="metal", help="Warp device of the simulation")
    parser.add_argument("--pushes", action="store_true", help="keep the pushes of training")
    args = parser.parse_args()

    cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)
    cfg.scene.num_envs = args.robots * len(COMMANDS)
    cfg.sim.warp_device = None if args.device == "cpu" else args.device
    cfg.sim.njmax = 128  # as in training; the task's default of 1,500 is far more than the robot needs
    if not args.pushes:
        for name in [name for name, event in cfg.events.items() if event.mode == "interval"]:
            del cfg.events[name]

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device="cpu")
    # the load also restores the step counter of the run, which puts the curricula at their stage of that time
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    base = env.unwrapped
    robot = base.scene["robot"]
    twist = base.command_manager.get_term("twist")
    table = torch.tensor(COMMANDS).repeat_interleave(args.robots, dim=0)
    update = twist._update_command

    def fixed_command():
        # the term draws commands again at intervals and sets those of standing robots to zero
        update()
        twist.vel_command_b[:] = table

    twist._update_command = fixed_command
    obs, _ = env.reset()
    assert torch.equal(twist.command, table)
    start = robot.data.root_link_pos_w[:, :2].clone()

    # one step short of the given time: an episode that runs out puts its robot back at the start, as a fall does
    steps, skip = round(args.seconds / base.step_dt) - 1, round(2.0 / base.step_dt)
    velocity = torch.zeros(len(table), 3)
    falls = torch.zeros(len(table))
    with torch.no_grad():
        for step in range(steps):
            obs, _, dones, extras = env.step(policy(obs))
            if step >= skip:
                velocity[:, :2] += robot.data.root_link_lin_vel_b[:, :2]
                velocity[:, 2] += robot.data.root_link_ang_vel_b[:, 2]
            falls += dones.bool() & ~extras["time_outs"]
    velocity /= steps - skip
    assert torch.equal(twist.command, table)
    distance = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - start, dim=1)

    print(
        f"{args.checkpoint}: {args.robots} robots for each command, {args.seconds:g} s, "
        f"pushes {'as in training' if args.pushes else 'off'}, step counter {base.common_step_counter}, "
        f"standing share of training {twist.cfg.rel_standing_envs:g}"
    )
    print(f"{'command (forward, left, turn)':32s}{'mean velocity':28s}{'spread between robots':28s}distance   falls   robots that fell")
    for index, command in enumerate(COMMANDS):
        rows = slice(index * args.robots, (index + 1) * args.robots)
        mean, spread = velocity[rows].mean(dim=0), velocity[rows].std(dim=0)
        up = falls[rows] == 0
        print(
            f"{'  '.join(f'{value:+.2f}' for value in command):32s}"
            f"{'  '.join(f'{value:+.3f}' for value in mean):28s}"
            f"{'  '.join(f'{value:.3f}' for value in spread):28s}"
            f"{distance[rows][up].mean():6.2f} m {int(falls[rows].sum()):7d}   {int((~up).sum())} of {args.robots}"
        )
    env.close()


if __name__ == "__main__":
    main()
