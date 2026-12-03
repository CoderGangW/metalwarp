"""Check the worker processes of the mjlab 1.3.0 patch (MJLAB_ENV_WORKERS) on a small environment.

The workers step a share of the environments each, and the trainer sees one environment. This steps such
an environment and asserts that
- the workers hold different environments, each with a seed of its own,
- an action comes back in the observation of the row that it was sent to (the actor observes its last
  action as it is),
- episode lengths reach the rows that they are set for: the environments that are set one step short of
  their time limit, and no others, time out in the next step,
- the log adds the time-outs of the workers up, and joins means by the number of environments behind them,
- the step counter that curricula follow counts steps and can be set, as a checkpoint does,
- the names that the export of a policy reads are there.

Usage: tools/microduck.sh python ../tools/split_check.py [--workers 3] [--envs 50] [--device metal|cpu]
       [--task Mjlab-Velocity-Flat-MicroDuck]
"""

import argparse

import torch

import mjlab.tasks  # noqa: F401
from mjlab.rl import exporter_utils
from mjlab.rl.split_env import SplitVecEnv, merge_logs
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--envs", type=int, default=50)
    parser.add_argument("--device", default="metal", help="Warp device of the simulations")
    args = parser.parse_args()

    merged = merge_logs(
        [
            ({"Episode_Termination/a": 2.0, "mean": 1.0}, 2),
            ({"Episode_Termination/a": 5.0, "mean": 4.0}, 0),  # a log that the worker repeats
            ({"Episode_Termination/a": 1.0, "mean": 2.5}, 4),
        ],
        {},
    )
    assert merged == {"Episode_Termination/a": 3.0, "mean": 2.0}, merged
    assert merge_logs([({"mean": 1.0}, 0)], merged) is merged

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.envs
    cfg.sim.warp_device = None if args.device == "cpu" else args.device
    cfg.sim.njmax = 128
    cfg.seed = 42
    env = SplitVecEnv(cfg, "cpu", args.workers, load_rl_cfg(args.task).clip_actions)
    try:
        base = env.unwrapped
        manager = base.observation_manager
        names, widths = manager.active_terms["actor"], manager.group_obs_term_dim["actor"]
        start = sum(width[0] for width in widths[: names.index("actions")])
        obs = env.get_observations()
        assert obs["actor"].shape == (args.envs, sum(width[0] for width in widths)), obs["actor"].shape
        if args.workers > 1:
            # two workers with one seed would hold the same environments
            share, second = args.envs // args.workers, -(-args.envs // args.workers)
            assert not torch.equal(obs["actor"][:share], obs["actor"][second : second + share])

        actions = torch.rand(args.envs, env.num_actions) * 0.2 - 0.1
        obs, rewards, dones, extras = env.step(actions)
        assert rewards.shape == dones.shape == (args.envs,)
        assert not dones.any(), "an environment ended in its first step"
        assert torch.equal(obs["actor"][:, start : start + env.num_actions], actions)

        chosen = torch.arange(0, args.envs, 7)
        lengths = torch.zeros(args.envs, dtype=torch.long)
        lengths[chosen] = env.max_episode_length - 1
        env.episode_length_buf = lengths
        assert torch.equal(env.episode_length_buf, lengths)
        obs, rewards, dones, extras = env.step(torch.zeros(args.envs, env.num_actions))
        expected = torch.zeros(args.envs, dtype=torch.bool)
        expected[chosen] = True
        assert torch.equal(extras["time_outs"], expected), extras["time_outs"].nonzero().flatten()
        assert torch.equal(dones.bool(), expected)
        assert extras["log"]["Episode_Termination/time_out"] == len(chosen), extras["log"]
        assert torch.equal(env.episode_length_buf, (~expected).long())

        assert base.common_step_counter == 2
        base.common_step_counter = 1000
        env.step(torch.zeros(args.envs, env.num_actions))
        assert base.common_step_counter == 1001

        metadata = exporter_utils.get_base_metadata(base, "check")
        assert len(metadata["joint_names"]) == env.num_actions, metadata["joint_names"]
        print(
            f"{args.workers} workers, {args.envs} environments on {args.device}: actions, episode lengths, "
            f"time-outs of rows {chosen.tolist()}, the log, the step counter and the names of "
            f"{len(metadata['joint_names'])} joints are as expected"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
