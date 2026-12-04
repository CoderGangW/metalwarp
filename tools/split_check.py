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
- the names that the export of a policy reads are there,
- with the actions left to the workers (MJLAB_WORKERS_ACT): the trainer still chooses those of the first
  iteration of a new actor, whose statistics of the observations are empty; after that the steps that the
  trainer stores are those of the workers, row by row, their log-probabilities and means are those of the
  trainer's actor as it was when the iteration began, also after its weights have changed, and time-outs,
  the log and the step counter are as before.

Usage: tools/microduck.sh python ../tools/split_check.py [--workers 3] [--envs 50] [--device metal|cpu]
       [--rl-device cpu|mps] [--task Mjlab-Velocity-Flat-MicroDuck]
"""

import argparse
import copy
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.rl import MjlabOnPolicyRunner, exporter_utils
from mjlab.rl.split_env import SplitVecEnv, merge_logs
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def iteration(alg, env, obs):
    """Collect the steps of an iteration as the trainer does, and return what the environment gave for each."""
    alg.storage.clear()
    given = []
    with torch.inference_mode():
        for _ in range(alg.storage.num_transitions_per_env):
            actions = alg.act(obs.to(alg.device))
            obs, rewards, dones, extras = env.step(actions.to(env.device))
            given.append((obs, rewards, dones, extras))
            alg.process_env_step(obs.to(alg.device), rewards.to(alg.device), dones.to(alg.device), extras)
    return obs, given


def off_the_actor(alg, actor, given):
    """The largest differences between the stored log-probabilities and means of the actions and those that
    `actor` gives for the stored observations, over the steps after the first."""
    stored, log_prob, mean = alg.storage, 0.0, 0.0
    with torch.inference_mode():
        for step in range(1, len(given)):
            actor(stored.observations[step], stochastic_output=True)
            there = actor.get_output_log_prob(stored.actions[step])
            log_prob = max(log_prob, (there - stored.actions_log_prob[step, :, 0]).abs().max().item())
            mean = max(mean, (actor.output_mean - stored.distribution_params[0][step]).abs().max().item())
    return log_prob, mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--envs", type=int, default=50)
    parser.add_argument("--device", default="metal", help="Warp device of the simulations")
    parser.add_argument("--rl-device", default="cpu", help="device of the policy, as MJLAB_RL_DEVICE of train")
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

        # The actions left to the workers.
        agent = load_rl_cfg(args.task)
        runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, asdict(agent), device=args.rl_device)
        alg = runner.alg
        alg.train_mode()
        env.act_ahead(alg)
        steps = alg.storage.num_transitions_per_env
        clip = agent.clip_actions or float("inf")

        def echoed(given):
            # an action is in the next observation of its row, unless the environment of the row was reset
            for step in range(steps):
                kept = given[step][2] == 0
                echo = given[step][0]["actor"][:, start : start + env.num_actions]
                assert torch.equal(echo[kept], alg.storage.actions[step].cpu().clamp(-clip, clip)[kept]), step
                assert torch.equal(alg.storage.dones[step, :, 0].cpu().bool(), given[step][2].bool())
                if step + 1 < steps:
                    assert torch.equal(alg.storage.observations[step + 1]["actor"].cpu(), given[step][0]["actor"])

        # A new actor: the trainer chooses, and updates the statistics of the observations after every step.
        before = copy.deepcopy(alg.actor)
        counter = base.common_step_counter
        obs, given = iteration(alg, env, env.get_observations())
        echoed(given)
        trainer = off_the_actor(alg, before, given)
        assert trainer[0] > 1e-2, trainer
        assert base.common_step_counter == counter + steps

        # From then on the workers choose, with the actor as it is when the iteration begins.
        lengths = torch.zeros(args.envs, dtype=torch.long)
        lengths[chosen] = env.max_episode_length - 1
        env.episode_length_buf = lengths
        before = copy.deepcopy(alg.actor)
        obs, given = iteration(alg, env, obs)
        echoed(given)
        workers = off_the_actor(alg, before, given)
        assert max(workers) < 1e-4, workers
        assert torch.equal(given[0][3]["time_outs"], expected), given[0][3]["time_outs"].nonzero().flatten()
        assert given[0][3]["log"]["Episode_Termination/time_out"] >= len(chosen), given[0][3]["log"]
        assert base.common_step_counter == counter + 2 * steps

        # An update changes the weights of the actor: the workers act with what the trainer has then.
        # (The copy is made first: the actor holds a distribution of its last step, which cannot be copied
        # once the weights under it have changed.)
        updated = copy.deepcopy(alg.actor)
        with torch.inference_mode():
            for parameter, twin in zip(alg.actor.parameters(), updated.parameters(), strict=True):
                noise = 0.01 * torch.randn_like(parameter)
                parameter.add_(noise)
                twin.add_(noise)
        obs, given = iteration(alg, env, obs)
        echoed(given)
        assert max(off_the_actor(alg, updated, given)) < 1e-4, off_the_actor(alg, updated, given)
        assert off_the_actor(alg, before, given)[0] > 1e-2, off_the_actor(alg, before, given)

        # while the workers take their steps they answer nothing else
        alg.storage.clear()
        alg.act(obs.to(alg.device))
        try:
            env.call("get_step_counter")
            raise AssertionError("a command reached the workers in the middle of an iteration")
        except RuntimeError as error:
            assert "taking the steps" in str(error), error
        print(
            f"{args.workers} workers, {args.envs} environments on {args.device}: actions, episode lengths, "
            f"time-outs of rows {chosen.tolist()}, the log, the step counter and the names of "
            f"{len(metadata['joint_names'])} joints are as expected. With the actions left to the workers: the steps of "
            f"{steps} are stored row by row, and their log-probabilities and means are within {workers[0]:.1e} and "
            f"{workers[1]:.1e} of the actor's at the start of the iteration, also after its weights have changed "
            f"({trainer[0]:.1e} and {trainer[1]:.1e} when the trainer chooses and updates the statistics of the "
            f"observations step by step)"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
