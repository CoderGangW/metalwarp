"""Time the steps that a training iteration collects, with worker processes that all start every step
together and with workers that each step on their own.

Each worker steps its share of the environments of the MicroDuck task with a trained policy, which it samples
on the CPU, as the workers of tools/worker_toggles.py do. The steps come in bursts, as a trainer collects
them. In lockstep, every worker waits for the main process before each step and the main process for all of
them. Freely, each worker takes the steps of its burst alone and the main process waits for the last. Two
runs differ by more than the arms do, so the arms alternate from burst to burst inside one run: what an arm
costs is the time of its burst minus the mean of the bursts of the first arm around it. Between bursts the
main process computes on mps, as a trainer does when it updates the policy.

--arms lockstep   the workers wait for each other in every step
       free       each worker takes the steps of a burst alone
       stagger    as free, with worker i starting i * --stagger-ms late
       free4      as free, with four PyTorch threads for the policy of a worker, and one for its step

Usage: tools/microduck.sh python ../tools/worker_bursts.py <checkpoint> [--workers 3] [--arms lockstep free]
       [--envs 4096] [--bursts 40] [--burst 24] [--pause-ms 380] [--sleep] [--main-ms 0] [--stagger-ms 16]
       [--deterministic]    (the checkpoint relative to microduck_rl)
"""

import argparse
import multiprocessing
import statistics
import time


def worker(index, args, envs, conn):
    from dataclasses import asdict

    import torch

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    torch.set_num_threads(args.threads)
    cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)
    cfg.scene.num_envs = envs
    cfg.sim.warp_device = "metal"
    cfg.sim.njmax = 128
    cfg.sim.nccdmax = 8
    cfg.seed = 42 + index
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device="cpu")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
    obs = env.get_observations()
    with torch.no_grad():
        for _ in range(args.warmup):
            obs, *_ = env.step(policy(obs, stochastic_output=not args.deterministic))
        conn.send("ready")
        while True:
            message = conn.recv()
            if message is None:
                break
            lockstep, delay, policy_threads = message
            if delay:
                time.sleep(delay)
            in_policy = in_step = 0.0
            resets = 0
            each = []
            start = time.perf_counter()
            for _ in range(args.burst):
                if lockstep:
                    conn.recv()
                a = time.perf_counter()
                torch.set_num_threads(policy_threads)
                actions = policy(obs, stochastic_output=not args.deterministic)
                torch.set_num_threads(args.threads)
                b = time.perf_counter()
                obs, _, dones, _ = env.step(actions)
                each.append(time.perf_counter() - b)
                in_step += each[-1]
                in_policy += b - a
                resets += int(dones.sum())
                if lockstep:
                    conn.send(None)
            conn.send((time.perf_counter() - start, in_policy, in_step, resets, each))
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--arms", nargs="+", default=["lockstep", "free"], choices=["lockstep", "free", "stagger", "free4"])
    parser.add_argument("--bursts", type=int, default=40)
    parser.add_argument("--burst", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--pause-ms", type=float, default=380.0, help="the main process computes on mps this long between bursts")
    parser.add_argument(
        "--main-ms", type=float, default=0.0, help="in lockstep, the main process computes on mps this long in every step"
    )
    parser.add_argument("--stagger-ms", type=float, default=16.0)
    parser.add_argument("--deterministic", action="store_true", help="the workers take the mean action")
    parser.add_argument("--sleep", action="store_true", help="the main process sleeps between bursts instead of computing")
    args = parser.parse_args()

    import torch

    context = multiprocessing.get_context("spawn")
    shares = [args.envs // args.workers + (index < args.envs % args.workers) for index in range(args.workers)]
    pipes, processes = [], []
    for index, envs in enumerate(shares):
        ours, theirs = context.Pipe()
        process = context.Process(target=worker, args=(index, args, envs, theirs), daemon=True)
        process.start()
        pipes.append(ours)
        processes.append(process)

    # What the main process computes while the workers rest: updates of a network of the policy's size.
    net = torch.nn.Sequential(
        torch.nn.Linear(61, 512),
        torch.nn.ELU(),
        torch.nn.Linear(512, 256),
        torch.nn.ELU(),
        torch.nn.Linear(256, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 14),
    ).to("mps")
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    batch = torch.rand(24576, 61, device="mps")

    def compute(seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            loss = net(batch).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss.item()

    for pipe in pipes:
        assert pipe.recv() == "ready"
    walls, details = [], []
    for index in range(args.bursts):
        arm = args.arms[index % len(args.arms)]
        start = time.perf_counter()
        for position, pipe in enumerate(pipes):
            pipe.send(
                (
                    arm == "lockstep",
                    position * args.stagger_ms / 1e3 if arm == "stagger" else 0.0,
                    4 if arm == "free4" else args.threads,
                )
            )
        if arm == "lockstep":
            for _ in range(args.burst):
                for pipe in pipes:
                    pipe.send(None)
                for pipe in pipes:
                    pipe.recv()
                if args.main_ms:
                    compute(args.main_ms / 1e3)
        results = [pipe.recv() for pipe in pipes]
        walls.append(time.perf_counter() - start)
        details.append(results)
        if args.sleep:
            time.sleep(args.pause_ms / 1e3)
        else:
            compute(args.pause_ms / 1e3)
    for pipe in pipes:
        pipe.send(None)
    for process in processes:
        process.join()

    skip = len(args.arms)  # the first round of the arms warms up
    print(
        f"RESULT {args.workers} workers, {args.envs} environments, bursts of {args.burst} steps, pause {args.pause_ms:.0f} ms, main {args.main_ms:.1f} ms a step in lockstep"
    )
    for position, arm in enumerate(args.arms):
        chosen = [index for index in range(skip, args.bursts) if index % len(args.arms) == position]
        times = [1e3 * walls[index] for index in chosen]
        own = [1e3 * statistics.fmean(result[0] for result in details[index]) for index in chosen]
        policy = [1e3 * statistics.fmean(result[1] for result in details[index]) / args.burst for index in chosen]
        step = [1e3 * statistics.fmean(result[2] for result in details[index]) / args.burst for index in chosen]
        resets = [sum(result[3] for result in details[index]) / args.burst for index in chosen]
        print(
            f"  {arm}: burst {statistics.fmean(times):.0f} ms (median {statistics.median(times):.0f}, {len(times)} bursts), {statistics.fmean(times) / args.burst:.1f} ms a step, "
            f"{args.envs * args.burst / statistics.fmean(times) * 1e3:,.0f} env steps/s; a worker's own burst {statistics.fmean(own):.0f} ms, "
            f"policy {statistics.fmean(policy):.2f} ms and env.step {statistics.fmean(step):.1f} ms a step, resets {statistics.fmean(resets):.1f} a step"
        )
        by_step = [
            1e3 * statistics.fmean(result[4][step] for index in chosen for result in details[index]) for step in range(args.burst)
        ]
        print(f"    env.step by its place in the burst: {', '.join(f'{value:.0f}' for value in by_step)} ms")
    # What an arm costs against the first: its burst minus the mean of the bursts of the first arm around it.
    for position, arm in enumerate(args.arms[1:], start=1):
        costs = []
        for index in range(skip + position, args.bursts - len(args.arms) + position, len(args.arms)):
            before, after = index - position, index - position + len(args.arms)
            if after < args.bursts:
                costs.append(1e3 * (walls[index] - (walls[before] + walls[after]) / 2))
        error = statistics.stdev(costs) / len(costs) ** 0.5
        print(
            f"  {arm} against {args.arms[0]}: {statistics.fmean(costs):+.0f} +- {error:.0f} ms a burst, {statistics.fmean(costs) / args.burst:+.2f} +- {error / args.burst:.2f} ms a step ({len(costs)} pairs)"
        )


if __name__ == "__main__":
    main()
