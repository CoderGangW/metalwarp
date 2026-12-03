"""Measure, inside one run, what a change costs in a step of worker processes that step the MicroDuck task.

Each worker steps its share of the environments with a trained policy on the CPU, at the curriculum stage of
the checkpoint and with episodes that start at random lengths, and all workers start every step together,
as the workers of the patch to mjlab do. Runs differ by more than most changes do, so the change is on in
every other block of steps and off in the blocks between, in all workers at once: its cost is the mean time
of a step in a block with the change, minus that of the two blocks around it.

--toggle none     nothing changes, which shows what the comparison itself gives
--toggle bam      the actuator model is computed twice where it is computed once, with one result
--toggle spin     each call of the actuator model is followed by --spin-ms of spinning on the CPU
--toggle noop     --noop launches of four small kernels in turn, one thread for each world, follow every
                  physics step in a graph of their own (one launch while the change is off)
--toggle sync     a graph of one small kernel is launched and waited for before each call of the actuator
                  model, as a model that ran on the GPU and returned its result would be
--toggle lock     the workers take turns at the GPU: a step or a forward call of the simulation, with its
                  wait, holds a lock that they share
--toggle regraph  the constants that a model derives after a randomization are recomputed by a graph, which
                  is captured at the first use, where mjlab calls the function of MuJoCo Warp

Usage: tools/microduck.sh python ../tools/worker_toggles.py <checkpoint> --toggle <name> [--workers 3]
       [--threads N] [--envs 4096] [--steps 400] [--block 10]    (the checkpoint relative to microduck_rl)
"""

import argparse
import itertools
import multiprocessing
import statistics
import time

import warp as wp

# What the toggles switch in a worker, and what a worker adds up: [off, on] where the arm of the step matters.
state = {"arm": 0, "bam": 1, "spin": 0.0, "follow": None, "sync": None, "lock": False, "regraph": False}
total = {"model_calls": 0, "model": 0.0, "simulation": [0.0, 0.0], "recompute": [0.0, 0.0], "recompute_calls": 0, "launches": 0}


@wp.kernel
def small_a(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = a[tid] + b[tid] + c[tid] + d[tid]


@wp.kernel
def small_b(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = a[tid] * 0.5 - b[tid] + c[tid] * d[tid]


@wp.kernel
def small_c(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = wp.min(a[tid], b[tid]) + wp.max(c[tid], d[tid])


@wp.kernel
def small_d(a: wp.array[float], b: wp.array[float], c: wp.array[float], d: wp.array[float], out: wp.array[float]):
    tid = wp.tid()
    out[tid] = (a[tid] - b[tid]) * 0.25 + c[tid] - d[tid]


def small_graph(count, worlds):
    """A graph of `count` launches, each of which writes what the next ones read."""
    arrays = [wp.zeros(worlds, dtype=float, device="metal") for _ in range(5)]
    kernels = [small_a, small_b, small_c, small_d]
    with wp.ScopedDevice("metal"), wp.ScopedCapture() as capture:
        for index in range(count):
            turn = arrays[index % 5 :] + arrays[: index % 5]
            wp.launch(kernels[index % 4], dim=worlds, inputs=turn[:4], outputs=turn[4:])
    return capture.graph


def patch_actuator_model():
    """Time the actuator model, and compute it state["bam"] times for one result: with the same inputs, and
    with the state that a call leaves behind restored before the next."""
    import torch
    from bam.mjlab import BamActuator

    compute = BamActuator.compute
    checked = [0]

    def patched(self, cmd):
        total["model_calls"] += 1
        if state["sync"] is not None:
            wp.capture_launch(state["sync"])
            wp.synchronize_device("metal")
        previous = self._prev_motor_torque
        repeats = []
        for _ in range(state["bam"] - 1):
            repeats.append(compute(self, cmd))
            self._prev_motor_torque = previous
        start = time.perf_counter()
        result = compute(self, cmd)
        total["model"] += time.perf_counter() - start
        if repeats and checked[0] < 20:  # the repeats change nothing: checked on the first calls only
            assert torch.equal(repeats[0], result)
            checked[0] += 1
        if state["spin"]:
            end = time.perf_counter() + state["spin"]
            while time.perf_counter() < end:
                pass
        return result

    BamActuator.compute = patched


def patch_simulation(lock):
    """Time the calls of the simulation, with the lock, the graph that follows a step, and the graph of the
    constants where the toggles ask for them, and count the launches that Python issues."""
    from mjlab.sim.sim import Simulation
    from mujoco_warp._src import io

    launch = wp.launch

    def counting(*args, **kwargs):
        total["launches"] += 1
        return launch(*args, **kwargs)

    wp.launch = counting

    def timed(method):
        def wrapper(self):
            start = time.perf_counter()
            if state["lock"]:
                with lock:
                    method(self)
            else:
                method(self)
            total["simulation"][state["arm"]] += time.perf_counter() - start

        return wrapper

    Simulation.step = timed(Simulation.step)
    Simulation.forward = timed(Simulation.forward)

    launch_graph = wp.capture_launch

    def following(graph, *args, **kwargs):
        launch_graph(graph, *args, **kwargs)
        if state["follow"] is not None and graph is state["simulation"].step_graph:
            launch_graph(state["follow"])  # before the wait of the step

    wp.capture_launch = following

    def subtree_mass(m, d):
        """set_const_fixed() without its count of the bodies that gravity compensation applies to, which the
        host reads from the device and a capture therefore cannot record."""
        wp.launch(io._init_subtreemass, dim=(d.nworld, m.nbody), inputs=[m.body_mass], outputs=[m.body_subtreemass])
        for tree in reversed(m.body_tree):
            wp.launch(io._accumulate_subtreemass, dim=(d.nworld, tree.size), inputs=[m.body_parentid, m.body_subtreemass, tree])

    direct = Simulation.recompute_constants
    graphs = {}

    def recompute(self, level):
        start = time.perf_counter()
        total["recompute_calls"] += 1
        if state["regraph"]:
            with wp.ScopedDevice(self.wp_device):
                if level not in graphs:
                    original, io.set_const_fixed = io.set_const_fixed, subtree_mass
                    try:
                        with wp.ScopedCapture() as capture:
                            getattr(io, level.name)(self._wp_model, self._wp_data)
                    finally:
                        io.set_const_fixed = original
                    graphs[level] = capture.graph
                launch_graph(graphs[level])
                self._settle()
        else:
            direct(self, level)
        total["recompute"][state["arm"]] += time.perf_counter() - start

    Simulation.recompute_constants = recompute


def worker(index, args, envs, conn, lock):
    from dataclasses import asdict

    import torch

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    if args.threads:
        torch.set_num_threads(args.threads)
    patch_actuator_model()
    patch_simulation(lock)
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
    state["simulation"] = env.unwrapped.sim
    one = small_graph(1, envs)
    many = small_graph(args.noop, envs) if args.toggle == "noop" else None
    if many:
        state["follow"] = one
    in_step = [0.0, 0.0]
    with torch.no_grad():
        for _ in range(args.warmup):
            obs, *_ = env.step(policy(obs))
        for key, value in total.items():
            total[key] = [0.0, 0.0] if isinstance(value, list) else 0
        conn.send("ready")
        conn.recv()
        for step in range(args.steps):
            conn.recv()
            on = (step // args.block) % 2
            state["arm"] = on
            if args.toggle == "bam":
                state["bam"] = 1 + on
            elif args.toggle == "spin":
                state["spin"] = on * args.spin_ms / 1000
            elif args.toggle == "noop":
                state["follow"] = many if on else one
            elif args.toggle == "sync":
                state["sync"] = one if on else None
            elif args.toggle in ("lock", "regraph"):
                state[args.toggle] = bool(on)
            actions = policy(obs)
            start = time.perf_counter()
            obs, *_ = env.step(actions)
            in_step[on] += time.perf_counter() - start
            conn.send(None)
    conn.send((in_step, total))
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--toggle", choices=["none", "bam", "spin", "noop", "sync", "lock", "regraph"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--block", type=int, default=10, help="steps before the change turns on or off")
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--threads", type=int, help="PyTorch threads of a worker: one unless set, as in the patch to mjlab")
    parser.add_argument("--spin-ms", type=float, default=1.0)
    parser.add_argument("--noop", type=int, default=1000)
    args = parser.parse_args()
    if args.threads is None:
        args.threads = 1 if args.workers > 1 else 0  # a single process keeps the threads that it starts with

    context = multiprocessing.get_context("spawn")
    shares = [args.envs // args.workers + (index < args.envs % args.workers) for index in range(args.workers)]
    lock = context.Lock()
    pipes, processes = [], []
    for index, envs in enumerate(shares):
        ours, theirs = context.Pipe()
        process = context.Process(target=worker, args=(index, args, envs, theirs, lock), daemon=True)
        process.start()
        pipes.append(ours)
        processes.append(process)
    for pipe in pipes:
        assert pipe.recv() == "ready"
    for pipe in pipes:
        pipe.send("go")
    stamps = [time.perf_counter()]
    for _ in range(args.steps):
        for pipe in pipes:
            pipe.send(None)
        for pipe in pipes:
            pipe.recv()
        stamps.append(time.perf_counter())
    results = [pipe.recv() for pipe in pipes]
    for process in processes:
        process.join()

    steps = [1e3 * (after - before) for before, after in itertools.pairwise(stamps)]
    blocks = [statistics.fmean(steps[start : start + args.block]) for start in range(0, args.steps, args.block)]
    costs = [blocks[k] - (blocks[k - 1] + blocks[k + 1]) / 2 for k in range(1, len(blocks) - 1, 2)]
    error = statistics.stdev(costs) / len(costs) ** 0.5 if len(costs) > 1 else float("nan")
    count = [sum(1 for step in range(args.steps) if (step // args.block) % 2 == arm) for arm in (0, 1)]

    def per_step(values):  # milliseconds a step of each worker, with the change off and on
        return " and ".join("/".join(f"{1e3 * value[arm] / max(count[arm], 1):.1f}" for value in values) for arm in (0, 1))

    print(
        f"RESULT toggle {args.toggle}, {args.workers} workers, PyTorch threads in each {args.threads or 'as they start'}, {args.envs} environments: "
        f"a step takes {statistics.fmean(blocks[0::2]):.2f} ms off and {statistics.fmean(blocks[1::2]):.2f} ms on, "
        f"cost {statistics.fmean(costs):.2f} +- {error:.2f} ms (median {statistics.median(costs):.2f}, {len(costs)} blocks)"
    )
    print(f"  per worker, off and on: env.step {per_step([result[0] for result in results])} ms")
    print(
        f"  of which in the step and forward calls of the simulation {per_step([result[1]['simulation'] for result in results])} ms"
    )
    print(f"  and in recompute_constants {per_step([result[1]['recompute'] for result in results])} ms")
    first = results[0][1]
    print(
        f"  first worker, per step: {first['model_calls'] / args.steps:.1f} calls of the actuator model that take "
        f"{1e3 * first['model'] / args.steps:.2f} ms, {first['recompute_calls'] / args.steps:.2f} calls of recompute_constants, "
        f"{first['launches'] / args.steps:.1f} launches that Python issues"
    )


if __name__ == "__main__":
    main()
