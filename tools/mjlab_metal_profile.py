"""Break down where an environment step of an mjlab task spends its time with the simulation on Metal.

Part 1 times the stages of plain steps: the simulation calls, the kernel launches inside them (which only
queue work), and every wait for the GPU with the code that asked for it.
Part 2 waits for the GPU after every launch, which attributes the time to kernels. A trivial kernel
measures the fixed cost of such a wait, which is subtracted to estimate the time the GPU computes.
--focus waits only around the launches of the named kernels instead, which disturbs the rest of the step
far less than part 2 and so gives steadier times for a few kernels.

Usage: tools/microduck.sh python "$PWD/tools/mjlab_metal_profile.py" Mjlab-Velocity-Flat-MicroDuck --num-envs 4096
"""

import argparse
import collections
import sys
import time

import torch
import warp as wp
import warp._src.context as context

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

clock = time.perf_counter
totals = collections.defaultdict(lambda: [0, 0.0])  # name: [calls, seconds]
kernels = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])  # key: [launches, queue seconds, wait seconds, dim]
wait_after_launch = False
focus = []  # parts of the keys of the kernels to wait around
focused = collections.defaultdict(list)  # key: seconds of each launch, with the wait for it
allocated = [0]  # bytes


def add(name, seconds):
    entry = totals[name]
    entry[0] += 1
    entry[1] += seconds


def timed(name, function):
    def wrapper(*args, **kwargs):
        start = clock()
        try:
            return function(*args, **kwargs)
        finally:
            add(name, clock() - start)

    return wrapper


def host_caller():
    """Name the Warp function that needed host memory and the code outside Warp that called it."""
    frame = sys._getframe(2)
    api = None
    while frame is not None:
        filename = frame.f_code.co_filename
        if "/warp/_src/" not in filename:
            return f"{api} <- {'/'.join(filename.split('/')[-2:])}:{frame.f_code.co_name}"
        api = frame.f_code.co_name
        frame = frame.f_back
    return str(api)


def patch_warp():
    synchronize_host_memory = context._synchronize_host_memory

    def host_wait(device):
        start = clock()
        synchronize_host_memory(device)
        if device.is_metal:
            seconds = clock() - start
            add("host wait", seconds)
            add("host wait: " + host_caller(), seconds)

    context._synchronize_host_memory = host_wait
    wp.synchronize_device = timed("settle wait", wp.synchronize_device)

    def patch_launch(name):
        launch = getattr(wp, name)

        def wrapper(kernel, *args, **kwargs):
            if focus and any(part in kernel.key for part in focus):
                context.runtime.core.wp_metal_synchronize()
                start = clock()
                result = launch(kernel, *args, **kwargs)
                context.runtime.core.wp_metal_synchronize()
                focused[kernel.key].append(clock() - start)
                return result
            start = clock()
            result = launch(kernel, *args, **kwargs)
            queued = clock()
            add("launch", queued - start)
            if wait_after_launch:
                context.runtime.core.wp_metal_synchronize()
                entry = kernels[kernel.key]
                entry[0] += 1
                entry[1] += queued - start
                entry[2] += clock() - queued
                dim = kwargs.get("dim", args[0] if args else 0)
                entry[3] = max(entry[3], int(torch.tensor(dim).prod()))
            return result

        setattr(wp, name, wrapper)

    patch_launch("launch")
    patch_launch("launch_tiled")

    allocate = context.MetalAllocator.allocate
    deallocate = context.MetalAllocator.deallocate

    def timed_allocate(self, size_in_bytes):
        start = clock()
        ptr = allocate(self, size_in_bytes)
        add("metal allocate", clock() - start)
        allocated[0] += size_in_bytes
        return ptr

    def timed_deallocate(self, ptr, size_in_bytes):
        start = clock()
        deallocate(self, ptr, size_in_bytes)
        add("metal deallocate", clock() - start)

    context.MetalAllocator.allocate = timed_allocate
    context.MetalAllocator.deallocate = timed_deallocate


@wp.kernel
def noop_kernel(x: wp.array[float]):
    x[wp.tid()] = 1.0


def main():
    global wait_after_launch
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--no-pool", action="store_true", help="release freed Metal buffers instead of reusing them")
    parser.add_argument("--plain-only", action="store_true", help="skip the part that waits after every launch")
    parser.add_argument("--focus", default="", help="comma-separated parts of kernel names to time on their own")
    parser.add_argument("--sim", nargs="*", default=[], help="integer settings of cfg.sim, such as njmax=128")
    args = parser.parse_args()
    allocator = wp.get_device("metal").default_allocator
    if args.no_pool:
        allocator.idle_limit = 0

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.warp_device = "metal"
    for setting in args.sim:
        key, value = setting.split("=")
        setattr(cfg.sim, key, int(value))
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    actions = 0.5 * torch.randn(args.num_envs, env.action_manager.total_action_dim)
    for _ in range(5):
        env.step(actions)

    patch_warp()
    for name in ("step", "forward", "sense", "reset"):
        if hasattr(env.sim, name):
            setattr(env.sim, name, timed("sim." + name, getattr(env.sim, name)))

    # Part 1: plain steps.
    totals.clear()
    allocated[0] = 0
    start = clock()
    for _ in range(args.steps):
        env.step(actions)
    total = (clock() - start) / args.steps
    print(f"\n== plain steps, {args.num_envs} environments: {total * 1e3:.1f} ms per environment step, "
          f"{args.num_envs / total:.0f} environment steps/s, decimation {env.cfg.decimation}")
    print(f"{'per environment step':58s} {'calls':>8s} {'ms':>9s} {'share':>6s}")
    for name, (calls, seconds) in sorted(totals.items(), key=lambda item: -item[1][1]):
        per_step = seconds / args.steps
        print(f"{name[:58]:58s} {calls / args.steps:8.1f} {per_step * 1e3:9.2f} {per_step / total:6.1%}")
    print(f"Metal memory requested per environment step: {allocated[0] / args.steps / 2**20:.1f} MiB, "
          f"idle buffers kept for reuse: {allocator.idle_bytes / 2**20:.1f} MiB")
    inside = sum(totals[name][1] for name in ("sim.step", "sim.forward", "sim.sense", "sim.reset")) / args.steps
    print(f"{'outside the simulation calls (managers, PyTorch)':58s} {'':8s} {(total - inside) * 1e3:9.2f} "
          f"{(total - inside) / total:6.1%}")

    if args.focus:
        focus.extend(args.focus.split(","))
        start = clock()
        for _ in range(args.steps):
            env.step(actions)
        total = (clock() - start) / args.steps
        focus.clear()
        print(f"\n== waiting around the focused kernels: {total * 1e3:.1f} ms per environment step")
        print(f"{'kernel':52s} {'launches':>8s} {'median ms':>10s} {'fastest':>8s} {'ms/step':>9s}")
        for key, seconds in sorted(focused.items(), key=lambda item: -sum(item[1])):
            seconds.sort()
            print(f"{key[-52:]:52s} {len(seconds) / args.steps:8.1f} {seconds[len(seconds) // 2] * 1e3:10.3f} "
                  f"{seconds[0] * 1e3:8.3f} {sum(seconds) / args.steps * 1e3:9.2f}")
        env.close()
        return

    if args.plain_only:
        env.close()
        return

    # Part 2: wait after every launch.
    x = wp.zeros(1, dtype=float, device="metal")
    wp.synchronize_device("metal")
    waits = []
    for _ in range(300):
        wp.launch(noop_kernel, dim=1, inputs=[x], device="metal")
        start = clock()
        context.runtime.core.wp_metal_synchronize()
        waits.append(clock() - start)
    waits.sort()
    fixed = waits[len(waits) // 2]
    totals.clear()
    wait_after_launch = True
    steps = max(args.steps // 4, 3)
    start = clock()
    for _ in range(steps):
        env.step(actions)
    slow = (clock() - start) / steps
    wait_after_launch = False

    launches = sum(entry[0] for entry in kernels.values()) / steps
    waited = sum(entry[2] for entry in kernels.values()) / steps
    queued = sum(entry[1] for entry in kernels.values()) / steps
    computing = sum(max(entry[2] - entry[0] * fixed, 0.0) for entry in kernels.values()) / steps
    print(f"\n== waiting after every launch: {slow * 1e3:.1f} ms per environment step, {launches:.0f} launches, "
          f"fixed cost of a wait {fixed * 1e6:.0f} us")
    print(f"   queueing {queued * 1e3:.1f} ms, waiting {waited * 1e3:.1f} ms, "
          f"of which the GPU computes about {computing * 1e3:.1f} ms")
    print(f"{'kernel':52s} {'launches':>8s} {'dim':>9s} {'queue ms':>9s} {'GPU ms':>9s} {'share':>6s}")
    def gpu_time(entry):
        return max(entry[2] - entry[0] * fixed, 0.0)

    for key, entry in sorted(kernels.items(), key=lambda item: -gpu_time(item[1]))[: args.top]:
        print(f"{key[-52:]:52s} {entry[0] / steps:8.1f} {entry[3]:9d} {entry[1] / steps * 1e3:9.2f} "
              f"{gpu_time(entry) / steps * 1e3:9.2f} {gpu_time(entry) / steps / max(computing, 1e-9):6.1%}")
    env.close()


if __name__ == "__main__":
    main()
