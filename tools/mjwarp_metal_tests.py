"""Run the tests of MuJoCo Warp with Metal as the default device, and list those that fail there.

Every test module runs in a process of its own, so that a module that hangs or that ends the interpreter does
not end the run. A test that fails on Metal runs again on the CPU, which tells what the device gets wrong from
what fails in this MuJoCo Warp with this MuJoCo anyway.

Save your work before running this. The time limit ends a process, not what the GPU is doing: on 2026-12-04
a kernel of `derivative_test` (MuJoCo Warp 4.0.1) kept the GPU of an Apple M3 Max busy until the window
server stopped answering, and macOS restarted the machine after two minutes. The modules from that one on
have not been run since.

Usage, with MuJoCo Warp and the Warp fork on the module path:
       python tools/mjwarp_metal_tests.py [--modules collision_gjk_test ...] [--timeout 1800]
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time
import unittest


def one(device, module, names):
    """Run a test module, or the named tests of it, and print what failed as a line of JSON."""
    import warp as wp
    from absl import flags

    flags.FLAGS(sys.argv[:1])
    wp.config.quiet = True
    wp.set_device(device)
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromNames(names) if names else loader.loadTestsFromName(f"mujoco_warp._src.{module}")
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=0).run(suite)
    failed = {test.id(): text.strip().splitlines()[-1][:300] for test, text in result.failures + result.errors}
    print("RESULT " + json.dumps({"ran": result.testsRun, "skipped": len(result.skipped), "failed": failed}))


def run(device, module, names, timeout):
    """The result of `one()` in a process of its own, or the reason why there is none."""
    command = [sys.executable, __file__, "--one", device, module, *names]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"no result after {timeout} s"
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:]), None
    last = (done.stderr.strip().splitlines() or ["no output"])[-1]
    return None, f"exit code {done.returncode}: {last[:300]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modules", nargs="*", help="test modules of mujoco_warp._src, all by default")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds that a module may take")
    parser.add_argument("--one", nargs="+", metavar=("DEVICE", "MODULE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args.one[0], args.one[1], args.one[2:])

    import mujoco_warp

    source = pathlib.Path(mujoco_warp.__file__).parent / "_src"
    modules = args.modules or sorted(path.stem for path in source.glob("*_test.py"))
    ran = skipped = 0
    metal_only, both, broken = {}, {}, {}
    start = time.perf_counter()
    for module in modules:
        began = time.perf_counter()
        result, reason = run("metal", module, [], args.timeout)
        if result is None:
            broken[module] = reason
            print(f"{module}: {reason}", flush=True)
            continue
        ran += result["ran"]
        skipped += result["skipped"]
        on_cpu = {}
        if result["failed"]:
            again, reason = run("cpu", module, list(result["failed"]), args.timeout)
            on_cpu = again["failed"] if again else dict.fromkeys(result["failed"], reason)
        for name, text in result["failed"].items():
            (both if name in on_cpu else metal_only)[name] = text
        print(
            f"{module}: {result['ran']} tests, {len(result['failed'])} failed on Metal, {len(on_cpu)} of them on"
            f" the CPU as well ({time.perf_counter() - began:.0f} s)",
            flush=True,
        )

    failed = len(metal_only) + len(both)
    print(
        f"\nMuJoCo Warp {mujoco_warp.__version__}: {ran} tests in {len(modules) - len(broken)} modules with Metal as"
        f" the default device, {ran - failed} passed ({skipped} of them skipped), {len(metal_only)} failed on Metal"
        f" only, {len(both)} failed on the CPU as well, {len(broken)} modules gave no result"
        f" ({(time.perf_counter() - start) / 60:.0f} min)"
    )
    for title, group in (("Failed on Metal only", metal_only), ("Failed on the CPU as well", both), ("No result", broken)):
        if group:
            print(f"\n{title}:")
            for name, text in sorted(group.items()):
                print(f"- {name.removeprefix('mujoco_warp._src.')}: {text}")


if __name__ == "__main__":
    main()
