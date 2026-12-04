"""Run the tests of MuJoCo Warp with Metal as the default device, and list those that fail there.

Every test module runs in a process of its own. A test that fails on Metal runs again on the CPU, which
tells what the device gets wrong from what fails in this MuJoCo Warp with this MuJoCo anyway.

Save your work before running this. Metal does not stop a kernel that does not end: on 2026-12-04 a kernel
of `derivative_test` (MuJoCo Warp 4.0.1) kept the GPU of an Apple M3 Max busy, the window server stopped
answering 69 s later, and macOS restarted the machine two minutes after that. The Warp fork has since fixed
what made that kernel endless (a new array from host data overwrote memory that queued kernels still read),
and three things are there for the next one:
- --loop-limit, on by default, makes a thread of a kernel leave its loops after that many iterations, and the
  test fails with an error that names the kernel (`wp.config.metal_loop_limit` of the Warp fork),
- a process that has waited --stall seconds for the GPU writes where it waits to the log and ends itself, and
  the run stops there. The end of a process freed the GPU within a second when measured with a long kernel,
- every test, and with --trace every kernel, is written to --log before it starts, so that the last line names
  what ran if the machine restarts. With --trace every launch also waits for the GPU.

Usage, with MuJoCo Warp and the Warp fork on the module path:
       python tools/mjwarp_metal_tests.py [--modules derivative_test ...] [--tests name ...] [--loop-limit 10000000]
       [--stall 30] [--log logs/mjwarp_metal_tests.log] [--trace] [--timeout 1800]
"""

import argparse
import faulthandler
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import unittest

STALLED = 3  # exit code of a process that ended itself because the GPU did not answer


def one(args):
    """Run a test module, or the named tests of it, and print what failed as a line of JSON."""
    device, module, *names = args.one
    if args.trace:
        os.environ["WARP_METAL_SYNCHRONOUS"] = "1"  # read when warp is imported

    import warp as wp
    from absl import flags

    flags.FLAGS(sys.argv[:1])
    wp.config.quiet = True
    if device == "metal":
        wp.config.metal_loop_limit = args.loop_limit
    wp.set_device(device)

    log = open(args.log, "a")
    current = [None]

    def note(text):
        log.write(f"{time.strftime('%H:%M:%S')} {device} {text}\n")
        log.flush()
        os.fsync(log.fileno())

    # The calls of the native library that wait for the GPU.
    core = wp._src.context.runtime.core
    waiting = [None]

    def watched(function):
        def call(*arguments):
            waiting[0] = time.monotonic()
            try:
                return function(*arguments)
            finally:
                waiting[0] = None

        return call

    for name in ("wp_metal_synchronize", "wp_metal_memset", "wp_metal_memtile", "wp_metal_memcpy"):
        setattr(core, name, watched(getattr(core, name)))

    def watch():
        while True:
            time.sleep(1)
            began = waiting[0]
            if began is not None and time.monotonic() - began > args.stall:
                note(f"STALL in {current[0]} after {args.stall} s of waiting for the GPU, at:")
                faulthandler.dump_traceback(file=log, all_threads=False)
                print("STALL " + json.dumps(current[0]), flush=True)
                os._exit(STALLED)

    if device == "metal":
        threading.Thread(target=watch, daemon=True).start()

    def traced(launch):
        def call(kernel, *arguments, **keywords):
            note(f"LAUNCH {kernel.key}")
            return launch(kernel, *arguments, **keywords)

        return call

    if args.trace:
        for name in ("launch", "launch_tiled"):
            setattr(wp, name, traced(getattr(wp, name)))

    class Result(unittest.TextTestResult):
        passed = 0

        def startTest(self, test):
            current[0] = test.id()
            note(f"TEST {test.id()}")
            super().startTest(test)

        def addSuccess(self, test):
            self.passed += 1
            super().addSuccess(test)

    # The id of a test with parameters ends with them in parentheses, which is not part of its name.
    loader = unittest.defaultTestLoader
    names = [name.split(" ")[0] for name in names]
    suite = loader.loadTestsFromNames(names) if names else loader.loadTestsFromName(f"mujoco_warp._src.{module}")
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=0, resultclass=Result).run(suite)
    failed = {test.id(): text.strip().splitlines()[-1][:300] for test, text in result.failures + result.errors}
    # A failure is a test, a subtest, or the setup of a class, so there can be more failures than tests.
    passed = result.passed + len(result.skipped)
    print("RESULT " + json.dumps({"ran": result.testsRun, "passed": passed, "skipped": len(result.skipped), "failed": failed}))


def run(device, module, names, args):
    """The result of `one()` in a process of its own, or the reason why there is none."""
    command = [sys.executable, __file__, "--loop-limit", str(args.loop_limit), "--stall", str(args.stall)]
    command += ["--log", args.log, *(["--trace"] if args.trace else []), "--one", device, module, *names]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return None, f"no result after {args.timeout} s"
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:]), None
        if line.startswith("STALL "):
            print(f"{module}: the GPU did not answer for {args.stall} s in {json.loads(line[6:])}. The process")
            print(f"ended itself and the run stops here. {args.log} has where it waited.", flush=True)
            sys.exit(STALLED)
    last = (done.stderr.strip().splitlines() or ["no output"])[-1]
    return None, f"exit code {done.returncode}: {last[:300]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modules", nargs="*", help="test modules of mujoco_warp._src, all by default")
    parser.add_argument("--tests", nargs="*", default=[], help="tests of the one module, as unittest names them")
    parser.add_argument("--loop-limit", type=int, default=10_000_000, help="loop iterations of a thread, 0 for no limit")
    parser.add_argument("--stall", type=int, default=30, help="seconds that a process waits for the GPU")
    parser.add_argument("--log", default=str(pathlib.Path(__file__).parent.parent / "logs" / "mjwarp_metal_tests.log"))
    parser.add_argument("--trace", action="store_true", help="log every launch, and wait for the GPU after it")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds that a module may take")
    parser.add_argument("--one", nargs="+", metavar=("DEVICE", "MODULE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args)

    import mujoco_warp

    pathlib.Path(args.log).parent.mkdir(exist_ok=True)
    source = pathlib.Path(mujoco_warp.__file__).parent / "_src"
    modules = args.modules or sorted(path.stem for path in source.glob("*_test.py"))
    ran = passed = skipped = 0
    metal_only, both, broken = {}, {}, {}
    start = time.perf_counter()
    for module in modules:
        began = time.perf_counter()
        result, reason = run("metal", module, args.tests, args)
        if result is None:
            broken[module] = reason
            print(f"{module}: {reason}", flush=True)
            continue
        ran += result["ran"]
        passed += result["passed"]
        skipped += result["skipped"]
        on_cpu = {}
        if result["failed"]:
            again, reason = run("cpu", module, list(result["failed"]), args)
            on_cpu = again["failed"] if again else dict.fromkeys(result["failed"], reason)
        for name, text in result["failed"].items():
            (both if name in on_cpu else metal_only)[name] = text
        print(
            f"{module}: {result['ran']} tests, {len(result['failed'])} failed on Metal, {len(on_cpu)} of them on"
            f" the CPU as well ({time.perf_counter() - began:.0f} s)",
            flush=True,
        )

    print(
        f"\nMuJoCo Warp {mujoco_warp.__version__}: {ran} tests in {len(modules) - len(broken)} modules with Metal as"
        f" the default device, {passed} passed ({skipped} of them skipped), failures: {len(metal_only)} on Metal"
        f" only, {len(both)} on the CPU as well, {len(broken)} modules gave no result"
        f" ({(time.perf_counter() - start) / 60:.0f} min)"
    )
    for title, group in (("Failed on Metal only", metal_only), ("Failed on the CPU as well", both), ("No result", broken)):
        if group:
            print(f"\n{title}:")
            for name, text in sorted(group.items()):
                print(f"- {name.removeprefix('mujoco_warp._src.')}: {text}")


if __name__ == "__main__":
    main()
