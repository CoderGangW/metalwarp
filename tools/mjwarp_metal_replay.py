"""Replay each kernel launch of a MuJoCo Warp CPU step on the Metal device and compare the results.

The CPU run is the reference. Before every launch the array arguments are copied to the Metal
device, the same kernel is launched there, and the arrays are compared after both launches.
Each kernel is therefore checked in isolation, on the inputs that the CPU simulation produced.

Usage, from the Warp fork so that its environment is used:

    cd warp
    PYTHONPATH=../mujoco_warp uv run --with absl-py --with "etils[epath]" \
        --with "mujoco-core>=4.0.0" --index https://py.mujoco.org/ \
        python ../tools/mjwarp_metal_replay.py ../mujoco_warp/benchmarks/humanoid/humanoid.xml
"""

import argparse
import collections
import inspect

import mujoco
import numpy as np

import warp as wp

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("model", help="path to an MJCF model")
parser.add_argument("--steps", type=int, default=2)
parser.add_argument("--nworld", type=int, default=2)
parser.add_argument("--rtol", type=float, default=1e-3)
parser.add_argument("--atol", type=float, default=1e-4)
parser.add_argument("--verbose", action="store_true", help="print every distinct failure message in full")
parser.add_argument("--dump", default="", help="print mismatching arrays of kernels whose name contains this text")
args = parser.parse_args()

wp.config.quiet = True
wp.init()

cpu_launch = wp.launch
cpu_launch_tiled = wp.launch_tiled
launch_signature = inspect.signature(cpu_launch)

# kernel key -> {"launches": n, "ok": n, "reordered": n, "work": n, "mismatch": n, "error": n, "detail": str,
# "max_error": float}
results = collections.OrderedDict()
tiled_kernels = set()


def record(kernel):
    return results.setdefault(
        kernel.key,
        {"launches": 0, "ok": 0, "reordered": 0, "work": 0, "mismatch": 0, "error": 0, "detail": "", "max_error": 0.0},
    )


def to_metal(value, copies):
    """Copy an array argument to the Metal device, keeping arguments that alias each other aliased."""
    if type(value) is not wp.array:
        return value
    if id(value) not in copies:
        if value.size == 0:
            copies[id(value)] = wp.empty(shape=value.shape, dtype=value.dtype, device="metal")
        else:
            copies[id(value)] = wp.array(value.numpy(), dtype=value.dtype, device="metal")
    return copies[id(value)]


def replay(original, call_args, call_kwargs):
    """Run a launch on the CPU, repeat it on the Metal device, and compare the arrays."""
    bound = launch_signature.bind(*call_args, **call_kwargs)
    bound.apply_defaults()
    kernel = bound.arguments["kernel"]
    inputs = list(bound.arguments["inputs"])
    outputs = list(bound.arguments["outputs"])

    # snapshot the arguments before the CPU launch changes them
    copies = {}
    metal_args = [to_metal(value, copies) for value in inputs + outputs]

    result = original(*call_args, **call_kwargs)

    entry = record(kernel)
    entry["launches"] += 1
    try:
        original(
            kernel,
            dim=bound.arguments["dim"],
            inputs=metal_args[: len(inputs)],
            outputs=metal_args[len(inputs) :],
            device="metal",
            block_dim=bound.arguments["block_dim"],
        )
    except Exception as error:
        entry["error"] += 1
        entry["detail"] = str(error).strip()
        return result

    # Kernels that claim output slots through an atomic counter fill them in a different order
    # on the GPU. Such outputs hold the same values, so they are compared again after sorting.
    mismatches = []
    mismatch_labels = []
    reordered = []
    integer_mismatches = []
    for index, (cpu_value, metal_value) in enumerate(zip(inputs + outputs, metal_args, strict=True)):
        if type(cpu_value) is not wp.array or cpu_value.size == 0:
            continue
        expected = cpu_value.numpy()
        actual = metal_value.numpy()
        label = kernel.adj.args[index].label
        if expected.dtype.kind == "f":
            # Sums of large terms that cancel leave rounding noise in proportion to the terms, so
            # the absolute tolerance scales with the largest value in the array.
            finite = np.isfinite(expected) & np.isfinite(actual)
            scale = max(1.0, float(np.abs(expected[finite]).max())) if finite.any() else 1.0
            equal = np.allclose(actual, expected, rtol=args.rtol, atol=args.atol * scale, equal_nan=True)
            error = float(np.abs(actual - expected)[finite].max()) / scale if finite.any() else 0.0
        else:
            scale = 1.0
            equal = np.array_equal(actual, expected)
            error = float(np.count_nonzero(actual != expected))
        if equal:
            if expected.dtype.kind == "f":
                entry["max_error"] = max(entry["max_error"], error)
            continue

        def sort_rows(a):
            rows = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(-1, 1)
            return rows[np.lexsort(rows.T[::-1])]

        def same_after(sort):
            return np.allclose(sort(actual), sort(expected), rtol=args.rtol, atol=args.atol * scale, equal_nan=True)

        # Slots are claimed per array, or per row when a counter exists for each world.
        same_values = same_after(sort_rows) or same_after(lambda a: np.sort(a.reshape(a.shape[0], -1), axis=1))
        (reordered if same_values else mismatches).append(f"arg {index} ({label}): {error:.3g}")
        if not same_values:
            mismatch_labels.append(label)
            if expected.dtype.kind in "iu":
                integer_mismatches.append(index)
        if args.dump and args.dump in kernel.key:
            with np.printoptions(precision=5, suppress=True, linewidth=160, threshold=60):
                print(f"\n--- {kernel.key} arg {index} ({label}) {'reordered' if same_values else 'MISMATCH'}")
                print("cpu:  ", expected.reshape(-1)[:48] if expected.ndim == 1 else expected[:6])
                print("metal:", actual.reshape(-1)[:48] if actual.ndim == 1 else actual[:6])
    # Integer outputs that differ next to reordered ones are taken to be the addresses of the
    # reordered slots. This is an assumption: the tool does not follow the addresses.
    if reordered and len(integer_mismatches) == len(mismatches):
        reordered += [f"{text} (slot addresses, not followed)" for text in mismatches]
        mismatches = []

    # MuJoCo Warp names kernel arguments *_in and *_out. An input that differs after the launch is
    # work space that the kernel wrote to. If every output matches, the devices reached the same
    # result along different paths, as iterative collision code does when rounding breaks a tie.
    if mismatches and all(label.endswith("_in") for label in mismatch_labels):
        entry["work"] += 1
        entry["detail"] = "; ".join(mismatches)
    elif mismatches:
        entry["mismatch"] += 1
        entry["detail"] = "; ".join(mismatches)
    elif reordered:
        entry["reordered"] += 1
        entry["detail"] = "; ".join(reordered)
    else:
        entry["ok"] += 1
    return result


def launch(*call_args, **call_kwargs):
    return replay(cpu_launch, call_args, call_kwargs)


def launch_tiled(*call_args, **call_kwargs):
    tiled_kernels.add((call_args[0] if call_args else call_kwargs["kernel"]).key)
    return replay(cpu_launch_tiled, call_args, call_kwargs)


wp.launch = launch
wp.launch_tiled = launch_tiled

import mujoco_warp as mjw  # noqa: E402  (imported after the launch hooks are installed)

mjm = mujoco.MjModel.from_xml_path(args.model)
mjd = mujoco.MjData(mjm)
mujoco.mj_forward(mjm, mjd)
with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=args.nworld)
    results.clear()
    for _ in range(args.steps):
        mjw.step(m, d)

ok = [key for key, entry in results.items() if entry["ok"] == entry["launches"]]
mismatch = [key for key, entry in results.items() if entry["mismatch"]]
reordered = [key for key, entry in results.items() if entry["reordered"] and not entry["mismatch"] and not entry["error"]]
work = [key for key, entry in results.items() if entry["work"] and not entry["mismatch"] and not entry["error"]]
error = [key for key, entry in results.items() if entry["error"] and not entry["mismatch"]]

print(f"\nmodel: {args.model}  steps: {args.steps}  nworld: {args.nworld}")
print(f"kernels launched: {len(results)}  (of which {len(tiled_kernels)} with launch_tiled)")
print(f"  match CPU:      {len(ok)}")
print(f"  same values in a different order: {len(reordered)}  ({', '.join(reordered)})")
print(f"  outputs match, work arrays differ: {len(work)}  ({', '.join(f'{key}: {results[key]["detail"]}' for key in work)[:400]})")
print(f"  mismatch:       {len(mismatch)}")
print(f"  fail on Metal:  {len(error)}")

if mismatch:
    print("\n=== mismatches ===")
    for key in mismatch:
        print(f"  {key}: {results[key]['detail'][:300]}")

if error:
    print("\n=== Metal failures, grouped by message ===")
    groups = collections.defaultdict(list)
    for key in error:
        detail = results[key]["detail"]
        message = detail if args.verbose else next(
            (line.strip() for line in detail.splitlines() if " error: " in line), detail.splitlines()[0]
        )
        groups[message[: 4000 if args.verbose else 260]].append(key)
    for message, keys in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"\n[{len(keys)} kernels] {message}")
        print("    " + ", ".join(keys[:6]) + (" ..." if len(keys) > 6 else ""))

# Kernels of the modules that Metal built, including the ones this run never launched.
compiled = 0
left_out = {}
for module in wp._src.context.user_modules.values():
    for module_exec in module.execs.values():
        if module_exec.device.is_metal:
            unsupported = module_exec.meta.get("metal_unsupported", {})
            left_out.update(unsupported)
            compiled += len(module.hashers[module_exec.block_dim].get_unique_kernels()) - len(unsupported)
print(f"\nkernels in the modules built for Metal: {compiled} compiled, {len(left_out)} left out")
for reason in sorted(left_out.values()):
    print(f"  {reason[:300]}")

worst = max((entry["max_error"] for entry in results.values()), default=0.0)
print(f"\nlargest float difference among matching kernels, relative to the largest value in its array: {worst:.3g}")
