"""Check MuJoCo Warp on the Metal device against the CPU and against MuJoCo, and exit 1 if a check fails.

For every model:
- the accelerations of the first step, on the CPU and on Metal, against those of MuJoCo (`mj_forward`). The two
  devices run the same code of MuJoCo Warp, so a mistake in it shows only against a reference outside it,
- the positions and velocities after --steps steps on Metal against the CPU,
- the largest number of constraints of a step, which must be the same and fit in the arrays, and every number
  must be finite. Constraints beyond the arrays are dropped in the order in which threads find them, which
  differs between devices, so --njmax and --nconmax are sized generously.
A model after --unsupported must raise an error on Metal instead of stepping, as models above 48 degrees of
freedom do.

Usage: tools/check.sh, or with MuJoCo Warp and the Warp fork on the module path:
       python tools/mjwarp_metal_gate.py model.xml ... [--unsupported model.xml ...] [--steps 60] [--nworld 2]
       [--njmax 512] [--nconmax 512]
"""

import argparse
import sys

import mujoco
import numpy as np

import warp as wp

wp.config.quiet = True

import mujoco_warp as mjw  # noqa: E402


def run(mjm, mjd, device, args, steps=None):
    """The accelerations of the first step, the state after the last, and the most constraints of a step."""
    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=args.nworld, nconmax=args.nconmax, njmax=args.njmax)
        mjw.forward(m, d)
        qacc = d.qacc.numpy().copy()
        nefc = 0
        for _ in range(args.steps if steps is None else steps):
            mjw.step(m, d)
            nefc = max(nefc, int(d.nefc.numpy().max()))
        return qacc, d.qpos.numpy().copy(), d.qvel.numpy().copy(), nefc


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="MJCF models that must step alike on both devices")
    parser.add_argument("--unsupported", nargs="*", default=[], help="MJCF models that must raise an error on Metal")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--nworld", type=int, default=2)
    parser.add_argument("--njmax", type=int, default=512, help="constraints that the arrays of a world hold")
    parser.add_argument("--nconmax", type=int, default=512, help="contacts that the arrays of a world hold")
    args = parser.parse_args()

    failures = []
    for path in args.models:
        mjm = mujoco.MjModel.from_xml_path(path)
        mjd = mujoco.MjData(mjm)
        if mjm.nkey:
            mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
        mujoco.mj_forward(mjm, mjd)
        reference = mjd.qacc.copy()
        cpu, metal = (run(mjm, mjd, device, args) for device in ("cpu", "metal"))

        # float32 against the float64 of MuJoCo, and a solver that stops at a tolerance
        limit = 1e-4 + 1e-4 * np.abs(reference).max()
        first = {device: np.abs(result[0] - reference).max() for device, result in (("cpu", cpu), ("metal", metal))}
        qpos, qvel = np.abs(metal[1] - cpu[1]).max(), np.abs(metal[2] - cpu[2]).max()
        qvel_limit = 1e-4 + 2e-3 * np.abs(cpu[2]).max()
        checks = {
            "first step against MuJoCo on the CPU": first["cpu"] <= limit,
            "first step against MuJoCo on Metal": first["metal"] <= limit,
            "positions": qpos <= 1e-4,
            "velocities": qvel <= qvel_limit,
            "constraints": metal[3] == cpu[3] <= args.njmax,
            "finite": all(np.isfinite(array).all() for array in metal[:3]),
        }
        failed = [name for name, passed in checks.items() if not passed]
        failures += [f"{path}: {name}" for name in failed]
        print(
            f"{'FAIL' if failed else 'PASS'}  {path.split('/')[-1]}: {mjm.nv} degrees of freedom, at most {cpu[3]} constraints"
            f" ({metal[3]} on Metal); first step against MuJoCo {first['cpu']:.1e} on the CPU and {first['metal']:.1e} on"
            f" Metal (limit {limit:.1e}); after {args.steps} steps Metal against the CPU: positions {qpos:.1e}"
            f" (limit 1e-04), velocities {qvel:.1e} (limit {qvel_limit:.1e})"
            + (f"; failed: {', '.join(failed)}" if failed else "")
        )

    for path in args.unsupported:
        mjm = mujoco.MjModel.from_xml_path(path)
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        try:
            run(mjm, mjd, "metal", args, steps=1)
        except Exception as error:  # the backend reports unsupported features with errors of several types
            print(
                f"PASS  {path.split('/')[-1]}: {mjm.nv} degrees of freedom, raises on Metal: {str(error).splitlines()[0][:150]}"
            )
        else:
            failures.append(f"{path}: stepped on Metal without an error")
            print(f"FAIL  {path.split('/')[-1]}: {mjm.nv} degrees of freedom, stepped on Metal without an error")

    print(f"{len(failures)} failed" if failures else "all models passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
