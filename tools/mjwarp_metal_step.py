"""Step a MuJoCo Warp model on the CPU and on the Metal device and compare the trajectories.

Both runs start from the same state. Simulation is chaotic once contacts are involved, so the
two trajectories drift apart over time; the comparison reports the difference per step.

Usage: tools/step.sh [model.xml] [--steps N] [--nworld N]
"""

import argparse
import time

import mujoco
import numpy as np

import warp as wp

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("model", help="path to an MJCF model")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--nworld", type=int, default=4)
parser.add_argument("--nconmax", type=int, default=None)
parser.add_argument("--njmax", type=int, default=None)
parser.add_argument("--devices", default="cpu,metal")
args = parser.parse_args()

wp.config.quiet = True
wp.init()

import mujoco_warp as mjw  # noqa: E402

mjm = mujoco.MjModel.from_xml_path(args.model)
mjd = mujoco.MjData(mjm)
if mjm.nkey:
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
mujoco.mj_forward(mjm, mjd)

trajectories = {}
for device in args.devices.split(","):
    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=args.nworld, nconmax=args.nconmax, njmax=args.njmax)
        qpos, qvel, step_times = [], [], []
        for _ in range(args.steps):
            start = time.perf_counter()
            mjw.step(m, d)
            wp.synchronize_device(device)
            step_times.append(time.perf_counter() - start)
            qpos.append(d.qpos.numpy().copy())
            qvel.append(d.qvel.numpy().copy())
        trajectories[device] = (np.array(qpos), np.array(qvel))
        # the first steps include compilation
        steady = step_times[len(step_times) // 2 :]
        print(
            f"{device:6s} {args.steps} steps, nworld={args.nworld}: {1e3 * np.median(steady):8.2f} ms per step"
            f" (median of the last half), first step with compilation {step_times[0]:.1f} s"
        )

if len(trajectories) == 2:
    (cpu_qpos, cpu_qvel), (metal_qpos, metal_qvel) = trajectories.values()
    print(f"\n{'step':>5} {'max |dqpos|':>13} {'max |dqvel|':>13}")
    for step in sorted({0, 1, 2, 4, 9, 19, 49, 99, args.steps - 1} & set(range(args.steps))):
        dq = np.abs(cpu_qpos[step] - metal_qpos[step]).max()
        dv = np.abs(cpu_qvel[step] - metal_qvel[step]).max()
        print(f"{step + 1:>5} {dq:>13.3e} {dv:>13.3e}")
    print(f"\nfinite: {np.isfinite(metal_qpos).all() and np.isfinite(metal_qvel).all()}"
          f"   |qpos| max (cpu, metal): {np.abs(cpu_qpos[-1]).max():.4f}, {np.abs(metal_qpos[-1]).max():.4f}")
