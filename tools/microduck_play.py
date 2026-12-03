"""Play an mjlab 1.3.0 task with its simulation on the Metal device.

The play script of mjlab has no option for the simulation settings, so this wraps it. The viewer is served
on this machine only; mjlab itself serves it to the whole network.

Usage: tools/microduck.sh python "$PWD/tools/microduck_play.py" Mjlab-Velocity-Flat-MicroDuck \
           --agent trained --checkpoint-file logs/rsl_rl/.../model_4.pt --viewer viser --num-envs 16
       MJLAB_WARP_DEVICE=cpu ... runs the simulation on the CPU instead.
       MJLAB_NO_PUSH=1 ... removes the pushes that the play configuration applies at intervals.
"""

import os

import viser
from mjlab.scripts import play

_viser_server = viser.ViserServer
viser.ViserServer = lambda *args, **kwargs: _viser_server(*args, host="127.0.0.1", **kwargs)

_load_env_cfg = play.load_env_cfg


def load_env_cfg(task_id, play=False):
    cfg = _load_env_cfg(task_id, play=play)
    cfg.sim.warp_device = os.environ.get("MJLAB_WARP_DEVICE", "metal")
    if os.environ.get("MJLAB_NO_PUSH"):
        # play configurations push the robot every second or so, which hides the gait
        for name in [name for name, event in cfg.events.items() if event.mode == "interval"]:
            del cfg.events[name]
    return cfg


play.load_env_cfg = load_env_cfg
play.main()
