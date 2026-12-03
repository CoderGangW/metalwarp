"""Train an mjlab task with a clock on the parts of an iteration, and print their medians.

The rate that the trainer prints counts the time of collecting steps and of the updates. It leaves out the
trainer's own logging, so this also prints the rate by the clock. The first three iterations are left out
of the medians: they compile kernels and save a checkpoint. With MJLAB_ENV_WORKERS the step of the
environment is that of the worker processes together (SplitVecEnv.step).

Usage: tools/microduck.sh python ../tools/ppo_times.py [--gpu-log] [--check] <arguments of train>
--gpu-log  the logger averages what the environment logs on the device of the policy, as it did before the
           patch to mjlab 1.3.0 had it average on the device of the environment
--check    compare every value that the logger writes with its mean taken on the device of the policy
"""

import collections
import statistics
import sys
import time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils.logger import Logger

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.split_env import SplitVecEnv

spent = collections.defaultdict(float)  # seconds in each timed call since the last log
rows = []  # the times of every iteration
checked = {"values": 0, "largest difference": 0.0}


def timed(owner, name):
    call = getattr(owner, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return call(*args, **kwargs)
        finally:
            spent[f"{owner.__name__}.{name}"] += time.perf_counter() - start

    setattr(owner, name, wrapper)


def log_on_gpu():
    log_as_patched = Logger.log

    def log(self, *args, **kwargs):
        device, self.device = self.device, kwargs["action_std"].device
        try:
            log_as_patched(self, *args, **kwargs)
        finally:
            self.device = device

    Logger.log = log


def log_checked():
    log_unchecked = Logger.log

    def log(self, *args, **kwargs):
        device = kwargs["action_std"].device
        assert str(self.device) != str(device), "the logger and the policy share a device, so there is nothing to compare"
        expected = {}
        for key in self.ep_extras[0]:
            values = [torch.as_tensor(step[key], dtype=torch.float).reshape(-1).to(device) for step in self.ep_extras if key in step]
            expected[key if "/" in key else "Episode/" + key] = torch.mean(torch.cat(values)).item()
        written = {}
        add_scalar = self.writer.add_scalar

        def recording(tag, value, *rest, **more):
            written[tag] = float(value)
            add_scalar(tag, value, *rest, **more)

        self.writer.add_scalar = recording
        try:
            log_unchecked(self, *args, **kwargs)
        finally:
            self.writer.add_scalar = add_scalar
        for tag, value in expected.items():
            assert abs(written[tag] - value) <= 1e-6 + 1e-5 * abs(value), (tag, written[tag], value)
            checked["largest difference"] = max(checked["largest difference"], abs(written[tag] - value))
        checked["values"] += len(expected)

    Logger.log = log


def log_recorded():
    log = Logger.log
    last = [None]

    def log_and_record(self, *args, **kwargs):
        start = time.perf_counter()
        log(self, *args, **kwargs)
        now = time.perf_counter()
        row = {
            **spent,
            "Logger.log": now - start,
            "reported collection": kwargs["collect_time"],
            "reported learning": kwargs["learn_time"],
            "steps": self.cfg["num_steps_per_env"] * self.num_envs,
        }
        if last[0] is not None:
            row["wall"] = now - last[0]
        rows.append(row)
        last[0] = now
        spent.clear()

    Logger.log = log_and_record


def main():
    gpu_log, check = "--gpu-log" in sys.argv, "--check" in sys.argv
    sys.argv = [argument for argument in sys.argv if argument not in ("--gpu-log", "--check")]
    if gpu_log:
        log_on_gpu()
    if check:
        log_checked()
    for owner, name in (
        (PPO, "act"),
        (RslRlVecEnvWrapper, "step"),
        (SplitVecEnv, "step"),
        (PPO, "process_env_step"),
        (Logger, "process_env_step"),
        (PPO, "compute_returns"),
        (PPO, "update"),
        (MjlabOnPolicyRunner, "save"),
    ):
        timed(owner, name)
    log_recorded()

    from mjlab.scripts.train import main as train

    try:
        train()
    finally:
        kept = rows[3:]
        if kept:
            steps = kept[0].pop("steps")
            print(f"\nmedians over {len(kept)} iterations, s{', logger on the device of the policy' if gpu_log else ''}:")
            first = ["wall", "reported collection", "reported learning", "Logger.log"]
            for name in first + sorted({name for row in kept for name in row} - {*first, "steps"}):
                values = [row.get(name, 0.0) for row in kept]
                print(f"  {name:28s} {statistics.median(values):7.3f}   (min {min(values):.3f}, max {max(values):.3f})")
            if check:
                print(f"  checked {checked}")
            reported = statistics.median(row["reported collection"] + row["reported learning"] for row in kept)
            print(f"  steps per second by the clock: {steps / statistics.median(row['wall'] for row in kept):,.0f}; by the trainer: {steps / reported:,.0f}")


# The worker processes of MJLAB_ENV_WORKERS import this file again, and must not train.
if __name__ == "__main__":
    main()
