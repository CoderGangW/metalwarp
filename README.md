# metalwarp

Scripts and patches for running [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and
[mjlab](https://github.com/mujocolab/mjlab) on the GPU of an Apple Silicon Mac, through the experimental
Metal device of [a fork of NVIDIA Warp](https://github.com/CoderGangW/warp/tree/codergangw/metal-backend).

> [!NOTE]
> Unofficial and experimental. Not affiliated with or endorsed by NVIDIA, Google DeepMind, the mjlab
> developers, or Pollen Robotics. Everything here was run on one machine: a MacBook Pro with an Apple M3 Max
> (40 GPU cores, 48 GB of memory) on macOS 27.3.

## Install

On an Apple Silicon Mac, a wheel of the fork takes the place of the `warp-lang` package. Nothing is built,
and Xcode is not needed:

```sh
pip install "https://github.com/CoderGangW/metalwarp/releases/download/v0.3.0/warp_lang-1.21.0.dev0%2Bmetal.3-py3-none-macosx_11_0_arm64.whl"
```

| To run | Install |
| --- | --- |
| Warp kernels on `device="metal"` | the wheel |
| MuJoCo Warp steps (`mjw.step`) | the wheel and `mujoco-warp`, which needs no change |
| mjlab tasks, such as velocity tracking with the Unitree G1 | the wheel and `"mjlab @ git+https://github.com/CoderGangW/mjlab@metal"` |
| Training [MicroDuck](https://github.com/pollen-robotics/microduck_rl) | `./setup.sh` in a clone of this repository, see below |

The wheel is the whole fork under the name of the stock package, as version `1.21.0.dev0+metal.3`. Packages
that depend on `warp-lang` use it as they are, and an environment holds one Warp: installing `warp-lang`
from PyPI again puts the stock package back. The [releases](https://github.com/CoderGangW/metalwarp/releases)
say what was checked before each wheel, and which tests of MuJoCo Warp fail on Metal.

The fork's [design document](https://github.com/CoderGangW/warp/blob/codergangw/metal-backend/design/metal-backend.md)
describes the backend, lists what it does not support, and says how each number below was measured.

## Setup for MicroDuck

You need an Apple Silicon Mac, `git`, and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/CoderGangW/metalwarp && cd metalwarp
./setup.sh
```

`setup.sh` clones microduck_rl at commit `96a6d9b` next to itself and installs the packages that it locks,
PyTorch among them. Three of them it replaces: Warp with the wheel, and mjlab 1.3.0 and MuJoCo Warp 3.8.1
with the branches `metal-1.3.0` of [a fork of mjlab](https://github.com/CoderGangW/mjlab) and `metal-3.8.1`
of [a fork of MuJoCo Warp](https://github.com/CoderGangW/mujoco_warp). The patch files in `tools/` are the
differences of those branches from the releases.

### From source

`./setup.sh --source` also needs the Xcode Command Line Tools. It puts these next to itself and builds the
native library of Warp, which downloads Warp's LLVM libraries the first time:

| Directory | Source | Patch |
| --- | --- | --- |
| `warp` | the Warp fork, branch `codergangw/metal-backend` | |
| `mjlab` | mjlab 1.6.0 at commit `a982b21` | `tools/mjlab_metal.patch` |
| `mjlab_v1.3.0` | mjlab 1.3.0, which microduck_rl pins | `tools/mjlab_v1.3.0_metal.patch` |
| `mujoco_warp` | MuJoCo Warp at commit `867cee0` | |
| `mujoco_warp_v4.0.1` | MuJoCo Warp 4.0.1, which mjlab 1.6.0 pins | |
| `mujoco_warp_v3.8.1` | MuJoCo Warp 3.8.1, which microduck_rl locks | `tools/mujoco_warp_v3.8.1_warp121.patch` |
| `microduck_rl` | microduck_rl at commit `96a6d9b` | |

`tools/microduck.sh` runs these sources when they are there and the installed packages otherwise. The
other launchers, `tools/mjlab.sh`, `tools/step.sh`, `tools/replay.sh`, and `tools/release.sh`, need them.

## Running

Warp kernels take the device by name. It is not the default device and `wp.get_devices()` does not return
it, so nothing uses it unless asked:

```python
import warp as wp


@wp.kernel
def scale(x: wp.array[float], s: float):
    x[wp.tid()] = x[wp.tid()] * s


x = wp.ones(1024, dtype=float, device="metal")
wp.launch(scale, dim=x.shape, inputs=[x, 2.0], device="metal")
print(x.numpy()[:4])
```

With the sources, run a script of your own with `uv run --project warp python <script>`, and keep it out
of the top folder: next to the `warp` checkout, `import warp` finds that folder instead of the package
inside it.

MuJoCo Warp needs no change: `put_model()`, `put_data()`, and `step()` inside `wp.ScopedDevice("metal")`,
as `tools/mjwarp_metal_step.py` shows. With the sources, `tools/step.sh` steps a model on the CPU and on
Metal and compares the trajectories:

```sh
tools/step.sh                                                  # humanoid, 4 worlds, CPU against Metal
tools/step.sh "$PWD/mujoco_warp/benchmarks/humanoid/humanoid.xml" --nworld 4096 --devices metal
```

mjlab, with the Unitree G1 velocity task. The first command steps the task on both devices and prints how
far the observations are apart and the time of a step. With the packages installed instead of the sources,
leave `tools/mjlab.sh` out:

```sh
tools/mjlab.sh python ../tools/mjlab_metal_env.py Mjlab-Velocity-Flat-Unitree-G1 --num-envs 64

WANDB_MODE=disabled tools/mjlab.sh train Mjlab-Velocity-Flat-Unitree-G1 \
    --env.scene.num-envs 4096 --env.sim.warp-device metal --agent.logger tensorboard --gpu-ids None
```

MicroDuck. `MJLAB_RL_DEVICE=mps` puts the policy network on the GPU through PyTorch, and
`--env.sim.njmax 128` reserves 128 constraint rows for each environment where the task's default is 1,500,
which the robot never comes near. `--env.sim.nccdmax 8` reserves the scratch memory of convex collisions
for 8 pairs of geoms in each environment where the default is the 35 contacts of the task's `nconmax`: the
broadphase finds fewer than 3 pairs in an environment, and that memory was 4 of the 8 GB of a training
run. A simulation that needs more of either prints a warning. `MJLAB_ENV_WORKERS=3` has three processes
step a third of the environments each, which trains about 1.2 times as fast and takes 4 GB more memory.
`MJLAB_WORKERS_ACT=1` also has each of them choose the actions of its environments, with a copy of the
policy on the CPU, and take the 24 steps of an iteration without waiting for the trainer or for the other
workers, which is another 1.13 to 1.19 times as fast. The policy then sees the observations of an iteration
normalized with the statistics from its start, where the trainer updates them after every step, and each
worker draws its own random numbers. It is for PPO with a feed-forward policy. A run of 3,000 iterations
with it logged the curves of a run without it and trained a policy of the same kind (see below). Leave both
out to step the environments in the process of the trainer, as `--video` needs:

```sh
tools/microduck.sh python ../tools/mjlab_metal_env.py Mjlab-Velocity-Flat-MicroDuck --num-envs 64 --sim njmax=128

MJLAB_ENV_WORKERS=3 MJLAB_WORKERS_ACT=1 MJLAB_RL_DEVICE=mps WANDB_MODE=disabled tools/microduck.sh train \
    Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 --env.sim.njmax 128 \
    --env.sim.nccdmax 8 --env.sim.warp-device metal --agent.logger tensorboard --gpu-ids None

tools/microduck.sh tensorboard --logdir logs/rsl_rl/velocity --host 127.0.0.1 --port 6006

tools/microduck.sh python ../tools/microduck_play.py Mjlab-Velocity-Flat-MicroDuck --agent trained \
    --checkpoint-file logs/rsl_rl/velocity/<run>/model_<N>.pt --viewer viser --num-envs 16

# what the policy does with eight fixed commands: mean velocity, distance, and falls
tools/microduck.sh python ../tools/microduck_eval.py logs/rsl_rl/velocity/<run>/model_<N>.pt
```

The commands above keep a run on your machine. mjlab logs to Weights & Biases by default, which uploads, so
they choose TensorBoard and turn wandb off. microduck_rl's `--hf-jobs` option submits a run to Hugging Face
Jobs. The viewer wrapper serves on `127.0.0.1:8080` only, where mjlab's own play script serves to the network.

## What to expect

Environment steps per second with 4,096 environments, measured in December 2026 on the machine above.
Runs vary by 10 to 20% with whatever else the machine is doing.

| Task | Metal | CPU |
| --- | --- | --- |
| MicroDuck flat velocity | 45,200 to 56,700 | 2,670 |
| Unitree G1 flat velocity | 55,200 to 60,400 | about 1,600 |

More environments step at a higher rate, because about 30 ms of a step do not depend on their number. In
two runs each, one after the other, the MicroDuck task made 56,900 to 57,600 steps per second with 4,096
environments, 74,000 to 74,400 with 8,192, and 85,800 to 86,800 with 16,384.

PPO training of the MicroDuck task makes 56,600 to 57,800 steps per second by the clock with three worker
processes that choose the actions, 1.7 s for an iteration of 24 steps, 47,600 to 50,000 with three workers
that wait for the trainer in every step, 2.0 s, and 38,600 to 42,700 in one process, 2.3 to 2.5 s.

Workers against one process is from four pairs of runs, one after the other, of 30 iterations that resume
a trained policy: the workers were 1.14 to 1.29 times as fast. Two workers were 1.09 times as fast in one
such pair, and four 1.14 times. Training from scratch runs at the same rates, and with two seeds each the
mean reward of iterations 100 to 150 was 78.9 and 81.1 with workers and 80.8 and 80.5 without.

Workers that choose the actions were timed inside single runs, because two runs differ by more than the
option gains when the machine does anything else. In two runs of 84 iterations that resume a trained
policy, the workers chose the actions of every other iteration, and such an iteration took 0.22 and 0.25 s
less than the two around it: 1.72 to 1.74 s against 1.97 s, 1.13 to 1.14 times as fast. In runs of 150
iterations from scratch with two seeds, an iteration took 1.70 and 1.73 s with the workers choosing and
1.98 and 2.06 s with the trainer, 1.16 to 1.19 times as fast, and the mean reward of iterations 100 to 150
was 80.0 and 80.5 against 80.1 and 78.1.

The trainer takes 4.1 GB of memory in one process and 8.5 GB with three workers, whoever chooses. Without `--env.sim.nccdmax 8` it takes 8.1 GB and 12.2 GB, at the
same speed: three pairs of runs with workers differed by 2% at most, in either direction. The rate that
the trainer prints leaves out the time of its own logging; `tools/ppo_times.py` prints both.

A worker takes about 60 ms for its share of a step: 40 ms in the calls of the simulation, 6 ms in the
task's model of the actuators, which PyTorch computes on the CPU, 3.5 ms in the constants that MuJoCo Warp
recomputes after a reset, and the rest in mjlab's other computation. `tools/worker_toggles.py` measures
what a change costs there inside one run, by turning it on and off every ten steps. Small launches that
follow every physics step in a graph of their own cost one process nothing that can be measured and three
workers 4 microseconds each, so merging kernels of the solver would gain 2 to 4% of a step for 5 to 10 of
the 18 launches of an iteration. Workers that take turns at the GPU are a quarter slower than workers that
share it. Neither the kernels nor the actuator model were changed for this; the design document has the
numbers.

A run of 3,000 iterations from scratch, 295 million steps, takes 1 h 30 min with three workers that choose
the actions, without a NaN. The first such run took 2 h 51 min: that was before the trainer's logging was
taken off the GPU (see the patches below), which was 0.9 s of the 3.4 s of an iteration, and before the
worker processes. The two runs log the same curves. Over spans of 500 iterations their mean rewards are
within 1% of each other up to iteration 2,500, and over the last 500 the later run logged 110.4 where the
first logged 113.7.

Either policy stands, turns, and walks at a little more than half of a commanded speed.
`tools/microduck_eval.py` rolls a policy out with fixed commands, 128 robots for each. Commanded 0.4 m/s
forward, the robots of the later run walked at 0.21 m/s and those of the first at 0.23 m/s; commanded to
turn at 0.5 rad/s, they turned at 0.39 and 0.21 rad/s, and at 1 rad/s both at 0.82 rad/s. One of 1,024
robots fell in 20 s for each, and 60 and 81 with the pushes of training. The two runs differ in their
random numbers as two seeds do, so these differences are not known to be the option's. The first policy
does the same with the simulation on the CPU, which the tool can also roll out on.

The GPU pays off with many environments. With a few the CPU is faster: one Unitree G1 environment takes
2 ms for a step on the CPU and 15 ms on Metal, and Metal is ahead from 64 environments.

## Limits

- No reverse mode, so no gradients through kernels.
- No `float64`, BVH, meshes, hash grids, volumes, or textures. Ray-cast sensors run on the CPU.
- MuJoCo Warp models with up to 48 degrees of freedom.
- `wp.printf()` prints nothing in a kernel on Metal.
- Of MuJoCo Warp's features, these raise an error on Metal: heightfield, SDF, and flex collisions and flex
  bodies, islands and sleeping, rendering and ray casts, tactile sensors, free bodies in the implicit
  integrators and in the gyroscopic term of the discrete one, deterministic mode, and `wp.capture_while()`
  and `wp.capture_if()` inside a graph.
- All 2,657 tests of MuJoCo Warp 4.0.1, in 32 modules, ran with Metal as the default device: 1,590 pass,
  1,047 failures are on Metal only, and 27 on the CPU as well (a failure is a test, a subtest, or the setup
  of a class). Every one of the 1,047 is the error of a feature that the device lacks, 740 of them vectors
  or matrices of more than 32 components, and none is a result that differs from the CPU. The run took 16
  minutes when every kernel had to be compiled for Metal.
- The wheels of releases `v0.1.0` and `v0.2.0` give results that differ from the CPU in 12 of those tests,
  all in the convex collisions: ten tests of a capsule, box, or mesh against a mesh and of a cylinder
  against a box find one contact where two or four are expected, two meshes that overlap by 0.107 get a
  distance of 0, and one distance is 7e-8 off where 5e-8 is allowed. The wheel of `v0.3.0` and the source
  of the fork have the fixes.
- A kernel that does not end stalls the whole machine. `derivative_test` did so on 2026-12-04 until macOS
  restarted the Mac: `wp.array()` wrote host data into the buffer of a freed array that queued kernels
  still read, and a loop of one of them never ended. The wheel of release `v0.1.0` has that defect, and
  that of `v0.2.0` and the source of the fork have the fix, a wait before the copy. Since the fix, the 32
  modules ran to their end with a loop limit that no kernel reached, and `derivative_test` without one.
  `wp.config.metal_loop_limit` makes a thread leave its loops after that many iterations and names the
  kernel in an error, and `tools/mjwarp_metal_tests.py` sets it and ends a process that has waited 30 s for
  the GPU, which frees the GPU. Use both for kernels that have not run on Metal before, and save your work
  first.
- The backend works around defects of the Apple GPU compiler that were found on this machine, and that
  were reported to Apple as FB25816588, FB25816598, FB25816609, and FB25816621. Other chips and versions
  of macOS are untested.

The design document has the full list, each with the error that it raises.

## What the patches change

- `mjlab_metal.patch`, for mjlab at `a982b21`: a setting `sim.warp_device` that names the Warp device apart
  from the PyTorch device, since PyTorch computes mjlab's tensors on the CPU over the memory of the Metal
  arrays. A wait for the GPU after every simulation call. Recorded graphs on Metal, with a fixed number of
  solver iterations. Ray casts on the CPU over the same memory. Blocks of 64 threads for the Cholesky
  kernels of models with more than 32 degrees of freedom. A warning when a simulation has more constraints
  or contacts than its arrays hold, which MuJoCo Warp reports from a kernel and which is therefore silent
  on Metal. For the pairs of convex collisions it warns when the broadphase found more pairs than their
  scratch memory holds, since the number that those collisions took is not kept.
- `mjlab_v1.3.0_metal.patch`, for mjlab 1.3.0: the same without the block size, plus `MJLAB_RL_DEVICE`, and
  two options of later versions: `debug_vis`, without which every world computes a site for every
  environment, and `nccdmax`, without which MuJoCo Warp reserves scratch memory for as many pairs of convex
  geoms as an environment may have contacts.
  The trainer's logger averages what the environment logs on the CPU, where those values are: moving them
  to `mps` one at a time, as it does by default, took about a second in every iteration.
  With `MJLAB_ENV_WORKERS` above one, that many processes step the environments, a share each with a
  simulation and a seed of its own, and the trainer sees one environment (`mjlab/rl/split_env.py`). About
  30 ms of the 70 ms of a step do not depend on the number of environments, and mjlab computes
  observations, rewards, and resets with PyTorch on the CPU: the workers do both side by side.
  With `MJLAB_WORKERS_ACT=1` the workers also choose the actions. The trainer shares a copy of the actor
  with them, which it brings up to date when an iteration begins, and each worker takes the steps of the
  iteration alone and writes them into shared memory. The loop of rsl_rl is unchanged: the function with
  which PPO chooses actions hands out those of the workers and computes the values, and the step of the
  environment returns the steps that the workers have finished. The option raises an error for other
  algorithms, for random network distillation, and for recurrent policies.
- `mujoco_warp_v3.8.1_warp121.patch`, for MuJoCo Warp 3.8.1: one line that Warp 1.21 needs, and
  `set_const_0()` with the inverse inertia in a few launches where the release runs a few hundred. The
  MicroDuck task calls it in nearly every step of a training run.

## Tools

| File | Purpose |
| --- | --- |
| `mjlab.sh`, `microduck.sh` | Run a command with the patched sources: the first for mjlab's own tasks, the second in the environment of microduck_rl |
| `step.sh`, `mjwarp_metal_step.py` | Step a MuJoCo Warp model on the CPU and on Metal, and compare |
| `replay.sh`, `sweep.sh`, `mjwarp_metal_replay.py` | Repeat every kernel launch of a CPU step on Metal with the same inputs, and compare the outputs |
| `mjlab_metal_env.py` | Step an mjlab task on both devices: observation differences and time per step |
| `microduck_play.py` | The viewer for mjlab 1.3.0 tasks, served on this machine only |
| `microduck_eval.py` | Roll out a trained MicroDuck policy with fixed commands on either device: mean velocity, distance, and falls for each command |
| `mjlab_metal_profile.py`, `mjlab_step_cprofile.py`, `mjlab_solver_stats.py`, `coop_report.py`, `replay_bench.py` | Where a step spends its time, on the GPU and in Python, and how full its arrays get |
| `mjlab_metal_memory.py` | Where the memory of the device goes: the arrays of the simulation, the temporary arrays that each graph keeps, and the footprint of the process |
| `ab8.sh` to `ab11.sh`, `stage7_ops.py` | Paired runs with one stage of the backend turned off, which is how the stages were timed. `ab10.sh` reads an older commit of the fork, so it needs `git -C warp fetch --unshallow` first |
| `ppo_times.py`, `ab12.sh`, `ab13.sh`, `ab14.sh`, `ab16.sh` | Where a training iteration spends its time, by the clock, and paired runs: with the trainer's logger on the GPU as before, with and without worker processes, with and without `nccdmax`, and with the workers or the trainer choosing the actions. With `--alternate`, `ppo_times.py` has those two take turns from iteration to iteration inside one run |
| `worker_toggles.py` | What a change costs in a step of worker processes, measured inside one run by turning it on and off: the actuator model computed twice, small launches that follow every physics step, a wait before the actuator model, turns at the GPU, and the recomputed constants as a graph |
| `worker_bursts.py` | Bursts of steps as a training iteration collects them, with workers that start every step together and with workers that each take a burst on their own, alternating inside one run |
| `split_check.py` | Step a small environment that worker processes share, and check that actions, episode lengths, time-outs, logs, and the step counter reach the rows and workers that they are for, and that the steps that the trainer stores when the workers choose the actions are theirs, with the log-probabilities of the actor that the trainer has |
| `release.sh` | Build a wheel of the fork and check it in a new environment: the fork's Metal tests as the wheel ships them, and the two checks below |
| `mjwarp_metal_gate.py` | MuJoCo Warp models of 20 to 48 degrees of freedom on Metal against the CPU and against MuJoCo itself, and a model of 81 that must raise an error. It fails when one is off |
| `mjwarp_metal_tests.py` | Every test of MuJoCo Warp with Metal as the default device, and those that fail there once more on the CPU. Sets a loop limit, logs every test before it starts, and ends a process that waits 30 s for the GPU |
| `chol_lab.py`, `chol_bench.py`, `msl_lab.py` | Metal kernels written by hand, apart from Warp, to time factorizations and to study the GPU compiler |

Each file starts with what it does and how to call it.

## License

Apache License 2.0, see [LICENSE](LICENSE). The patch files contain parts of mjlab (Copyright 2025, The
mjlab Developers) and of MuJoCo Warp (Copyright 2025 The Newton Developers), both under the same license.

## 한국어 요약

NVIDIA Warp에 실험적으로 붙인 Apple Metal 백엔드([포크](https://github.com/CoderGangW/warp/tree/codergangw/metal-backend))로
MuJoCo Warp와 mjlab을 Apple Silicon GPU에서 돌리기 위한 패치와 스크립트 모음이다. 비공식이고, 기기 한 대(M3 Max, macOS 27.3)에서만 확인했다.

- Warp 커널과 MuJoCo Warp 스텝은 release의 wheel 하나면 돌아간다(위 "Install" 절의 `pip install` 한 줄). 빌드도 Xcode도 필요 없다. wheel은 포크 전체가 `warp-lang` 이름으로 설치되는 것이라, 환경의 stock Warp를 대신한다.
- mjlab 과제(Unitree G1 등)는 wheel과 패치된 mjlab 브랜치(`CoderGangW/mjlab@metal`)를 설치하면 된다. MicroDuck 학습은 `./setup.sh`가 microduck_rl을 받아 wheel과 패치된 mjlab·MuJoCo Warp 브랜치로 바꿔 설치한다. 소스를 받아 직접 빌드하려면 `./setup.sh --source`.
- 실행 명령은 위 "Running" 절 그대로다. 학습 로그는 로컬에만 남도록 TensorBoard를 쓰고 wandb를 끈다.
- 4,096환경 기준 초당 환경 스텝은 MicroDuck 45,200~56,700(CPU 2,670), Unitree G1 55,200~60,400(CPU 약 1,600)이다. 환경이 수십 개 아래면 CPU가 더 빠르다.
- MicroDuck PPO 학습은 벽시계 기준으로, 환경을 나눠 맡은 워커 프로세스 3개가 행동까지 직접 고르면(`MJLAB_ENV_WORKERS=3 MJLAB_WORKERS_ACT=1`) 초당 56,600~57,800 스텝(반복 1회 1.7초), 워커 3개가 스텝마다 트레이너를 기다리면 47,600~50,000 스텝(2.0초), 한 프로세스로는 38,600~42,700 스텝(2.3~2.5초)이다. 3,000회 학습은 워커가 행동을 고르는 방식으로 1시간 30분이 걸린다(워커와 기록 구간 수정 전에는 2시간 51분). 두 번 모두 서고 걷고 도는 정책을 얻었다. 다만 명령한 속도의 절반 남짓으로 걷는다.
- `MJLAB_WORKERS_ACT=1`에서는 워커가 CPU에 둔 정책 사본으로 한 반복의 24스텝을 서로 기다리지 않고 진행한다. 그 반복 동안 관측 정규화 통계는 반복 시작 때 값으로 고정되고, 난수는 워커마다 따로다. 처음부터 150회 학습한 보상 곡선은 시드 2개에서 기존 방식과 같았다. 3,000회 전체 학습도 기존 방식의 학습과 500회 구간 평균 총점이 2,500회까지 1% 안, 마지막 500회는 3% 차이였고, 굴려 본 정책도 같은 수준이다(0.4 m/s 명령에 0.21 대 0.23 m/s). PPO와 순방향 정책 전용이다.
- `--env.sim.nccdmax 8`은 볼록 충돌 계산용 작업 공간을 환경당 35쌍분에서 8쌍분으로 줄인다. 속도는 같고 학습 메모리가 한 프로세스 8.1 → 4.1 GB, 워커 3개 12.2 → 8.5 GB로 준다.
- 스텝을 더 줄일 후보 둘은 측정만 하고 적용하지 않았다(`tools/worker_toggles.py`). 물리 스텝마다 그래프로 덧붙인 작은 launch는 한 프로세스에서는 잴 수 없을 만큼 싸고 워커 3개에서는 개당 약 4 µs라서, 솔버 커널을 합쳐도 2~4%가 한도다. 과제의 구동기 모델(PyTorch, CPU)은 워커 스텝 약 60 ms 가운데 6 ms다.
- 작업 중 찾은 Apple GPU 컴파일러 결함 4건은 Apple에 신고했다(FB25816588, FB25816598, FB25816609, FB25816621).
- 지원하지 않는 기능과 측정 방법은 포크의 설계 문서에 있다.
