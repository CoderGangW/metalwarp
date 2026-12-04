#!/bin/sh
# Build a wheel of the Warp fork in ./warp and check it, before it is attached to a release.
# The checks run in a new environment that holds the wheel and no source of the fork:
#   1. the fork's tests of the Metal device, as the wheel ships them
#   2. tools/mjwarp_metal_gate.py: MuJoCo Warp models of 20 to 48 degrees of freedom on Metal against the
#      CPU and against MuJoCo, and a model of 81 that must raise an error
#   3. with --tests, tools/mjwarp_metal_tests.py: every test of MuJoCo Warp with Metal as the default
#      device, about 20 minutes. Its failures are listed in dist/mjwarp_tests.txt and do not fail the
#      release. Read the top of that tool first: one of those tests has stalled the GPU and restarted the
#      Mac, and the tool sets a loop limit and ends a process that waits 30 s for the GPU.
# It needs the sources that `setup.sh --source` fetches, and it uploads nothing.
# Usage: tools/release.sh [--tests]            build dist/warp_lang-<version>-*.whl and check it
#        tools/release.sh [--tests] <wheel>    check a wheel that is already built
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"
tests=""
[ "$1" = "--tests" ] && tests=1 && shift
wheel="$1"

if [ -z "$wheel" ]; then
  # A wheel must come from a commit, with a library that was built after the last change to its sources.
  [ -z "$(git -C "$root/warp" status --porcelain)" ] || { echo "warp has uncommitted changes" >&2; exit 1; }
  changed="$(git -C "$root/warp" log -1 --format=%ct -- warp/native)"
  built="$(stat -f %m "$root/warp/warp/bin/libwarp.dylib")"
  [ "$built" -gt "$changed" ] || { echo "warp/bin/libwarp.dylib is older than warp/native: run build_lib.py" >&2; exit 1; }
  mkdir -p "$root/dist"
  (cd "$root/warp" && uv build --quiet --wheel --out-dir "$root/dist" -C--build-option=-Pmacos-aarch64)
  wheel="$root/dist/warp_lang-$(cat "$root/warp/VERSION.md")-py3-none-macosx_11_0_arm64.whl"
fi
wheel="$(cd "$(dirname "$wheel")" && pwd)/$(basename "$wheel")"
[ -f "$wheel" ] || { echo "no wheel at $wheel" >&2; exit 1; }
# A compiler can write the directory of a source into the library, and with it the name of the account.
! unzip -p "$wheel" | LC_ALL=C grep -a -q -F "$HOME/" || { echo "the wheel holds the path $HOME/" >&2; exit 1; }

# A directory without sources, so that `import warp` finds the wheel.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
run() {
  (cd "$work" && uv run --quiet --isolated --no-project --with "$wheel" \
      --with-editable "$root/mujoco_warp_v4.0.1" --index https://py.mujoco.org/ "$@")
}

# check <title> <lines of the output to show> <command>: run a check, show the lines, remember a failure
failed=""
check() {
  title="$1" show="$2"
  shift 2
  echo "== $title"
  run "$@" > "$work/output.txt" 2>&1 || failed="$failed $title;"
  grep -E "$show" "$work/output.txt" || tail -5 "$work/output.txt"
}

check "Metal tests of the wheel" "^(Ran|OK|FAILED)" python -m unittest warp.tests.test_metal
check "MuJoCo Warp on Metal against the CPU and MuJoCo" "^(PASS|FAIL|all|[0-9]+ failed)" \
    python "$root/tools/mjwarp_metal_gate.py" \
    "$root/microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml" \
    "$root/mujoco_warp/benchmarks/humanoid/humanoid.xml" \
    "$root/mujoco_warp/benchmarks/unitree_g1/scene_flat.xml" \
    "$root/mujoco_warp_v4.0.1/mujoco_warp/test_data/pendula.xml" \
    "$root/mujoco_warp_v4.0.1/mujoco_warp/test_data/constraints.xml" \
    --unsupported "$root/mujoco_warp/benchmarks/humanoid/three_humanoids.xml"
if [ -n "$tests" ]; then
  echo "== Tests of MuJoCo Warp on Metal (listed in dist/mjwarp_tests.txt, not required)"
  run python "$root/tools/mjwarp_metal_tests.py" > "$root/dist/mjwarp_tests.txt" 2>&1 || true
  grep "^MuJoCo Warp" "$root/dist/mjwarp_tests.txt" || tail -3 "$root/dist/mjwarp_tests.txt"
fi
[ -z "$failed" ] || { echo "FAILED:$failed" >&2; exit 1; }

echo "== Checked: $(basename "$wheel"), fork commit $(git -C "$root/warp" rev-parse --short HEAD)"
shasum -a 256 "$wheel"
