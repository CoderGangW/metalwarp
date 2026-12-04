#!/bin/sh
# Install what the launchers in tools/ run, next to this file.
#   ./setup.sh            MicroDuck training from the release: microduck_rl with the packages that it locks, and
#                         in the place of three of them the wheel of the Warp fork and the patched branches of
#                         mjlab and MuJoCo Warp. Nothing is built, and Xcode is not needed.
#   ./setup.sh --source   For development and tools/release.sh: the sources at the commits that the patches
#                         were made for, with the patches applied, and the Warp fork built from them.
# It can be run again: it keeps what is already there.
set -e
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"

# fetch <directory> <url> <commit>: a clone of the repository with the commit checked out
fetch() {
  [ -d "$1" ] || git clone "$2" "$1"
  git -C "$1" checkout --quiet --detach "$3"
}

# worktree <clone> <directory> <tag>: a second checkout of the clone, at a release
worktree() {
  [ -d "$2" ] && return
  git -C "$1" fetch --quiet origin tag "$3"
  git -C "$1" worktree add --detach "../$2" "$3"
}

# apply_patch <directory> <patch in tools/>: apply a patch unless the checkout already has it
apply_patch() {
  git -C "$1" apply --reverse --check "$root/tools/$2" 2>/dev/null && return
  git -C "$1" apply "$root/tools/$2" && return
  echo "$1 has changes that tools/$2 does not apply to, such as an older version of that patch." >&2
  echo "Set them aside with 'git -C $1 stash --include-untracked' and run this again." >&2
  exit 1
}

fetch microduck_rl https://github.com/pollen-robotics/microduck_rl 96a6d9b4b4947d7d96ab5957dfef2029bbb77a73

if [ "$1" != "--source" ]; then
  # The wheel of the Warp fork, and the branches that tools/mjlab_v1.3.0_metal.patch and
  # tools/mujoco_warp_v3.8.1_warp121.patch are the differences of.
  wheel="https://github.com/CoderGangW/metalwarp/releases/download/v0.1.0/warp_lang-1.21.0.dev0%2Bmetal.1-py3-none-macosx_11_0_arm64.whl"
  # The packages that microduck_rl locks, whose downloads are large, hence the longer timeout. The three
  # that follow take the place of the releases among them, so the launcher runs without another sync.
  (cd microduck_rl && UV_HTTP_TIMEOUT=600 uv sync && uv pip install --no-deps "warp-lang @ $wheel" \
      "mjlab @ git+https://github.com/CoderGangW/mjlab@17dff9dbc485d2bbbfab0aae9a3cda7cd5226d35" \
      "mujoco-warp @ git+https://github.com/CoderGangW/mujoco_warp@8d3cff2110f7e8f04aa6053ccc1f335697fdbbe3")
  echo "Done. See README.md for what to run."
  exit 0
fi

# The Warp fork with the Metal device. The files that Warp keeps in Git LFS are assets of its examples,
# which nothing here uses, so they stay pointers.
[ -d warp ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch codergangw/metal-backend \
    https://github.com/CoderGangW/warp warp

# mjlab for its own tasks, and the release that microduck_rl pins.
fetch mjlab https://github.com/mujocolab/mjlab a982b2105607524dd5f3567e12ae6cbc325113de
worktree mjlab mjlab_v1.3.0 v1.3.0

# MuJoCo Warp for the tools that step it directly, and the releases that the two versions of mjlab pin.
fetch mujoco_warp https://github.com/google-deepmind/mujoco_warp 867cee06a8b0de0776371481a68a2b08e92014e0
worktree mujoco_warp mujoco_warp_v4.0.1 v4.0.1
worktree mujoco_warp mujoco_warp_v3.8.1 v3.8.1

apply_patch mjlab mjlab_metal.patch
apply_patch mjlab_v1.3.0 mjlab_v1.3.0_metal.patch
apply_patch mujoco_warp_v3.8.1 mujoco_warp_v3.8.1_warp121.patch

# The native library of Warp, with the Metal device. The first build downloads Warp's LLVM libraries.
(cd warp && uv run build_lib.py)
# The packages that microduck_rl locks. Their downloads are large, hence the longer timeout.
(cd microduck_rl && UV_HTTP_TIMEOUT=600 uv sync)
echo "Done. See README.md for what to run."
