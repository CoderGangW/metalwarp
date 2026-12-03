"""Run tools/mjlab_metal_profile.py and list, for every kernel launched in blocks, the block size it ran with.

Usage: coop_report.py <path of mjlab_metal_profile.py> <arguments of the profile tool>
"""

import importlib.util
import sys

import warp._src.context as context

decisions = {}


def main():
    load = context._load_metal_kernel

    def recording_load(kernel, device, block_dim):
        result = load(kernel, device, block_dim)
        if block_dim is not None and block_dim > 1:
            entry = decisions.setdefault(kernel.key, [int(block_dim), result[1], 0])
            entry[2] += 1
        return result

    context._load_metal_kernel = recording_load

    spec = importlib.util.spec_from_file_location("profile_tool", sys.argv[1])
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    sys.argv = [sys.argv[1], *sys.argv[2:]]
    try:
        tool.main()
    finally:
        print("\n== kernels launched in blocks: requested block size, block size used, launches")
        for key, (requested, used, launches) in sorted(decisions.items(), key=lambda item: -item[1][2]):
            print(f"{key[-70:]:70s} {requested:5d} {used:5d} {launches:8d}")


if __name__ == "__main__":
    main()
