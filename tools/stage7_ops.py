"""Run a tool script with a later stage of the Metal backend turned off, for paired runs.

--stage7 launches every kernel in blocks of one thread, as before stage 8. --no-graph makes mjlab call the
simulation step directly, as before stage 9, where it replays a recorded graph. --stage9 <header> compiles
kernels with the given metal_builtin.h of stage 9 and keeps every shared tile in threadgroup memory, as
before stage 10; its kernels go to a cache of their own next to that header, and its launches use the block
sizes of MuJoCo Warp, as --default-blocks alone does: mjlab main sets larger blocks for the Cholesky kernels
of larger models since stage 10. --cholesky-blocks <n> sets the block size of those kernels.
--stage10 <io.py> undoes what stage 11 changed in the MicroDuck stack: mjlab 1.3.0 adds a site per
environment again, and set_const comes from the given io.py of the MuJoCo Warp release
(git -C mujoco_warp_v3.8.1 show HEAD:mujoco_warp/_src/io.py). The other two settings of stage 11 are the
caller's: OMP_NUM_THREADS=12, and no njmax of its own. --release-set-const <io.py> undoes only set_const.

Usage: stage7_ops.py <path of the tool> [--stage7] [--no-graph] [--cpu-graph] [--no-sites] [--stage9 <header>]
       [--default-blocks] [--cholesky-blocks <n>] [--stage10 <io.py>] [--release-set-const <io.py>]
       <arguments of the tool>
"""
import importlib.util
import os
import sys

import warp._src.context as context


def take(option):
    """Remove an option with a value from the arguments and return the value, or None."""
    if option not in sys.argv:
        return None
    at = sys.argv.index(option)
    value = sys.argv[at + 1]
    del sys.argv[at : at + 2]
    return value


def main():
    spec = importlib.util.spec_from_file_location("tool", sys.argv[1])
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    sys.argv = [sys.argv[1], *sys.argv[2:]]
    if "--stage7" in sys.argv:
        sys.argv.remove("--stage7")
        load = context._load_metal_kernel
        context._load_metal_kernel = lambda kernel, device, block_dim: load(kernel, device, 1)
    if "--no-graph" in sys.argv:
        sys.argv.remove("--no-graph")
        from mjlab.sim.sim import Simulation

        # the name in mjlab 1.3.0 and in mjlab main
        for name in ("_should_use_cuda_graph", "_can_capture_graphs"):
            if hasattr(Simulation, name):
                setattr(Simulation, name, lambda self: False)
    if "--cpu-graph" in sys.argv:
        # mjlab 1.3.0 replays graphs only on GPUs; mjlab main also does on the CPU
        sys.argv.remove("--cpu-graph")
        from mjlab.sim.sim import Simulation

        Simulation._should_use_cuda_graph = lambda self: True
    header = take("--stage9")
    if header is not None:
        import warp as wp
        import warp._src.codegen as codegen

        with open(header, encoding="utf-8") as file:
            text = file.read()
        codegen.metal_module_header = lambda: text
        codegen.metal_thread_tiles = lambda adj: set()
        # generated code is cached under the hash of the header, which does not cover the tile storage
        wp.config.kernel_cache_dir = os.path.join(os.path.dirname(os.path.abspath(header)), "kernel_cache")
    default_blocks = header is not None or "--default-blocks" in sys.argv
    if "--default-blocks" in sys.argv:
        sys.argv.remove("--default-blocks")
    blocks = take("--cholesky-blocks")
    if default_blocks or blocks is not None:
        from mjlab.sim.sim import Simulation

        create_graph = Simulation.create_graph

        # mjlab records its graphs, or leaves them out, after it has made its own settings for the model
        def create_graph_with_blocks(self):
            block_dim = self._wp_model.block_dim
            if default_blocks:
                block_dim = self._wp_model.block_dim = type(block_dim)()
            if blocks is not None:
                for name in ("cholesky_factorize", "cholesky_factorize_solve", "cholesky_solve", "update_gradient_cholesky"):
                    setattr(block_dim, name, int(blocks))
            create_graph(self)

        Simulation.create_graph = create_graph_with_blocks
    stage10_io = take("--stage10")
    release_io = take("--release-set-const") or stage10_io
    if release_io is not None:
        import mujoco_warp

        spec = importlib.util.spec_from_file_location("mujoco_warp._src.io_release", release_io)
        io_release = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(io_release)
        # mjlab looks these up in the package at every call
        mujoco_warp.set_const = io_release.set_const
        mujoco_warp.set_const_0 = io_release.set_const_0
    if stage10_io is not None:
        from mjlab.terrains.terrain_entity import TerrainEntity

        init = TerrainEntity.__init__

        def init_with_sites(self, cfg, *args, **kwargs):
            cfg.debug_vis = True
            init(self, cfg, *args, **kwargs)

        TerrainEntity.__init__ = init_with_sites
    if "--no-sites" in sys.argv:
        # mjlab 1.3.0 adds a debug site per environment to every world; mjlab main does so only with debug_vis.
        sys.argv.remove("--no-sites")
        from mjlab.terrains.terrain_entity import TerrainEntity

        TerrainEntity._add_env_origin_sites = lambda self: None
    tool.main()


if __name__ == "__main__":
    main()
