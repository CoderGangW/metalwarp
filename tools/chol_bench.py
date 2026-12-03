"""Time the parts of a kernel that factors and solves one dense block per thread block, as MuJoCo Warp does.

The kernels follow ``_tile_cholesky_factorize_solve_block`` (a gathered block) and ``_update_gradient_cholesky``
(a block loaded from a 3D array). ``--stage`` selects how much of the kernel runs: 0 loads and stores,
1 also factors, 2 also solves.

Usage: uv run --project <warp> python chol_bench.py [--n 35] [--block-dim 32] [--blocks 4096]
"""

import argparse
import time

import numpy as np

import warp as wp


def gathered(n: int, stage: int, index_storage: str = "shared"):
    area = n * n
    shared_indices = index_storage == "shared"

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        M_in: wp.array2d[float],
        elemid: wp.array[int],
        y: wp.array2d[float],
        x: wp.array2d[float],
        L_out: wp.array2d[float],
    ):
        worldid, blk = wp.tid()
        if wp.static(shared_indices):
            idx = wp.tile_load(elemid, shape=(area,), offset=(blk * area,), storage="shared")
        else:
            idx = wp.tile_load(elemid, shape=(area,), offset=(blk * area,))
        block = wp.tile_load_indexed(M_in[worldid], idx, shape=(area,), storage="shared")
        L = wp.tile_reshape(block, (n, n))
        if wp.static(stage >= 1):
            wp.tile_cholesky_inplace(L, fill_mode="upper")
        wp.tile_store(L_out[worldid], wp.tile_reshape(L, (area,)), offset=(0,))
        if wp.static(stage >= 2):
            rhs = wp.tile_load(y[worldid], shape=(n,), offset=(0,))
            sol = wp.tile_cholesky_solve(L, rhs, fill_mode="upper")
            wp.tile_store(x[worldid], sol, offset=(0,))

    return kernel


def dense(n: int, stage: int):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        h_in: wp.array3d[float],
        y: wp.array2d[float],
        x: wp.array2d[float],
    ):
        worldid = wp.tid()
        mat_tile = wp.tile_load(h_in[worldid], shape=(n, n))
        if wp.static(stage >= 1):
            wp.tile_cholesky_inplace(mat_tile, fill_mode="upper")
        input_tile = wp.tile_load(y[worldid], shape=n)
        if wp.static(stage >= 2):
            output_tile = wp.tile_cholesky_solve(mat_tile, input_tile, fill_mode="upper")
            wp.tile_store(x[worldid], wp.tile_map(wp.mul, output_tile, -1.0))
        else:
            # keep the matrix tile alive: without a use the load could be dropped
            wp.tile_store(x[worldid], wp.tile_map(wp.mul, input_tile, wp.tile_extract(mat_tile, n - 1, n - 1)))

    return kernel


def timed(launch, device, repeats=15, burst=20):
    for _ in range(3):
        launch()
    wp.synchronize_device(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(burst):
            launch()
        wp.synchronize_device(device)
        times.append((time.perf_counter() - start) / burst)
    times.sort()
    return times[len(times) // 2] * 1e3, times[0] * 1e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=35)
    parser.add_argument("--block-dim", type=int, nargs="+", default=[32])
    parser.add_argument("--blocks", type=int, default=4096)
    parser.add_argument("--device", default="metal")
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    n, blocks, device = args.n, args.blocks, args.device

    rng = np.random.default_rng(0)
    m = rng.standard_normal((blocks, n, n)).astype(np.float32)
    spd = m @ m.transpose(0, 2, 1) + n * np.eye(n, dtype=np.float32)
    rhs = rng.standard_normal((blocks, n)).astype(np.float32)
    factor = np.linalg.cholesky(spd.astype(np.float64)).transpose(0, 2, 1)
    solution = np.linalg.solve(spd.astype(np.float64), rhs.astype(np.float64)[..., None])[..., 0]

    with wp.ScopedDevice(device):
        M = wp.array(spd.reshape(blocks, n * n), dtype=float)
        h = wp.array(spd, dtype=float)
        elemid = wp.array(np.arange(n * n), dtype=int)
        y = wp.array(rhs, dtype=float)
        x = wp.zeros((blocks, n), dtype=float)
        L = wp.zeros((blocks, n * n), dtype=float)

        for block_dim in args.block_dim:
            print(f"N = {n}, {blocks} blocks of {block_dim} threads on {device}: ms for one launch, median (fastest)")
            for stage in [s for s in args.stages for _ in range(2)]:
                index_storage = "register" if getattr(main, "flip", False) else "shared"
                main.flip = not getattr(main, "flip", False)
                kernel = gathered(n, stage, index_storage)

                def launch(kernel=kernel):
                    wp.launch_tiled(
                        kernel, dim=(blocks, 1), inputs=[M, elemid, y], outputs=[x, L], block_dim=block_dim
                    )

                median, fastest = timed(launch, wp.get_device())
                line = f"  gathered, {index_storage:8s} indices, stage {stage}: {median:7.3f} ({fastest:6.3f})"
                if stage >= 1:
                    got = np.triu(L.numpy().reshape(blocks, n, n))
                    line += f"   factor error {np.abs(got - factor).max():.1e}"
                if stage >= 2:
                    line += f"   solution error {np.abs(x.numpy() - solution).max():.1e}"
                print(line)

            for stage in args.stages:
                kernel = dense(n, stage)

                def launch(kernel=kernel):
                    wp.launch_tiled(kernel, dim=blocks, inputs=[h, y], outputs=[x], block_dim=block_dim)

                median, fastest = timed(launch, wp.get_device())
                line = f"  dense,    stage {stage}: {median:7.3f} ({fastest:6.3f})"
                if stage >= 2:
                    line += f"   solution error {np.abs(-x.numpy() - solution).max():.1e}"
                print(line)


if __name__ == "__main__":
    main()
