"""Time ways for the threads of a threadgroup to factor a matrix together, apart from Warp.

Every block of B threads loads an N x N symmetric positive definite matrix into threadgroup memory,
computes its lower Cholesky factor, and stores it. The variants differ in how a step divides its work:

  0  by columns, as metal_builtin.h does: step j computes column j, each thread for its rows
  1  the same, with the diagonal element computed in the loop of its row
  2  by trailing updates: step j scales column j, then all threads share the update of the rest evenly
  3  the same without scaling: the update divides by the diagonal, and the columns are scaled at the end
  4  as 2, stepping through the triangle without a square root
 12  as 2, storing the root of the diagonal element after the barrier, as metal_builtin.h does since stage 10
 13  as 12, stepping through the triangle without a square root

Usage: uv run --project <warp> --with pyobjc-framework-Metal python chol_lab.py [--n 35] [--b 32] [--blocks 4096]
"""

import argparse

import Metal
import numpy as np

device = Metal.MTLCreateSystemDefaultDevice()
queue = device.newCommandQueue()

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#if STORAGE == 0
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define SYNC threadgroup_barrier(mem_flags::mem_device)
#endif

inline int lane_row(int from, uint lane) { return from + int((lane + B - uint(from) % B) % B); }

kernel void factor(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   device float* scratch [[buffer(2)]], const device int* indices [[buffer(3)]],
                   device int* index_scratch [[buffer(4)]],
                   uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]])
{
    const uint base = group.x * (N * N);
#if STORAGE == 0
    threadgroup float A[N * N];
#else
    device float* A = scratch + base;
#endif
#if PAD > 0
    // more threadgroup memory, which every thread touches so that it stays
    threadgroup float padding[PAD];
#if TOUCH
#pragma clang loop unroll(disable)
    for (int i = lane; i < PAD; i += B)
        padding[i] = in[base + i % (N * N)];
#else
    // one element, at a place that the compiler cannot know
    if (lane == 0)
        padding[group.x % PAD] = 12345.0f;
#endif
    SYNC;
#endif
    // IDX 0 loads the matrix in place; the others gather it through indices that the block loads first
    // into threadgroup memory (1), into an array of each thread (2), or into a device buffer (3)
#if IDX == 1
    threadgroup int index_tile[N * N];
#define INDEX(linear) index_tile[linear]
#elif IDX == 2
    int index_tile[(N * N + B - 1) / B];
#define INDEX(linear) index_tile[(linear) / B]
#elif IDX == 3
    device int* index_tile = index_scratch + base;
#define INDEX(linear) index_tile[linear]
#else
#define INDEX(linear) linear
#endif
#if IDX > 0
#pragma clang loop unroll(disable)
    for (int linear = lane; linear < N * N; linear += B)
        INDEX(linear) = indices[linear];
    SYNC;
#endif
#pragma clang loop unroll(disable)
    for (int linear = lane; linear < N * N; linear += B) {
        const int r = linear / N, c = linear % N;
#if VARIANT == 11
        A[linear] = c < r ? 0.0f : in[base + INDEX(linear)];
#else
        A[linear] = c > r ? 0.0f : in[base + INDEX(linear)];
#endif
    }
    SYNC;

#if VARIANT == 0 || VARIANT == 1
    if (lane == 0)
        A[0] = sqrt(A[0]);
    SYNC;
#pragma clang loop unroll(disable)
    for (int j = 0; j + 1 < N; ++j) {
        const float inv_s = 1.0f / A[j * N + j];
#pragma clang loop unroll(disable)
        for (int i = lane_row(j + 1, lane); i < N; i += B) {
            float s = A[i * N + j];
#if VARIANT == 0
#pragma clang loop unroll(disable)
            for (int k = 0; k < j; ++k)
                s -= A[i * N + k] * A[j * N + k];
            s *= inv_s;
            A[i * N + j] = s;
            if (i == j + 1) {
                float diagonal = A[i * N + i] - s * s;
#pragma clang loop unroll(disable)
                for (int k = 0; k < j; ++k) {
                    const float v = A[i * N + k];
                    diagonal -= v * v;
                }
                A[i * N + i] = sqrt(diagonal);
            }
#else
            float diagonal = A[i * N + i];
#pragma clang loop unroll(disable)
            for (int k = 0; k < j; ++k) {
                const float v = A[i * N + k];
                s -= v * A[j * N + k];
                diagonal -= v * v;
            }
            s *= inv_s;
            A[i * N + j] = s;
            if (i == j + 1)
                A[i * N + i] = sqrt(diagonal - s * s);
#endif
        }
        SYNC;
    }
#elif VARIANT == 2 || VARIANT == 4 || VARIANT == 12 || VARIANT == 13
#pragma clang loop unroll(disable)
    for (int j = 0; j < N; ++j) {
        const float d = sqrt(A[j * N + j]);
        const float inv = 1.0f / d;
#if VARIANT == 12 || VARIANT == 13
#pragma clang loop unroll(disable)
        for (int i = lane_row(j + 1, lane); i < N; i += B)
            A[i * N + j] *= inv;
        SYNC;
        if (lane == 0)
            A[j * N + j] = d;
#else
#pragma clang loop unroll(disable)
        for (int i = lane_row(j, lane); i < N; i += B)
            A[i * N + j] = i == j ? d : A[i * N + j] * inv;
        SYNC;
#endif

        // the triangle below the diagonal of the rest, row by row: row r has r + 1 elements
        const int m = N - 1 - j;
        const int count = m * (m + 1) / 2;
#if VARIANT == 2 || VARIANT == 12
#pragma clang loop unroll(disable)
        for (int t = lane; t < count; t += B) {
            int r = int((sqrt(float(8 * t + 1)) - 1.0f) * 0.5f);
            int c = t - r * (r + 1) / 2;
            if (c > r) {
                c -= r + 1;
                ++r;
            }
#if VARIANT == 2
            else if (c < 0) {
                c += r;
                --r;
            }
#endif
            const int i = j + 1 + r, k = j + 1 + c;
            A[i * N + k] -= A[i * N + j] * A[k * N + j];
        }
#else
        int r = 0, c = lane;
#pragma clang loop unroll(disable)
        while (c > r) {
            c -= r + 1;
            ++r;
        }
#pragma clang loop unroll(disable)
        while (r < m) {
            const int i = j + 1 + r, k = j + 1 + c;
            A[i * N + k] -= A[i * N + j] * A[k * N + j];
            c += B;
#pragma clang loop unroll(disable)
            while (c > r) {
                c -= r + 1;
                ++r;
            }
        }
#endif
        SYNC;
    }
#elif VARIANT == 3
#pragma clang loop unroll(disable)
    for (int j = 0; j + 1 < N; ++j) {
        const float inv = 1.0f / A[j * N + j];
        const int m = N - 1 - j;
        const int count = m * (m + 1) / 2;
#pragma clang loop unroll(disable)
        for (int t = lane; t < count; t += B) {
            int r = int((sqrt(float(8 * t + 1)) - 1.0f) * 0.5f);
            int c = t - r * (r + 1) / 2;
            if (c > r) {
                c -= r + 1;
                ++r;
            } else if (c < 0) {
                c += r;
                --r;
            }
            const int i = j + 1 + r, k = j + 1 + c;
            A[i * N + k] -= A[i * N + j] * (A[k * N + j] * inv);
        }
        SYNC;
    }
    // scale the columns below the diagonal, then take the roots of the diagonal
    {
        const int count = (N - 1) * N / 2;
#pragma clang loop unroll(disable)
        for (int t = lane; t < count; t += B) {
            int r = int((sqrt(float(8 * t + 1)) - 1.0f) * 0.5f);
            int c = t - r * (r + 1) / 2;
            if (c > r) {
                c -= r + 1;
                ++r;
            } else if (c < 0) {
                c += r;
                --r;
            }
            A[(r + 1) * N + c] *= rsqrt(A[c * N + c]);
        }
        SYNC;
#pragma clang loop unroll(disable)
        for (int i = lane; i < N; i += B)
            A[i * N + i] = sqrt(A[i * N + i]);
        SYNC;
    }
#elif VARIANT == 5 || VARIANT == 7
    // by trailing updates, with the triangle of the rest folded into a rectangle of W columns
#pragma clang loop unroll(disable)
    for (int j = 0; j < N; ++j) {
        const float d = sqrt(A[j * N + j]);
        const float inv = 1.0f / d;
#pragma clang loop unroll(disable)
        for (int i = lane_row(j, lane); i < N; i += B)
            A[i * N + j] = i == j ? d : A[i * N + j] * inv;
        SYNC;
        if (j + 1 == N)
            break;

        const int m = N - 1 - j;
        const int e = 1 - (m & 1);
        const int W = (m + 1) / 2;
#if VARIANT == 5
        const int count = (m + e) * W;
#pragma clang loop unroll(disable)
        for (int t = lane; t < count; t += B) {
            const int r = t / W, c = t % W;
#else
        const int R = m + e;
        const int dq = B / W, dr = B % W;
        int r = int(lane) / W, c = int(lane) % W;
#pragma clang loop unroll(disable)
        for (; r < R; r += dq, c += dr) {
            if (c >= W) {
                c -= W;
                if (++r >= R)
                    break;
            }
#endif
            const bool low = r >= c + e;
            const int i = j + 1 + (low ? r - e : W + c - 1 + e);
            const int k = j + 1 + (low ? c : W + r);
            A[i * N + k] -= A[i * N + j] * A[k * N + j];
        }
        SYNC;
    }
#elif VARIANT == 10 || VARIANT == 11
    // by trailing updates, where no step reads an element that it writes: the update that completes
    // the next diagonal element takes its root (10: columns of the lower factor, 11: of the upper one)
#if VARIANT == 10
#define AT(row, col) A[(row) * N + (col)]
#else
#define AT(row, col) A[(col) * N + (row)]
#endif
    if (lane == 0)
        A[0] = sqrt(A[0]);
    SYNC;
#pragma clang loop unroll(disable)
    for (int j = 0; j + 1 < N; ++j) {
        const float inv = 1.0f / A[j * N + j];
#pragma clang loop unroll(disable)
        for (int i = lane_row(j + 1, lane); i < N; i += B)
            AT(i, j) *= inv;
        SYNC;

        const int m = N - 1 - j;
        const int count = m * (m + 1) / 2;
#pragma clang loop unroll(disable)
        for (int t = lane; t < count; t += B) {
            int r = int((sqrt(float(8 * t + 1)) - 1.0f) * 0.5f);
            int c = t - r * (r + 1) / 2;
            if (c > r) {
                c -= r + 1;
                ++r;
            } else if (c < 0) {
                c += r;
                --r;
            }
            const int i = j + 1 + r, k = j + 1 + c;
            const float value = AT(i, k) - AT(i, j) * AT(k, j);
            AT(i, k) = t == 0 ? sqrt(value) : value;
        }
        SYNC;
    }
#elif VARIANT == 6
    // by columns, with each row keeping its diagonal element up to date
    if (lane == 0)
        A[0] = sqrt(A[0]);
    SYNC;
#pragma clang loop unroll(disable)
    for (int j = 0; j + 1 < N; ++j) {
        const float inv_s = 1.0f / A[j * N + j];
#pragma clang loop unroll(disable)
        for (int i = lane_row(j + 1, lane); i < N; i += B) {
            float s = A[i * N + j];
#pragma clang loop unroll(disable)
            for (int k = 0; k < j; ++k)
                s -= A[i * N + k] * A[j * N + k];
            s *= inv_s;
            A[i * N + j] = s;
            const float diagonal = A[i * N + i] - s * s;
            A[i * N + i] = i == j + 1 ? sqrt(diagonal) : diagonal;
        }
        SYNC;
    }
#elif VARIANT == 9
    // forward and back substitution alone, as metal_builtin.h does them, with whatever A holds
#if STORAGE == 0
    threadgroup float X[N];
#else
    device float* X = out + base;
#endif
#pragma clang loop unroll(disable)
    for (int i = lane; i < N; i += B)
        X[i] = i == 0 ? A[i * N] / A[0] : A[i * N];
    SYNC;
#pragma clang loop unroll(disable)
    for (int j = 0; j < N - 1; ++j) {
        const float x_j = X[j];
#pragma clang loop unroll(disable)
        for (int i = lane_row(j + 1, lane); i < N; i += B) {
            float value = X[i] - A[i * N + j] * x_j;
            if (i == j + 1) {
                value /= A[i * N + i];
                if (i == N - 1)
                    value /= A[i * N + i];
            }
            X[i] = value;
        }
        SYNC;
    }
#pragma clang loop unroll(disable)
    for (int j = N - 1; j >= 1; --j) {
        const float x_j = X[j];
#pragma clang loop unroll(disable)
        for (int i = lane; i < j; i += B) {
            float value = X[i] - A[j * N + i] * x_j;
            if (i + 1 == j)
                value /= A[i * N + i];
            X[i] = value;
        }
        SYNC;
    }
#pragma clang loop unroll(disable)
    for (int i = lane; i < N; i += B)
        A[i] = X[i];
#endif
    // VARIANT 8 only loads and stores

#pragma clang loop unroll(disable)
    for (int linear = lane; linear < N * N; linear += B)
        out[base + linear] = A[linear];
#if PAD > 0
    if (lane == 0 && padding[(group.x + 1) % PAD] == 12345.0f)
        out[base] = 0.0f;
#endif
}
"""


PAD = 0
TOUCH = 1
STORAGE = 0
IDX = 0


def build(variant, n, b):
    options = Metal.MTLCompileOptions.new()
    options.setLanguageVersion_(Metal.MTLLanguageVersion3_0)
    options.setMathMode_(Metal.MTLMathModeSafe)
    options.setPreprocessorMacros_({"N": str(n), "B": str(b), "VARIANT": str(variant), "PAD": str(PAD), "TOUCH": str(TOUCH), "STORAGE": str(STORAGE), "IDX": str(IDX)})
    library, error = device.newLibraryWithSource_options_error_(SOURCE, options, None)
    if library is None:
        raise RuntimeError(str(error))
    pipeline, error = device.newComputePipelineStateWithFunction_error_(library.newFunctionWithName_("factor"), None)
    if pipeline is None:
        raise RuntimeError(str(error))
    return pipeline


def dispatch(pipeline, source, out, blocks, b, repeats, scratch=None):
    """Run the kernel ``repeats`` times in one command buffer and return the GPU seconds of one run."""
    command = queue.commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(source, 0, 0)
    encoder.setBuffer_offset_atIndex_(out, 0, 1)
    encoder.setBuffer_offset_atIndex_(scratch if scratch is not None else out, 0, 2)
    encoder.setBuffer_offset_atIndex_(INDICES, 0, 3)
    encoder.setBuffer_offset_atIndex_(INDEX_SCRATCH, 0, 4)
    for _ in range(repeats):
        encoder.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(blocks * b, 1, 1), Metal.MTLSizeMake(b, 1, 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if command.error() is not None:
        raise RuntimeError(str(command.error()))
    return (command.GPUEndTime() - command.GPUStartTime()) / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=35)
    parser.add_argument("--b", type=int, default=32)
    parser.add_argument("--blocks", type=int, nargs="+", default=[4096])
    parser.add_argument("--variants", type=int, nargs="+", default=[0, 1, 2, 3, 5, 6, 7, 8, 9])
    parser.add_argument("--pad", type=int, default=0, help="floats of threadgroup memory to add")
    parser.add_argument("--storage", type=int, default=0, help="0 threadgroup memory, 1 a device buffer")
    parser.add_argument("--idx", type=int, default=0, help="0 no gather, 1 threadgroup, 2 thread, 3 device indices")
    parser.add_argument("--no-touch", action="store_true", help="write one element of the added memory only")
    args = parser.parse_args()
    n, b = args.n, args.b
    global PAD, TOUCH, STORAGE, IDX
    IDX = args.idx
    STORAGE = args.storage
    PAD = args.pad
    TOUCH = 0 if args.no_touch else 1

    rng = np.random.default_rng(0)
    kinds = 8
    m = rng.standard_normal((kinds, n, n)).astype(np.float32)
    spd = m @ m.transpose(0, 2, 1) + n * np.eye(n, dtype=np.float32)
    expected = np.linalg.cholesky(spd.astype(np.float64))

    for blocks in args.blocks:
        data = np.ascontiguousarray(spd[np.arange(blocks) % kinds], dtype=np.float32)
        source = device.newBufferWithBytes_length_options_(data.tobytes(), data.nbytes, Metal.MTLResourceStorageModeShared)
        out = device.newBufferWithLength_options_(data.nbytes, Metal.MTLResourceStorageModeShared)
        scratch = device.newBufferWithLength_options_(data.nbytes, Metal.MTLResourceStorageModeShared)
        global INDICES, INDEX_SCRATCH
        arange = np.arange(n * n, dtype=np.int32)
        INDICES = device.newBufferWithBytes_length_options_(arange.tobytes(), arange.nbytes, Metal.MTLResourceStorageModeShared)
        INDEX_SCRATCH = device.newBufferWithLength_options_(data.nbytes, Metal.MTLResourceStorageModeShared)
        print(f"N = {n}, {blocks} blocks of {b} threads: ms for one launch, median (fastest), largest error of a factor")
        results = {}
        for variant in args.variants:
            pipeline = build(variant, n, b)
            for _ in range(3):
                dispatch(pipeline, source, out, blocks, b, 10, scratch)
            times = sorted(dispatch(pipeline, source, out, blocks, b, 20, scratch) for _ in range(15))
            factors = np.frombuffer(out.contents().as_buffer(data.nbytes), dtype=np.float32).reshape(blocks, n, n)
            if variant == 11:
                factors = factors.transpose(0, 2, 1)
            error = np.abs(np.tril(factors) - expected[np.arange(blocks) % kinds]).max() if variant not in (8, 9) else float("nan")
            results[variant] = factors.copy()
            same = "" if variant == 0 or 0 not in results else f", differs from variant 0 by {np.abs(factors - results[0]).max():.1e}"
            print(f"  variant {variant}: {times[len(times) // 2] * 1e3:7.3f} ({times[0] * 1e3:6.3f})   error {error:.1e}{same}")


if __name__ == "__main__":
    main()
