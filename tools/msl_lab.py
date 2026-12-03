"""Compile and run hand-written Metal kernels, independent of Warp, to study GPU compiler behavior.

A kernel takes a float buffer ``in`` at index 0 and writes a float buffer ``out`` at index 1:

    kernel void probe(const device float* in [[buffer(0)]], device float* out [[buffer(1)]])

``run()`` executes it on the GPU. ``run_air_on_cpu()`` executes the output of the Metal front end
(the AIR bitcode) on the CPU through LLVM, which tells a front end problem from one in the GPU
compiler: if the AIR computes the right values on the CPU, the GPU compiler is at fault.

Usage, from the Warp fork so that its Python environment is used:

    cd warp
    uv run --with pyobjc-framework-Metal --with llvmlite python ../tools/<script using this module>.py
"""

import ctypes
import re

import Metal
import numpy as np

device = Metal.MTLCreateSystemDefaultDevice()
_queue = device.newCommandQueue()


def compile_library(source, *, macros=None, language=None, math=None, optimization=None):
    """Compile Metal source and return the library. Raises with the compiler's message on failure."""
    options = Metal.MTLCompileOptions.new()
    options.setLanguageVersion_(Metal.MTLLanguageVersion3_0 if language is None else language)
    options.setMathMode_(Metal.MTLMathModeSafe if math is None else math)
    if optimization is not None:
        options.setOptimizationLevel_(optimization)
    if macros:
        options.setPreprocessorMacros_({key: str(value) for key, value in macros.items()})
    library, error = device.newLibraryWithSource_options_error_(source, options, None)
    if library is None:
        raise RuntimeError(str(error))
    return library


def run(source, data, out_floats, *, name="probe", threads=1, **compile_options):
    """Run kernel ``name`` on the GPU with ``data`` in buffer 0 and return buffer 1 as ``out_floats`` floats."""
    library = compile_library(source, **compile_options)
    pipeline, error = device.newComputePipelineStateWithFunction_error_(library.newFunctionWithName_(name), None)
    if pipeline is None:
        raise RuntimeError(str(error))
    data = np.ascontiguousarray(data, dtype=np.float32)
    source_buffer = device.newBufferWithBytes_length_options_(data.tobytes(), data.nbytes, Metal.MTLResourceStorageModeShared)
    out_buffer = device.newBufferWithLength_options_(out_floats * 4, Metal.MTLResourceStorageModeShared)
    command = _queue.commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(source_buffer, 0, 0)
    encoder.setBuffer_offset_atIndex_(out_buffer, 0, 1)
    encoder.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(threads, 1, 1), Metal.MTLSizeMake(1, 1, 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if command.error() is not None:
        raise RuntimeError(str(command.error()))
    return np.frombuffer(out_buffer.contents().as_buffer(out_floats * 4), dtype=np.float32).copy()


def air(source, *, name="probe", **compile_options):
    """Return the AIR of kernel ``name`` as LLVM IR text. Uses a private Metal API and llvmlite."""
    import llvmlite.binding as llvm  # noqa: PLC0415

    function = compile_library(source, **compile_options).newFunctionWithName_(name)
    return str(llvm.parse_bitcode(bytes(function.bitcodeData())))


# AIR intrinsics that kernels in these experiments call, mapped to their LLVM counterparts.
_AIR_INTRINSICS = {
    "air.fma.f32": "llvm.fma.f32",
    "air.sqrt.f32": "llvm.sqrt.f32",
    "air.fabs.f32": "llvm.fabs.f32",
}


def run_air_on_cpu(source, data, out_floats, *, name="probe", **compile_options):
    """Run the AIR of kernel ``name`` on the CPU and return its output buffer."""
    import llvmlite.binding as llvm  # noqa: PLC0415

    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    text = air(source, name=name, **compile_options)
    text = re.sub(r"^target datalayout = .*$", "", text, flags=re.M)
    text = re.sub(r"^target triple = .*$", f'target triple = "{llvm.get_process_triple()}"', text, flags=re.M)
    for air_name, llvm_name in _AIR_INTRINSICS.items():
        declaration = re.search(rf"^declare (\w+) @{re.escape(air_name)}\((.*?)\).*$", text, flags=re.M)
        if declaration is None:
            continue
        result, parameters = declaration[1], [p.strip().split()[0] for p in declaration[2].split(",")]
        arguments = ", ".join(f"{t} %a{i}" for i, t in enumerate(parameters))
        body = (
            f"declare {result} @{llvm_name}({', '.join(parameters)})\n"
            f"define {result} @{air_name}({arguments}) {{\n"
            f"  %r = call {result} @{llvm_name}({arguments})\n  ret {result} %r\n}}"
        )
        text = text.replace(declaration[0], body)
    # Conversions are named air.convert.<to kind>.<to type>.<from kind>.<from type>, with kinds f, s, and u.
    casts = {("u", "f"): "fptoui", ("s", "f"): "fptosi", ("f", "u"): "uitofp", ("f", "s"): "sitofp"}
    for declaration in re.finditer(r"^declare (\w+) @(air\.convert\.(\w)\.\w+\.(\w)\.\w+)\((\w+)\).*$", text, flags=re.M):
        result, intrinsic, to_kind, from_kind, parameter = declaration.groups()
        body = (
            f"define {result} @{intrinsic}({parameter} %a) {{\n"
            f"  %r = {casts[(to_kind, from_kind)]} {parameter} %a to {result}\n  ret {result} %r\n}}"
        )
        text = text.replace(declaration[0], body)
    module = llvm.parse_assembly(text)
    module.verify()
    engine = llvm.create_mcjit_compiler(module, llvm.Target.from_default_triple().create_target_machine())
    engine.finalize_object()
    data = np.ascontiguousarray(data, dtype=np.float32)
    out = np.zeros(out_floats, dtype=np.float32)
    kernel = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(engine.get_function_address(name))
    kernel(data.ctypes.data, out.ctypes.data)
    return out
