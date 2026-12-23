import { dlopen, FFIType, ptr } from "bun:ffi";
import { existsSync } from "node:fs";

const libPath = [
    "./dist/mgpu.dll", "../dist/mgpu.dll",
    "./dist/libmgpu.so", "../dist/libmgpu.so",
    "./dist/libmgpu.dylib", "../dist/libmgpu.dylib",
].find(existsSync);
if (!libPath) throw new Error("Built mgpu library not found in ./dist/");

const lib = dlopen(libPath, {
  mi_MgpuInit:            { args: [], returns: FFIType.i32 },
  mi_MgpuWarmup:          { args: [], returns: FFIType.i64 },
  mi_MgpuFinish:          { args: [], returns: FFIType.void },
  mi_MgpuSaxpyF32:        { args: [FFIType.i64, FFIType.i64, FFIType.i64, FFIType.f32], returns: FFIType.i64 },
  mi_MgpuExecVmF32:       { args: [FFIType.i64, FFIType.i64, FFIType.i64, FFIType.i64, FFIType.i64, FFIType.i32, FFIType.i64, FFIType.i32], returns: FFIType.i64 },
  mi_MgpuTotalDispatches: { args: [], returns: FFIType.i64 },
  mi_MgpuTotalElements:   { args: [], returns: FFIType.i64 },
  mi_MgpuLastKernelNs:    { args: [], returns: FFIType.i64 },
});

function runDemo() {
  const hasGpu = lib.symbols.mi_MgpuInit();
  const warmupNs = Number(lib.symbols.mi_MgpuWarmup());
  console.log(`[mgpu] Hardware OpenCL GPU: ${hasGpu === 1} (warmup: ${(warmupNs / 1e6).toFixed(2)} ms)`);

  const x = new Float32Array([1.0, 4.0, 9.0, 16.0]);
  const y = new Float32Array([2.0, 2.0, 3.0, 4.0]);
  const out = new Float32Array(4);

  // Custom bytecode: sqrt(x) * 10.0 + 1.0
  const ops = new Int32Array([1, 10, 2, 5, 2, 3]);
  const args = new Int32Array([0, 0, 0, 0, 1, 0]);
  const consts = new Float32Array([10.0, 1.0]);

  lib.symbols.mi_MgpuExecVmF32(ptr(x), ptr(out), 4, ptr(ops), ptr(args), ops.length, ptr(consts), consts.length);
  console.log("map(sqrt*10 + 1):", Array.from(out));

  lib.symbols.mi_MgpuSaxpyF32(ptr(x), ptr(y), 4, 2.0);
  console.log("saxpy(2*x + y):  ", Array.from(y));

  console.log(`Telemetry -> dispatches: ${lib.symbols.mi_MgpuTotalDispatches()} | total elements: ${lib.symbols.mi_MgpuTotalElements()}`);
  lib.symbols.mi_MgpuFinish();
}

function runBenchmark() {
  const N = 4_000_000;
  const x = new Float32Array(N);
  const outJs = new Float32Array(N);
  const outGpu = new Float32Array(N);
  for (let i = 0; i < N; i++) x[i] = (i % 100) + 1.0;

  const t0 = performance.now();
  for (let i = 0; i < N; i++) {
    outJs[i] = Math.sin(x[i]) * 2.5 + Math.sqrt(Math.abs(x[i])) - Math.tanh(x[i]);
  }
  const jsMs = performance.now() - t0;

  lib.symbols.mi_MgpuInit();
  lib.symbols.mi_MgpuWarmup();

  const ops = new Int32Array([1, 7, 2, 5, 1, 11, 10, 3, 1, 9, 4]);
  const args = new Int32Array(11);
  const consts = new Float32Array([2.5]);

  const t1 = performance.now();
  lib.symbols.mi_MgpuExecVmF32(ptr(x), ptr(outGpu), N, ptr(ops), ptr(args), ops.length, ptr(consts), consts.length);
  const gpuMs = performance.now() - t1;

  console.log(`\n--- Benchmark (${N.toLocaleString()} items) ---`);
  console.log(`Without mgpu (JS  CPU F32): ${jsMs.toFixed(2)} ms`);
  console.log(`With    mgpu (GPU     F32): ${gpuMs.toFixed(2)} ms (kernel: ${(Number(lib.symbols.mi_MgpuLastKernelNs()) / 1e6).toFixed(2)} ms)`);
  lib.symbols.mi_MgpuFinish();
}

runDemo();
if (process.argv.includes("--bench")) {
  runBenchmark();
}
