// mgpu 0.3.0 Bun tour. Run with --bench to time 100 steps on 4M floats.
import { dlopen, FFIType as T, ptr, CString } from "bun:ffi";
import { existsSync } from "node:fs";
import { resolve } from "node:path";

const libPath = ["mgpu.dll", "libmgpu.so", "libmgpu.dylib"]
  .flatMap((f) => [f, `dist/${f}`, `${import.meta.dir}/../dist/${f}`])
  .map((f) => resolve(f))
  .find(existsSync);
if (!libPath) throw new Error("mgpu library not found: run python build.py");

const { symbols: mg } = dlopen(libPath, {
  mi_MgpuInit: { args: [], returns: T.i32 },
  mi_MgpuFinish: { args: [], returns: T.void },
  mi_MgpuDeviceName: { args: [], returns: T.ptr },
  mi_MgpuAlloc: { args: [T.i64, T.i32], returns: T.i64 },
  mi_MgpuFree: { args: [T.i64], returns: T.i32 },
  mi_MgpuWrite: { args: [T.i64, T.ptr], returns: T.i32 },
  mi_MgpuRead: { args: [T.i64, T.ptr], returns: T.i32 },
  mi_MgpuIterate: {
    args: [T.ptr, T.i32, T.ptr, T.i32, T.ptr, T.ptr, T.ptr, T.i32, T.ptr, T.i32,
           T.ptr, T.i32, T.ptr, T.i32, T.i32, T.f64, T.i32],
    returns: T.i32,
  },
  mi_MgpuBufReduce: { args: [T.i64, T.i64, T.i32, T.ptr], returns: T.i32 },
});

function check(code) {
  if (code < 0) throw new Error(`mgpu error ${code}`);
  return code;
}

// u + 0.25 * (u[-1] + u[+1] - 2u) on a ring; opcodes are listed in mgpu.h
function heat(buf, n, steps, tol) {
  const states = new BigInt64Array([BigInt(buf)]);
  const ops = new Int32Array([1, 22, 22, 3, 1, 2, 5, 4, 2, 5, 3]);
  const args = new Int32Array([0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]);
  const lens = new Int32Array([11]);
  const consts = new Float64Array([2.0, 0.25]);
  const offs = new Int32Array([0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);
  const dims = new BigInt64Array([1n, 1n, 1n, BigInt(n)]);
  return check(mg.mi_MgpuIterate(ptr(states), 1, null, 0, ptr(ops), ptr(args), ptr(lens), 1,
    ptr(consts), 2, ptr(offs), 2, ptr(dims), 1, steps, tol, 10));
}

mg.mi_MgpuInit();
console.log("device:", String(new CString(mg.mi_MgpuDeviceName())));

const u = new Float32Array([0, 0, 0, 0, 100, 0, 0, 0]);
const buf = check(mg.mi_MgpuAlloc(8, 4));
check(mg.mi_MgpuWrite(buf, ptr(u)));
const done = heat(buf, 8, 1000, 1e-3);
check(mg.mi_MgpuRead(buf, ptr(u)));
const total = new Float64Array(1);
check(mg.mi_MgpuBufReduce(buf, buf, 1, ptr(total)));
console.log(`heat: ${done} steps, u[0]=${u[0].toFixed(2)} u[4]=${u[4].toFixed(2)}, sum=${total[0].toFixed(2)}`);
mg.mi_MgpuFree(buf);

if (process.argv.includes("--bench")) {
  const n = 4_000_000;
  const data = new Float32Array(n);
  const big = check(mg.mi_MgpuAlloc(n, 4));
  check(mg.mi_MgpuWrite(big, ptr(data)));
  const t = performance.now();
  heat(big, n, 100, -1);
  check(mg.mi_MgpuRead(big, ptr(data)));
  console.log(`bench: 100 steps on ${n} floats: ${(performance.now() - t).toFixed(1)} ms`);
  mg.mi_MgpuFree(big);
}
mg.mi_MgpuFinish();
