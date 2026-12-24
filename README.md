# mgpu (MiraiGPU) 0.2.0

GPU compute through OpenCL for Python, C, C++, Rust, Go and Bun, built with [Mirai](https://mirailang.vercel.app/) and a small C engine. Falls back to the CPU when there is no GPU.

## Install

Download the Windows x64 release. No Mirai or LLVM is needed; GPU use needs your graphics driver's OpenCL support.

| File | Used for |
| :--- | :--- |
| `mgpu.dll` | The library (needed at run time) |
| `mgpu.lib` | MSVC import library (C, C++, Rust) |
| `libmgpu.a` | Static archive for Clang |
| `mgpu.h` | C header |
| `mgpu.py` | Python wrapper (needs NumPy) |

**Upgrading from 0.1:** replace all the files together, rebuild compiled programs, and read [CHANGELOG.md](CHANGELOG.md).

## Python

Put `mgpu.py` and `mgpu.dll` next to your script.

```python
import numpy as np
from mgpu import Mgpu

gpu = Mgpu()
x = np.arange(1_000_000, dtype=np.float32)

y = gpu.map(x, lambda a: sqrt(a) * 10 + 1)
z = gpu.zip_with(x, y, lambda a, b: where(a > b, a, b))
print(gpu.device, gpu.sum(z))
```

**Many steps.** Use `iterate` instead of calling `map` in a loop, so data is copied only once.

```python
u = gpu.stencil(u, lambda a: a + 0.1*(a[-1,0] + a[1,0] + a[0,-1] + a[0,1] - 4*a),
                steps=1000, boundary="clamp", tol=1e-5)
print(gpu.last_steps)          # steps actually run

u, v = gpu.iterate((u, v), lambda u, v: (u + 0.1*v, v - 0.1*u), steps=50)
```

**Data that stays on the device.**

```python
with gpu.upload(x) as data, gpu.upload(force) as f:
    gpu.iterate(data, lambda a, s: a + s, y=f, steps=10)   # updates data in place
    print(gpu.max(data))
    result = data.read()
```

Inside expressions: `+ - * / **`, comparisons, `&`, `|`, `where`, `min`, `max`, `abs`, `pow`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `atan`, `floor`, `ceil`, `coord(axis)`, and neighbour access such as `a[-1]` or `a[0,1]`. Python `if`, `and`, `or` cannot be used.

## C, C++, Rust, Go, Bun

Buffers and `mi_MgpuIterate` take programs as postfix opcode arrays (names are in `mgpu.h`). See `examples/` for a complete heat-diffusion program in each language. The 0.1 functions (`mi_MgpuSaxpy*`, `ExecVm*`, `ZipVm*` and so on) keep their signatures; their VM does not accept the comparison or `where` opcodes.

Run from the repository root after building:

```bash
# C / C++ (MSVC command prompt)
cl /O2 examples\mgpu_example.c /Iwrappers dist\mgpu.lib /Fe:dist\example_c.exe
cl /O2 /EHsc examples\mgpu_example.cpp /Iwrappers dist\mgpu.lib /Fe:dist\example_cpp.exe
# Rust
rustc -O examples/mgpu_example.rs -L dist -o dist/example_rs.exe
# Go (needs a cgo toolchain)
go run examples/mgpu_example.go
# Bun
bun examples/mgpu_example.js
```

Keep `mgpu.dll` next to the program or on `PATH`. Add `--bench` to any example for a timing run.

## Limits

- Not thread-safe.
- Free buffers yourself; `mi_MgpuFinish` does not.
- Without an OpenCL device the engine interprets on one CPU core, which is slow.
- `stats()` in Python covers all calls; the C telemetry counters cover only the 0.1-style calls.
- On Linux and macOS, build from source.

## Environment

| Variable | Effect |
| :--- | :--- |
| `MIRAI_GPU=any` | Also accept CPU OpenCL devices |
| `MIRAI_GPU=0` | Disable OpenCL |
| `MIRAI_GPU_VERBOSE=1` | Log which device runs each kernel |
| `MGPU_LIB_PATH` | Path to the library for the Python wrapper |

## Building and releasing

Requires Mirai 0.5.2 and Clang/LLVM on `PATH`.

```bash
python build.py
python tests/test_mgpu.py
python tests/bench.py
python package_release.py     # Windows: collects the five release files
```

`mgpu.mi` holds the Mirai kernels, `mgpu_engine.c` the buffers and compiled kernels, and `mgpu_trim.c` a workaround for a Mirai 0.5.2 memory leak (recheck it when upgrading Mirai).
