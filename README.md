# mgpu (MiraiGPU) 0.3.0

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

Put `mgpu.py` and `mgpu.dll` next to your script. The full list of functions is in [docs/API.md](docs/API.md).

```python
import numpy as np
from mgpu import Mgpu

gpu = Mgpu()
a = gpu.array(np.random.rand(1000, 1000).astype(np.float32))

b = np.sqrt(a * a + 1) / 2        # nothing has run yet
print(b.mean(), b.max(axis=0))    # runs as one kernel, then reduces
c = (a @ a.T)[:10, :10]
a[a > 0.9] = 0
result = c.numpy()                # copy back to NumPy
```

**Simulations and stencils.** `iterate` runs many steps without copying data back each time.

```python
u = gpu.stencil(u, lambda a: a + 0.1*(a[-1,0] + a[1,0] + a[0,-1] + a[0,1] - 4*a),
                steps=1000, boundary="clamp", tol=1e-5)
u, v = gpu.iterate((u, v), lambda u, v: (u + 0.1*v, v - 0.1*u), steps=50)
```

**One-off calls** take and return NumPy arrays: `gpu.map`, `zip_with`, `matmul`, `fft`, `sort`, `histogram`, `convolve` and more.

**Linear equations:** `gpu.solve(a, b)`, `gpu.inv(a)`, `gpu.det(a)`.

**Cookbook.** `python examples/cookbook.py` runs game of life, a Mandelbrot set, image filters, linear regression, a small neural network, k-means and an equation solver.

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

Requires Mirai 0.5.4 and Clang/LLVM on `PATH`.

```bash
python build.py
python tests/test_mgpu.py
python tests/bench.py
python package_release.py     # Windows: collects the five release files
```

`mgpu.mi` holds the Mirai kernels and `mgpu_engine.c` the buffers, compiled kernels and N-D operations.
