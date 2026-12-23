# mgpu (MiraiGPU)

**Universal, zero-boilerplate GPU compute for any programming language powered by [Mirai](https://mirailang.vercel.app/).**

`mgpu` compiles down to a single self-contained native library (`.dll`, `.so`, `.dylib`, or `.a`) that gives **Python, C, C++, Rust, Go, and JavaScript/Bun** instant access to **discrete GPUs, integrated GPUs, and automatic multi-core CPU fallback** via OpenCL with zero OpenCL setup, zero SDK dependencies, and full runtime telemetry.

---

## Features

- **Works on Every GPU (and CPU):** Runs on discrete AMD/NVIDIA/Intel GPUs, integrated graphics (`MIRAI_GPU=any`), or falls back automatically to multi-core CPU threads when no GPU is present.
- **Programmable Runtime GPU VM:** Pass custom math lambdas or bytecode sequences (`sin`, `cos`, `tanh`, `sqrt`, `exp`, `log`, `pow`, `abs`, `min`, `max`, etc.) to execute across millions of GPU threads at runtime.
- **Dual Precision (`F32` & `F64`):** Choose single-precision `f32` for maximum consumer GPU throughput or `f64` for double precision.
- **Explicit Lifecycle & Batching:** You control when to initialize (`MgpuInit`), pre-compile OpenCL kernels (`MgpuWarmup`), batch operations in VRAM (`MgpuBegin` / `MgpuEnd`), and shut down (`MgpuFinish`).
- **Built-in Telemetry:** Track exact host-to-device copy times, GPU kernel execution times, dispatch counts, and active hardware status.

---

## Project Structure

```text
mgpu/
├── mgpu.mi                  # Core GPU kernels & C-ABI exports (written in Mirai)
├── build.py                 # Cross-platform build script (.dll, .lib, .so, .dylib, .a)
├── wrappers/
│   ├── mgpu.h               # C / C++ / Go / Rust FFI header
│   └── mgpu.py              # Python wrapper with AST lambda-to-GPU compiler
└── examples/
    ├── mgpu_example.py      # Python example (--bench for CPU vs GPU benchmark)
    ├── mgpu_example.c       # C static/dynamic linking example
    ├── mgpu_example.cpp     # C++ example
    ├── mgpu_example.rs      # Rust FFI example
    ├── mgpu_example.go      # Go cgo example
    └── mgpu_example.js      # Bun / JS FFI example
```

---

## Building from Source

Requires **Mirai 0.5.2+** and **Clang / LLVM** (`llvm-objcopy`, `llvm-ar`) on your `PATH`:

```bash
python build.py
```

Artifacts are written to `./dist/`:
- **Windows:** `mgpu.dll`, `mgpu.lib` (MSVC import lib), `libmgpu.a` (MinGW static lib)
- **Linux:** `libmgpu.so`, `libmgpu.a`
- **macOS:** `libmgpu.dylib`, `libmgpu.a`

*(End-users consuming pre-built binaries do **not** need Mirai or LLVM installed.)*

---

## Quickstart Examples

### Python (`wrappers/mgpu.py`)

```python
import numpy as np
from wrappers.mgpu import Mgpu

gpu = Mgpu(allow_integrated=True)
gpu.init()
gpu.warmup()  # Pre-compiles OpenCL kernels up front

x = np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32)
y = np.array([2.0, 2.0, 3.0, 4.0], dtype=np.float32)

# Compile & run custom Python lambdas directly on the GPU
res = gpu.map(x, lambda a: sqrt(a) * 10.0 + 1.0)
dist = gpu.zip_with(x, y, lambda a, b: sqrt(a * a + b * b))
dot = gpu.dot(x, y)

print("Mapped:", res)       # [11. 21. 31. 41.]
print("Hypot: ", dist)      # [2.236068 4.472136 9.486833 16.492422]
print("Stats: ", gpu.stats())
gpu.finish()
```

Run the full example (and optional benchmark):
```bash
python examples/mgpu_example.py
python examples/mgpu_example.py --bench
```

### C / C++ (`wrappers/mgpu.h`)

```c
#include <stdio.h>
#include <stdint.h>
#include "wrappers/mgpu.h"

int main(void) {
    mi_MgpuInit();
    mi_MgpuWarmup();

    float x[] = {1.0f, 4.0f, 9.0f, 16.0f};
    float y[] = {2.0f, 2.0f, 3.0f, 4.0f};

    // y = 2.0 * x + y on GPU
    mi_MgpuSaxpyF32((int64_t)(uintptr_t)x, (int64_t)(uintptr_t)y, 4, 2.0f);
    printf("Result: [%.1f, %.1f, %.1f, %.1f]\n", y[0], y[1], y[2], y[3]);

    mi_MgpuFinish();
    return 0;
}
```

### Rust & Bun / JS

```bash
# Rust (Windows MSVC)
rustc -O examples/mgpu_example.rs -L dist -o dist/mgpu_example_rs.exe
./dist/mgpu_example_rs.exe --bench

# Bun / JavaScript
bun examples/mgpu_example.js --bench
```

---

## GPU Stack-VM Opcodes (`mi_MgpuExecVm*` / `mi_MgpuZipVm*`)

Any host language can compile expressions into a flat `int32_t` opcode array and execute them across all GPU threads:

| Opcode | Instruction | Stack Effect | Opcode | Instruction | Stack Effect |
| :---: | :--- | :--- | :---: | :--- | :--- |
| `1` | `PUSH_X` | `-> x[i]` | `12` | `POW` | `a, b -> pow(a, b)` |
| `2` | `PUSH_CONST` | `-> consts[arg]` | `13` | `PUSH_Y` | `-> y[i]` (`ZipVm` only) |
| `3` | `ADD` | `a, b -> a + b` | `14` | `EXP` | `a -> exp(a)` |
| `4` | `SUB` | `a, b -> a - b` | `15` | `LOG` | `a -> log(a)` |
| `5` | `MUL` | `a, b -> a * b` | `16` | `MIN` | `a, b -> min(a, b)` |
| `6` | `DIV` | `a, b -> a / b` | `17` | `MAX` | `a, b -> max(a, b)` |
| `7` | `SIN` | `a -> sin(a)` | `18` | `NEG` | `a -> -a` |
| `8` | `COS` | `a -> cos(a)` | `19` | `FLOOR` | `a -> floor(a)` |
| `9` | `TANH` | `a -> tanh(a)` | `20` | `CEIL` | `a -> ceil(a)` |
| `10` | `SQRT` | `a -> sqrt(a)` | `21` | `ATAN` | `a -> atan(a)` |
| `11` | `ABS` | `a -> fabs(a)` | | | |

---

## Environment Controls

| Variable | Effect |
| :--- | :--- |
| `MIRAI_GPU=any` | Enables integrated GPUs and CPU OpenCL devices in addition to discrete GPUs |
| `MIRAI_GPU=force` | Forces GPU execution even on small arrays |
| `MIRAI_GPU=0` | Disables GPU and runs all kernels on multi-core CPU |
| `MIRAI_GPU_VERBOSE=1` | Prints active device name, item counts, and fallback reasons to stderr |
| `MGPU_LIB_PATH=/path` | Overrides automatic binary discovery in wrappers |