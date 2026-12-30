# Changelog

## 0.3.0

### Added
- **GPU arrays** (`gpu.array`): NumPy-style maths fused into one kernel; slicing, masks and index lists; `reshape`, `concatenate`, `stack`.
- **Array creation and helpers:** `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `roll`, `flip`, `pad`, `diff`, `diag`, `trace`, `clip`, `any`, `all`, `count_nonzero`.
- **Statistics:** `sum`, `min`, `max`, `mean`, `var`, `std` with `axis`; `argmin`, `argmax`, `cumsum`, `sort`, `histogram`.
- **Matrices and signals:** N-D and batched `matmul` with a tiled kernel, `transpose`, `tensordot`, `outer`, `norm`, `fft`, `ifft`, `convolve`.
- **Linear equations:** `solve`, `inv`, `det` (`mi_MgpuSolve`).
- **Cookbook:** `examples/cookbook.py`.
- **Also:** `random`, `take`, broadcasting of array inputs, `%`, `tan`, `asin`, `acos`, `atan2`, `sinh`, `cosh`, `log2`, `log10`, `sigmoid`, `relu`, `sign`.
- **C ABI:** `mi_MgpuIterateND`, `AxisReduce`, `Cumsum`, `Sort`, `Random`, `Take`, `Histogram`, `MatMul`, `Permute`, `FFT`, `Strided`, `Gather`.

### Improved
- Freed device buffers are reused, and up to 256 kernels stay cached.
- Changing a number in an expression no longer compiles a new kernel.
- Stencils and `coord` work on up to 8 dimensions (previously 4).
- Buffers can be passed to most operations and stay on the device.

### Changed behaviour
- 8 and 16-bit integer and boolean inputs are processed as float32 (previously float64).
- `matmul` of 1-D inputs and stacks follows `np.matmul`.

### Build
- Building from source needs Mirai 0.5.4. It frees arena memory itself, so `mgpu_trim.c` is removed.

## 0.2.0

### Added
- `iterate` / `stencil`: many steps on 1D to 4D grids with `clamp`, `wrap` or `zero` edges.
- Early stop (`tol`), several fields updated together, comparisons and `where`.
- Persistent device buffers (`upload`, `alloc`; `mi_MgpuAlloc` / `Write` / `Read` / `Free`).
- Each expression is compiled into its own OpenCL kernel.
- F32 matrix multiply (`mi_MgpuMatMulF32`); `sum`, `min`, `max`, `dot` in the array's own precision.
- Test suite, benchmark and release script.

### Fixed
- Calls inside `batch()` returned zeros and could write into freed memory.
- Deep expressions overflowed the 4-slot VM stack silently (now 16, with an error).
- Memory leaked on every call.
- The Linux shared library failed to link.
- Mismatched shapes were not rejected.

### Changed behaviour
- `batch()`, `mi_MgpuBegin` and `mi_MgpuEnd` no longer defer anything.
- Mixed float32 and float64 inputs now give float64.
- Python `matmul` of float32 arrays returns float32.
- Python raises on errors, including reductions of empty arrays.
