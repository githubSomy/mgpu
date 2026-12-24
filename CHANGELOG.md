# Changelog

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
