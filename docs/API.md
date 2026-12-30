# mgpu 0.3.0: Python API

```python
from mgpu import Mgpu
gpu = Mgpu()
```

Values are float32 or float64. float32 is used when the inputs are float32 or 8/16-bit integers; otherwise float64. There are no integer arrays yet.

## GPU arrays

`gpu.array(data)` uploads a NumPy array. Element-wise maths is lazy: it runs when you ask for values (`numpy()`, a reduction, `@`, `.T`, slicing or `eval()`).

| Feature | Use |
| :--- | :--- |
| Operators | `+ - * / **`, `-a`, `abs(a)`, comparisons, `& \| ~` |
| NumPy functions | `np.sin cos tanh sqrt exp log floor ceil arctan minimum maximum` |
| Condition | `gpu.where(cond, a, b)`, `a.clip(lo, hi)` |
| Indexing | integers, slices, `...`, `None`, masks, index lists (read and write) |
| Shape | `.shape .ndim .size .dtype .T`, `reshape`, `ravel`, `flip`, `copy`, `astype` |
| Reductions | `sum min max mean var std argmin argmax cumsum any all` (with `axis`) |
| Other | `@`, `sorted()`, `item()`, `numpy()` |

Differences from NumPy:

- Operands must have the same shape or be a single number (no broadcasting between GPU arrays).
- Slices are copies, not views.
- There is no `keepdims` or `out=`. `a[0][1] = 2` changes a temporary copy; write `a[0, 1] = 2`.
- Index positions for masks and lists are computed on the CPU.
- A selection with no elements comes back as an empty NumPy array.

## Creating and reshaping

| Function | Result |
| :--- | :--- |
| `zeros(shape)`, `ones(shape)`, `full(shape, value)` | filled array |
| `arange(start, stop, step)`, `linspace(start, stop, num)`, `eye(n, m)` | like NumPy |
| `random(shape, seed=0, device=False)` | uniform `[0, 1)`, repeatable |
| `concatenate(arrays, axis)`, `stack(arrays, axis)` | joined GPU array |
| `roll(a, shift, axis)`, `pad(a, width, value)`, `diff(a, axis)` | GPU array |
| `diag(a)`, `trace(a)`, `count_nonzero(a, axis)` | diagonal, its sum, a count |

## Array operations

These accept NumPy arrays. Most also accept buffers and then keep results on the device.

| Function | Notes |
| :--- | :--- |
| `sum min max mean var std(a, axis=None)`, `argmin argmax(a, axis)` | |
| `dot(a, b)`, `norm(a)`, `outer(u, v)` | |
| `cumsum(a, axis)`, `sort(v)` | sort is 1-D, no NaNs; a buffer is sorted in place |
| `histogram(a, bins, range)` | returns counts and edges |
| `take(table, index)` | indices are clamped to the table |
| `matmul(a, b)` | vectors, matrices and stacks |
| `transpose(a, axes)`, `tensordot(a, b, axes)` | up to 8 dimensions |
| `fft(a)`, `ifft(a)` | last axis, length must be a power of two |
| `convolve(a, kernel, boundary)` | 1-D to 4-D, odd kernel sides |
| `saxpy(x, y, alpha)`, `normalize(a)` | |

## Linear equations

| Function | Notes |
| :--- | :--- |
| `solve(a, b)` | like `np.linalg.solve`; `b` is a vector or matrix |
| `inv(a)`, `det(a)` | `solve` and `inv` raise `np.linalg.LinAlgError` for singular matrices |

Uses Gauss-Jordan elimination with partial pivoting. It reads one column back per step, so for small matrices NumPy is faster.

## Memory

Freed device buffers (up to 256 MB) are reused. `release_cache()` returns them to the driver.

## Expressions and stencils

`map(a, f)`, `zip_with(a, b, f)`, `stencil(a, f, steps, boundary)` and `iterate(state, stages, steps, y, boundary, tol, check_every)` compile `f` into a kernel.

Inside `f`: operators, comparisons, `& |`, `%`, `where clip min max abs pow sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh sigmoid relu sign floor ceil coord(axis)`, and neighbours such as `a[-1]` or `a[0, 1]`. Python `if`, `and`, `or` cannot be used.

`boundary` is `clamp`, `wrap` or `zero`. With `tol`, the run stops once no value changes by more than `tol`; `gpu.last_steps` says how many steps ran.

## Buffers

`upload(a)` and `alloc(shape, dtype)` return buffers with `read()`, `write(a)` and `free()`; they work in `with` blocks. GPU arrays manage buffers for you.

## Status and timing

`gpu.device` names the device, `gpu.stats()` returns counters and timings, `gpu.reset_stats()` clears them. Errors raise `RuntimeError`, `ValueError`, `TypeError` or `IndexError`.
