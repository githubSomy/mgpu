"""mgpu 0.2.0 Python wrapper. Needs NumPy and the mgpu shared library next to this file."""
import contextlib
import ctypes
import os
import platform
import time
import shutil
import types
from pathlib import Path
import numpy as np


def _find_native_lib(custom_path: str | None = None) -> str:
    if custom_path:
        return custom_path

    env_path = os.environ.get("MGPU_LIB_PATH")
    if env_path and Path(env_path).exists():
        return env_path

    lib_name = {
        "Windows": "mgpu.dll",
        "Linux": "libmgpu.so",
        "Darwin": "libmgpu.dylib",
    }.get(platform.system())

    if not lib_name:
        raise RuntimeError(f"Unsupported OS: {platform.system()}")

    here = Path(__file__).resolve().parent
    cwd = Path.cwd()
    search_paths = [
        here / lib_name,
        here / "dist" / lib_name,
        here.parent / "dist" / lib_name,
        here / "bin" / lib_name,
        cwd / lib_name,
        cwd / "dist" / lib_name,
        Path.home() / ".mgpu" / "bin" / lib_name,
    ]

    for path in search_paths:
        if path.exists():
            return str(path)

    on_path = shutil.which(lib_name)
    if on_path:
        return on_path

    raise FileNotFoundError(
        f"Could not find '{lib_name}'. Searched: {[str(p) for p in search_paths]}. "
        f"Run 'python build.py' or set MGPU_LIB_PATH."
    )


class Expr:
    """A traced GPU expression. Lambdas are called once with these to record the maths."""

    __array_priority__ = 1000

    def __init__(self, op, *kids, data=None):
        self.op, self.kids, self.data = op, kids, data

    @staticmethod
    def wrap(v):
        if isinstance(v, Expr):
            return v
        if isinstance(v, (int, float, np.integer, np.floating)):
            return Expr("PUSH_CONST", data=float(v))
        raise TypeError(f"Unsupported value in GPU expression: {type(v).__name__}")

    def __bool__(self):
        raise TypeError("'if', 'and', 'or' cannot be traced; use where(), & and |")

    def __getitem__(self, offset):
        """x[-1], x[0, 1]: neighbour relative to the current element (last axis last)."""
        if self.op != "VAR":
            raise TypeError("Only input arrays support neighbour access")
        offset = offset if isinstance(offset, tuple) else (offset,)
        if len(offset) > 4 or not all(isinstance(o, (int, np.integer)) for o in offset):
            raise TypeError("Neighbour offsets must be 1 to 4 integers")
        return Expr("NEIGHBOR", data=(self.data, (0,) * (4 - len(offset)) + tuple(int(o) for o in offset)))

    def __lt__(self, o): return Expr("LT", self, Expr.wrap(o))
    def __le__(self, o): return Expr("LE", self, Expr.wrap(o))
    def __gt__(self, o): return Expr("GT", self, Expr.wrap(o))
    def __ge__(self, o): return Expr("GE", self, Expr.wrap(o))
    def __eq__(self, o): return Expr("EQ", self, Expr.wrap(o))
    def __ne__(self, o): return Expr("NE", self, Expr.wrap(o))
    def __and__(self, o): return Expr("MUL", self != 0, Expr.wrap(o) != 0)
    def __or__(self, o): return Expr("MAX", self != 0, Expr.wrap(o) != 0)
    __hash__ = None

    def __neg__(self): return Expr("NEG", self)
    def __pos__(self): return self
    def __abs__(self): return Expr("ABS", self)
    def __add__(self, o): return Expr("ADD", self, Expr.wrap(o))
    def __radd__(self, o): return Expr("ADD", Expr.wrap(o), self)
    def __sub__(self, o): return Expr("SUB", self, Expr.wrap(o))
    def __rsub__(self, o): return Expr("SUB", Expr.wrap(o), self)
    def __mul__(self, o): return Expr("MUL", self, Expr.wrap(o))
    def __rmul__(self, o): return Expr("MUL", Expr.wrap(o), self)
    def __truediv__(self, o): return Expr("DIV", self, Expr.wrap(o))
    def __rtruediv__(self, o): return Expr("DIV", Expr.wrap(o), self)
    def __pow__(self, o): return Expr("POW", self, Expr.wrap(o))
    def __rpow__(self, o): return Expr("POW", Expr.wrap(o), self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        names = {"add": "ADD", "subtract": "SUB", "multiply": "MUL", "divide": "DIV", "power": "POW",
                 "minimum": "MIN", "maximum": "MAX", "negative": "NEG", "absolute": "ABS", "fabs": "ABS",
                 "sin": "SIN", "cos": "COS", "tanh": "TANH", "sqrt": "SQRT", "exp": "EXP", "log": "LOG",
                 "floor": "FLOOR", "ceil": "CEIL", "arctan": "ATAN", "less": "LT", "less_equal": "LE",
                 "greater": "GT", "greater_equal": "GE", "equal": "EQ", "not_equal": "NE"}
        if method != "__call__" or kwargs or ufunc.__name__ not in names:
            raise TypeError(f"Unsupported NumPy function on GPU: {ufunc.__name__}")
        return Expr(names[ufunc.__name__], *map(Expr.wrap, inputs))


def _unary(name):
    return lambda a: Expr(name, Expr.wrap(a))


def _fold(name):
    def fn(first, second, *rest):
        out = Expr(name, Expr.wrap(first), Expr.wrap(second))
        for r in rest:
            out = Expr(name, out, Expr.wrap(r))
        return out
    return fn


_FUNCS = {n: _unary(n.upper()) for n in ("sin", "cos", "tanh", "sqrt", "abs", "exp", "log", "floor", "ceil", "atan")}
_FUNCS.update(min=_fold("MIN"), max=_fold("MAX"), pow=_fold("POW"),
              coord=lambda axis: Expr("COORD", data=int(axis) + 0))
_FUNCS["where"] = lambda c, a, b: Expr("WHERE", Expr.wrap(c), Expr.wrap(a), Expr.wrap(b))
_STATUS = {-5: "invalid or freed buffer", -6: "device error (for float64, check the GPU supports it)", -7: "out of memory or buffer slots",
           -1: "invalid arguments", -2: "empty array", -3: "expression needs more than 16 stack slots",
           -4: "malformed program (e.g. y used without a second input)"}


class Buffer:
    """An array that stays on the device until free() (or garbage collection)."""

    def __init__(self, gpu, shape, dtype):
        self.gpu, self.shape, self.dtype = gpu, tuple(shape), np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise TypeError("Buffers hold float32 or float64")
        self.size = int(np.prod(self.shape))
        self.handle = gpu.lib.mi_MgpuAlloc(self.size, self.dtype.itemsize)
        if self.handle < 0:
            code, self.handle = self.handle, 0
            gpu._status(code)

    def write(self, arr):
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        if arr.shape != self.shape:
            raise ValueError(f"Shape mismatch: {arr.shape} vs {self.shape}")
        self.gpu._status(self.gpu.lib.mi_MgpuWrite(self.handle, arr.ctypes.data))
        return self

    def read(self) -> np.ndarray:
        out = np.empty(self.shape, self.dtype)
        self.gpu._status(self.gpu.lib.mi_MgpuRead(self.handle, out.ctypes.data))
        return out

    def free(self):
        if self.handle:
            self.gpu.lib.mi_MgpuFree(self.handle)
            self.handle = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.free()

    def __del__(self):
        self.free()


class Mgpu:
    OPS = {
        "PUSH_X": 1, "PUSH_CONST": 2,
        "ADD": 3, "SUB": 4, "MUL": 5, "DIV": 6,
        "SIN": 7, "COS": 8, "TANH": 9, "SQRT": 10, "ABS": 11, "POW": 12,
        "PUSH_Y": 13, "EXP": 14, "LOG": 15, "MIN": 16, "MAX": 17, "NEG": 18,
        "FLOOR": 19, "CEIL": 20, "ATAN": 21, "NEIGHBOR": 22, "COORD": 23,
        "LT": 24, "LE": 25, "GT": 26, "GE": 27, "EQ": 28, "NE": 29, "WHERE": 30, "VAR": 31
    }

    def __init__(self, dll_path: str | None = None, allow_integrated: bool = True, verbose: bool = False):
        if allow_integrated:
            os.environ.setdefault("MIRAI_GPU", "any")
        if verbose:
            os.environ["MIRAI_GPU_VERBOSE"] = "1"
        self.lib = ctypes.CDLL(_find_native_lib(dll_path))
        self._bind()
        self.last_steps = 0
        self._engine = {"dispatches": 0, "elements": 0, "last": None}

    def _bind(self):
        L = self.lib
        L.mi_MgpuInit.restype = ctypes.c_int32
        L.mi_MgpuWarmup.restype = ctypes.c_int64
        L.mi_MgpuFinish.restype = None
        L.mi_MgpuBegin.restype = ctypes.c_int32
        L.mi_MgpuEnd.restype = ctypes.c_int32
        L.mi_MgpuResetStats.restype = None

        L.mi_MgpuSaxpyF32.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
        L.mi_MgpuSaxpyF32.restype = ctypes.c_int64
        L.mi_MgpuSaxpyF64.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        L.mi_MgpuSaxpyF64.restype = ctypes.c_int64

        for fn in ["mi_MgpuNormalizeF32", "mi_MgpuNormalizeF64"]:
            getattr(L, fn).argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            getattr(L, fn).restype = ctypes.c_int64

        i32, i64, ptr, f64 = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p, ctypes.c_double
        L.mi_MgpuAlloc.argtypes, L.mi_MgpuAlloc.restype = [i64, i32], i64
        L.mi_MgpuFree.argtypes, L.mi_MgpuFree.restype = [i64], i32
        L.mi_MgpuWrite.argtypes, L.mi_MgpuWrite.restype = [i64, ptr], i32
        L.mi_MgpuRead.argtypes, L.mi_MgpuRead.restype = [i64, ptr], i32
        L.mi_MgpuDeviceName.restype = ctypes.c_char_p
        L.mi_MgpuIterate.argtypes = [ptr, i32, ptr, i32, ptr, ptr, ptr, i32, ptr, i32, ptr, i32, ptr, i32, i32, f64, i32]
        L.mi_MgpuIterate.restype = i32
        L.mi_MgpuBufReduce.argtypes, L.mi_MgpuBufReduce.restype = [i64, i64, i32, ptr], i32
        for fn in ["mi_MgpuRunF32", "mi_MgpuRunF64"]:
            getattr(L, fn).argtypes = [i64, i64, i64, i64, i64, i64, i64, i32, i64, i32, i64, i32, i64, i32, i32]
            getattr(L, fn).restype = i32
        L.mi_MgpuMatMulF32.argtypes = [i64, i64, i64, i32, i32, i32]
        L.mi_MgpuMatMulF32.restype = i64

        for fn in ["mi_MgpuExecVmF32", "mi_MgpuExecVmF64"]:
            getattr(L, fn).argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
                ctypes.c_int64, ctypes.c_int32
            ]
            getattr(L, fn).restype = ctypes.c_int64

        for fn in ["mi_MgpuZipVmF32", "mi_MgpuZipVmF64"]:
            getattr(L, fn).argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
                ctypes.c_int64, ctypes.c_int32
            ]
            getattr(L, fn).restype = ctypes.c_int64

        for fn in ["mi_MgpuDotF32", "mi_MgpuDotF64"]:
            getattr(L, fn).argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            getattr(L, fn).restype = ctypes.c_double

        L.mi_MgpuReduceF64.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int32]
        L.mi_MgpuReduceF64.restype = ctypes.c_double

        L.mi_MgpuMatMulF64.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
        ]
        L.mi_MgpuMatMulF64.restype = ctypes.c_int64

        for fn in [
            "mi_MgpuHasGpu", "mi_MgpuIsInitialized", "mi_MgpuIsWarmedUp",
            "mi_MgpuBatchDepth", "mi_MgpuLastStatus", "mi_MgpuLastKernelId"
        ]:
            getattr(L, fn).restype = ctypes.c_int32

        for fn in [
            "mi_MgpuLastElapsedNs", "mi_MgpuLastCopyNs", "mi_MgpuLastKernelNs",
            "mi_MgpuTotalDispatches", "mi_MgpuTotalElements",
            "mi_MgpuTotalCopyNs", "mi_MgpuTotalKernelNs"
        ]:
            getattr(L, fn).restype = ctypes.c_int64

    # --- Lifecycle & Batch Controls ---
    def init(self) -> bool:
        return bool(self.lib.mi_MgpuInit())

    def warmup(self) -> float:
        return round(self.lib.mi_MgpuWarmup() / 1e6, 3)

    def finish(self):
        self.lib.mi_MgpuFinish()

    def reset_stats(self):
        self.lib.mi_MgpuResetStats()
        self._engine = {"dispatches": 0, "elements": 0, "last": None}

    @contextlib.contextmanager
    def batch(self):
        self.lib.mi_MgpuBegin()
        try:
            yield self
        finally:
            self.lib.mi_MgpuEnd()

    def stats(self) -> dict:
        L = self.lib
        result = {
            "gpu_active": bool(L.mi_MgpuHasGpu()),
            "initialized": bool(L.mi_MgpuIsInitialized()),
            "warmed_up": bool(L.mi_MgpuIsWarmedUp()),
            "batch_depth": L.mi_MgpuBatchDepth(),
            "status": L.mi_MgpuLastStatus(),
            "kernel_id": L.mi_MgpuLastKernelId(),
            "dispatches": L.mi_MgpuTotalDispatches(),
            "elements": L.mi_MgpuTotalElements(),
            "last_total_ms": round(L.mi_MgpuLastElapsedNs() / 1e6, 3),
            "last_copy_ms": round(L.mi_MgpuLastCopyNs() / 1e6, 3),
            "last_gpu_ms": round(L.mi_MgpuLastKernelNs() / 1e6, 3),
        }
        e = self._engine
        result["dispatches"] += e["dispatches"]
        result["elements"] += e["elements"]
        if e["last"]:  # the most recent operation ran in the engine
            total, copy = e["last"]
            result.update(status=0, last_total_ms=round(total * 1e3, 3), last_copy_ms=round(copy * 1e3, 3),
                          last_gpu_ms=round((total - copy) * 1e3, 3))
        return result

    # --- Compute Methods (Auto-dispatches F32 vs F64 by array dtype) ---
    # --- Compute Methods (F32 only if every input is float32 or one is and none is float64) ---
    def _check(self):
        self._engine["last"] = None
        code = self.lib.mi_MgpuLastStatus()
        if code:
            raise RuntimeError(f"mgpu: {_STATUS.get(code, code)}")

    @staticmethod
    def _dtype(*arrays):
        kinds = {np.asarray(a).dtype for a in arrays}
        f32 = any(k == np.float32 for k in kinds) and not any(k == np.float64 for k in kinds)
        return np.float32 if f32 else np.float64

    @staticmethod
    def _pair(a, b):
        dt = Mgpu._dtype(a, b)
        a, b = np.ascontiguousarray(a, dtype=dt), np.ascontiguousarray(b, dtype=dt)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        return a, b, dt == np.float32

    def saxpy(self, x, y, alpha: float) -> np.ndarray:
        """alpha*x + y. Updates y in place when it is already contiguous with the result dtype."""
        x, y, f32 = self._pair(x, y)
        fn = self.lib.mi_MgpuSaxpyF32 if f32 else self.lib.mi_MgpuSaxpyF64
        fn(x.ctypes.data, y.ctypes.data, x.size, alpha)
        self._check()
        return y

    def normalize(self, arr) -> np.ndarray:
        arr = np.ascontiguousarray(arr, dtype=self._dtype(arr))
        out = np.empty_like(arr)
        fn = self.lib.mi_MgpuNormalizeF32 if arr.dtype == np.float32 else self.lib.mi_MgpuNormalizeF64
        fn(arr.ctypes.data, out.ctypes.data, arr.size)
        self._check()
        return out

    def map(self, arr, fn):
        return self.iterate(arr, fn)

    def zip_with(self, a, b, fn):
        return self.iterate(a, fn, y=b)

    def stencil(self, arr, fn, steps: int = 1, boundary: str = "clamp", **kw):
        """Neighbour access, e.g. lambda u: u + 0.1*(u[-1,0]+u[1,0]+u[0,-1]+u[0,1]-4*u)"""
        return self.iterate(arr, fn, steps=steps, boundary=boundary, **kw)

    def alloc(self, shape, dtype=np.float32) -> Buffer:
        return Buffer(self, (shape,) if isinstance(shape, int) else shape, dtype)

    def upload(self, arr) -> Buffer:
        arr = np.asarray(arr)
        return Buffer(self, arr.shape, self._dtype(arr)).write(arr)

    @property
    def device(self) -> str:
        return self.lib.mi_MgpuDeviceName().decode()

    def _status(self, code):
        if code < 0:
            raise RuntimeError(f"mgpu: {_STATUS.get(code, code)}")

    def iterate(self, state, stages, steps: int = 1, y=None, boundary: str = "clamp",
                tol: float | None = None, check_every: int = 10):
        """Run one function, or a list of stages, `steps` times on the device.

        state    one array or Buffer, or a tuple of them (several fields). With a
                 tuple, each stage returns a tuple of new values (None = unchanged).
        y        read-only input or tuple of inputs, passed after the states.
        tol      stop early once no value changes by more than tol in a step,
                 tested every `check_every` steps. self.last_steps says how many ran.
        Buffers are updated in place and returned; arrays give new arrays."""
        multi = isinstance(state, tuple)
        states = list(state) if multi else [state]
        inputs = [] if y is None else list(y) if isinstance(y, tuple) else [y]
        stages = list(stages) if isinstance(stages, (list, tuple)) else [stages]
        modes = {"clamp": 0, "wrap": 1, "zero": 2}
        if boundary not in modes:
            raise ValueError("boundary must be 'clamp', 'wrap' or 'zero'")
        if not states or not stages or steps < 0 or check_every < 1 or (tol is not None and not tol >= 0):
            raise ValueError("Need states, stages, steps >= 0, check_every >= 1 and tol >= 0")
        everything = states + inputs
        resident = any(isinstance(a, Buffer) for a in states)
        if resident and not all(isinstance(a, Buffer) for a in states):
            raise TypeError("States must be all Buffers or all arrays")
        everything = [a if isinstance(a, Buffer) else np.asarray(a) for a in everything]
        shape = everything[0].shape
        if any(a.shape != shape for a in everything):
            raise ValueError(f"Shape mismatch: {[a.shape for a in everything]}")
        if resident:
            dt = everything[0].dtype
            if any(a.dtype != dt for a in everything if isinstance(a, Buffer)):
                raise TypeError("Buffers must share one dtype")
        else:
            dt = self._dtype(*[a for a in everything if not isinstance(a, Buffer)])
        self.last_steps = 0
        if int(np.prod(shape)) == 0:
            out = [np.asarray(a, dtype=dt).copy() for a in states]
            return tuple(out) if multi else out[0]

        ndim = len(shape)
        ops, args, lens, consts, offsets = [], [], [], [], []
        for fn in stages:
            results = self._trace(fn, len(states), len(everything))
            results = list(results) if isinstance(results, tuple) else [results]
            if len(results) != len(states):
                raise ValueError(f"A stage must return {len(states)} value(s), got {len(results)}")
            for r in results:
                start = len(ops)
                if r is not None:
                    self._emit(Expr.wrap(r), ndim, ops, args, consts, offsets)
                lens.append(len(ops) - start)

        dims = [1] * (4 - ndim) + list(shape) if ndim <= 4 else [1, 1, 1, int(np.prod(shape))]
        temps = []

        def buf(a):
            if isinstance(a, Buffer):
                return a
            temps.append(Buffer(self, shape, dt))
            return temps[-1].write(a)

        t0 = time.perf_counter()
        try:
            bufs = [buf(a) for a in everything]
            t1 = time.perf_counter()
            n = len(states)
            handles = np.array([b.handle for b in bufs], dtype=np.int64)
            arrays = [np.array(v, dtype=np.int32) for v in (ops or [0], args or [0], lens)]
            consts_a = np.array(consts or [0.0], dtype=np.float64)
            offs_a = np.array(offsets or [(0, 0, 0, 0, 0)], dtype=np.int32)
            dims_a = np.array(dims, dtype=np.int64)
            code = self.lib.mi_MgpuIterate(
                handles[:n].ctypes.data, n, handles[n:].ctypes.data, len(inputs),
                arrays[0].ctypes.data, arrays[1].ctypes.data, arrays[2].ctypes.data, len(stages),
                consts_a.ctypes.data, len(consts), offs_a.ctypes.data, len(offsets),
                dims_a.ctypes.data, modes[boundary], steps, -1.0 if tol is None else tol, check_every)
            self._status(code)
            self.last_steps = code
            t2 = time.perf_counter()
            out = bufs[:n] if resident else [b.read() for b in bufs[:n]]
            t3 = time.perf_counter()
            self._engine["dispatches"] += 1
            self._engine["elements"] += int(np.prod(shape))
            self._engine["last"] = (t3 - t0, (t1 - t0) + (t3 - t2))
        finally:
            for t in temps:
                t.free()
        return tuple(out) if multi else out[0]

    def sum(self, arr) -> float:
        return self._reduce(1, arr)

    def min(self, arr) -> float:
        return self._reduce(2, arr)

    def max(self, arr) -> float:
        return self._reduce(3, arr)

    def dot(self, a, b) -> float:
        return self._reduce(4, a, b)

    def _reduce(self, mode, a, b=None) -> float:
        items = [a] if b is None else [a, b]
        items = [i if isinstance(i, Buffer) else np.asarray(i) for i in items]
        if any(i.shape != items[0].shape for i in items):
            raise ValueError("Shape mismatch")
        buffers = [i.dtype for i in items if isinstance(i, Buffer)]
        dt = buffers[0] if buffers else self._dtype(*items)
        temps = []
        t0 = time.perf_counter()
        try:
            handles = []
            for i in items:
                if not isinstance(i, Buffer):
                    temps.append(Buffer(self, i.shape, dt))
                    i = temps[-1].write(i)
                handles.append(i.handle)
            out = ctypes.c_double()
            self._status(self.lib.mi_MgpuBufReduce(handles[0], handles[-1], mode, ctypes.byref(out)))
            self._engine["dispatches"] += 1
            self._engine["elements"] += items[0].size
            self._engine["last"] = (time.perf_counter() - t0, 0.0)
            return out.value
        finally:
            for t in temps:
                t.free()

    def matmul(self, a, b) -> np.ndarray:
        dt = self._dtype(a, b)
        a, b = np.ascontiguousarray(a, dtype=dt), np.ascontiguousarray(b, dtype=dt)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"matmul shapes do not align: {a.shape} and {b.shape}")
        n, m = a.shape
        p = b.shape[1]
        out = np.empty((n, p), dtype=dt)
        fn = self.lib.mi_MgpuMatMulF32 if dt == np.float32 else self.lib.mi_MgpuMatMulF64
        fn(a.ctypes.data, b.ctypes.data, out.ctypes.data, n, m, p)
        self._check()
        return out

    # --- Expression compiler ---
    def _trace(self, fn, nstate, nvars):
        if isinstance(fn, str):
            fn = eval(f"lambda x, y=None: ({fn})", {})
        if not isinstance(fn, types.FunctionType):
            raise TypeError("Expected a lambda, a plain function or an expression string")
        traced = types.FunctionType(fn.__code__, {**fn.__globals__, **_FUNCS}, fn.__name__,
                                    fn.__defaults__, fn.__closure__)
        nargs = fn.__code__.co_argcount
        if nargs > nvars and not fn.__defaults__:
            raise ValueError(f"Function takes {nargs} arguments but only {nvars} inputs were given")
        return traced(*[Expr("VAR", data=i) for i in range(min(nargs, nvars))])

    def _emit(self, node, ndim, ops, args, consts, offsets):
        arg = 0
        for kid in node.kids:
            self._emit(kid, ndim, ops, args, consts, offsets)
        if node.op == "VAR":
            arg = node.data
        elif node.op == "PUSH_CONST":
            arg = len(consts)
            consts.append(node.data)
        elif node.op == "NEIGHBOR":
            var, off = node.data
            if ndim > 4 or any(off[:4 - ndim]):
                raise ValueError(f"Neighbour offset has more axes than the {ndim}-D array")
            arg = len(offsets)
            offsets.append((var, *off))
        elif node.op == "COORD":
            if not 0 <= node.data < ndim <= 4:
                raise ValueError(f"coord({node.data}) is invalid for a {ndim}-D array")
            arg = 4 - ndim + node.data
        ops.append(self.OPS[node.op])
        args.append(arg)
