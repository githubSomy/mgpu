"""mgpu 0.3.0 Python wrapper. Needs NumPy and the mgpu shared library next to this file."""
import contextlib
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
        if len(offset) > 8 or not all(isinstance(o, (int, np.integer)) for o in offset):
            raise TypeError("Neighbour offsets must be 1 to 8 integers")
        return Expr("NEIGHBOR", data=(self.data, (0,) * (8 - len(offset)) + tuple(int(o) for o in offset)))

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
    def __mod__(self, o): return _mod(self, o)
    def __rmod__(self, o): return _mod(o, self)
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
def _mod(a, b):
    a, b = Expr.wrap(a), Expr.wrap(b)
    return a - _FUNCS["floor"](a / b) * b


def _math_functions():
    f, w = _FUNCS, Expr.wrap
    def atan2(y, x):
        y, x = w(y), w(x)
        turn = f["where"](y >= 0, np.pi, -np.pi)
        side = f["where"](y > 0, np.pi / 2, f["where"](y < 0, -np.pi / 2, 0.0))
        return f["where"](x > 0, f["atan"](y / x), f["where"](x < 0, f["atan"](y / x) + turn, side))
    asin = lambda a: f["atan"](w(a) / f["sqrt"](1 - w(a) * w(a)))
    f.update(
        tan=lambda a: f["sin"](a) / f["cos"](a),
        asin=asin, acos=lambda a: np.pi / 2 - asin(a), atan2=atan2,
        sinh=lambda a: (f["exp"](a) - f["exp"](-w(a))) / 2,
        cosh=lambda a: (f["exp"](a) + f["exp"](-w(a))) / 2,
        log2=lambda a: f["log"](a) / np.log(2.0), log10=lambda a: f["log"](a) / np.log(10.0),
        sigmoid=lambda a: 1 / (1 + f["exp"](-w(a))),
        relu=lambda a: f["max"](a, 0.0),
        sign=lambda a: f["where"](w(a) > 0, 1.0, f["where"](w(a) < 0, -1.0, 0.0)),
        clip=lambda a, lo, hi: f["min"](f["max"](a, lo), hi),
        mod=_mod,
    )


_math_functions()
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


class _Traced:
    """An already-built stage for iterate()."""

    def __init__(self, expr):
        self.expr = expr


class Array:
    """A lazy device array. Element-wise maths builds one expression; it runs as a single
    kernel when the values are needed (numpy(), a reduction, @, T, or eval()).
    Operands must have the same shape or be scalars."""

    __array_priority__ = 2000
    __hash__ = None
    _MAX_INPUTS, _MAX_NODES = 14, 600

    boolean = False  # True for comparison results, so they can be used as masks

    def __init__(self, gpu, expr, shape, dtype, leaves, nodes):
        self.gpu, self._expr, self.shape, self.dtype = gpu, expr, shape, dtype
        self._leaves, self._nodes = leaves, nodes  # leaves: {id(Buffer): Buffer}

    @classmethod
    def _leaf(cls, gpu, buf):
        return cls(gpu, Expr("VAR", data=buf), buf.shape, buf.dtype, {id(buf): buf}, 1)

    @classmethod
    def _op(cls, gpu, name, *values):
        values = [gpu.array(v) if not isinstance(v, Array) and np.ndim(v) else v for v in values]
        arrays = [v for v in values if isinstance(v, Array)]
        if not arrays:
            raise TypeError("At least one operand must be an array")
        shape = arrays[0].shape
        if any(a.shape != shape for a in arrays):
            raise ValueError(f"Shape mismatch: {[a.shape for a in arrays]}")
        dtype = np.float64 if any(a.dtype == np.float64 for a in arrays) else np.float32
        dtype = np.dtype(dtype)
        for a in arrays:
            if a.dtype != dtype:  # widen f32 to f64 on the host
                wide = gpu.upload(a.numpy().astype(dtype))
                values = [cls._leaf(gpu, wide) if v is a else v for v in values]
        arrays = [v for v in values if isinstance(v, Array)]
        leaves = {}
        for a in arrays:
            leaves.update(a._leaves)
        nodes = 1 + sum(a._nodes for a in arrays)
        if len(leaves) > cls._MAX_INPUTS or nodes > cls._MAX_NODES:
            # too big to fuse: run what we have and start again from the results
            for a in arrays:
                a.eval()
            leaves = {}
            for a in arrays:
                leaves.update(a._leaves)
            nodes = 1 + len(arrays)
        kids = [v._expr if isinstance(v, Array) else Expr.wrap(v) for v in values]
        out = cls(gpu, Expr(name, *kids), shape, dtype, leaves, nodes)
        out.boolean = name in ("LT", "LE", "GT", "GE", "EQ", "NE")
        return out

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def ndim(self):
        return len(self.shape)

    def eval(self):
        """Run the pending expression (if any) and return self."""
        if self._expr.op == "VAR":
            return self
        buffers = list(self._leaves.values())
        index = {id(b): i + 1 for i, b in enumerate(buffers)}  # input 0 is the output

        def number(node):
            if node.op == "VAR":
                return Expr("VAR", data=index[id(node.data)])
            if node.op == "NEIGHBOR":
                raise TypeError("Neighbour access is only available in stencil()")
            return Expr(node.op, *map(number, node.kids), data=node.data)

        out = self.gpu.alloc(self.shape, self.dtype)
        self.gpu.iterate(out, _Traced(number(self._expr)), y=tuple(buffers))
        self._expr, self._leaves, self._nodes = Expr("VAR", data=out), {id(out): out}, 1
        return self

    @property
    def buffer(self):
        return self.eval()._expr.data

    def numpy(self) -> np.ndarray:
        return self.buffer.read()

    def __array__(self, dtype=None, copy=None):
        out = self.numpy()
        return out if dtype is None else out.astype(dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        names = {"add": "ADD", "subtract": "SUB", "multiply": "MUL", "divide": "DIV", "power": "POW",
                 "minimum": "MIN", "maximum": "MAX", "negative": "NEG", "absolute": "ABS", "fabs": "ABS",
                 "sin": "SIN", "cos": "COS", "tanh": "TANH", "sqrt": "SQRT", "exp": "EXP", "log": "LOG",
                 "floor": "FLOOR", "ceil": "CEIL", "arctan": "ATAN", "less": "LT", "less_equal": "LE",
                 "greater": "GT", "greater_equal": "GE", "equal": "EQ", "not_equal": "NE"}
        if method == "__call__" and not kwargs:
            if ufunc.__name__ in names:
                return Array._op(self.gpu, names[ufunc.__name__], *inputs)
            if ufunc.__name__ == "matmul":
                return self.gpu.array(inputs[0]).__matmul__(inputs[1])
        raise TypeError(f"Unsupported NumPy function on a GPU array: {ufunc.__name__}")

    def __bool__(self):
        raise TypeError("A GPU array has no single truth value; use where() or max()")

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f"Array(shape={self.shape}, dtype={self.dtype})"

    # slicing, assignment, shape
    def _region(self, key):
        """(count, stride, offset, result shape) for ints, slices and ... ."""
        key = key if isinstance(key, tuple) else (key,)
        dots = [i for i, k in enumerate(key) if k is Ellipsis]
        if len(dots) > 1 or len(key) - len(dots) > self.ndim:
            raise IndexError("Too many indices")
        if dots:
            i = dots[0]
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1:]
        key += (slice(None),) * (self.ndim - len(key))
        count, stride, shape, offset, step = [], [], [], 0, self.size
        for k, length in zip(key, self.shape):
            step //= max(length, 1)
            if isinstance(k, slice):
                start, stop, jump = k.indices(length)
                n = len(range(start, stop, jump))
                shape.append(n)
            elif isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
                if not -length <= k < length:
                    raise IndexError(f"Index {k} is out of range for length {length}")
                start, jump, n = k % length, 1, 1
            else:
                raise IndexError("Only integers, slices and ... are supported (no masks or index lists)")
            count.append(n)
            stride.append(step * jump)
            offset += start * step
        return np.array(count, np.int64), np.array(stride, np.int64), offset, tuple(shape)

    def _strided(self, src, dst, count, stride, offset, scatter):
        self.gpu._status(self.gpu.lib.mi_MgpuStrided(
            src.handle, dst.handle, len(count), count.ctypes.data, stride.ctypes.data, offset, scatter))

    # masks and index lists: NumPy works out which elements, the device moves them
    def _positions(self, key):
        """Flat element positions for any NumPy index, or None for a basic one."""
        def host(k):
            if isinstance(k, Array):
                values = k.numpy()
                if k.boolean:
                    return values != 0
                if not np.array_equal(values, np.trunc(values)):
                    raise IndexError("Index arrays must hold whole numbers")
                return values.astype(np.int64)
            return np.asarray(k) if isinstance(k, (list, np.ndarray)) else k

        parts = [host(k) for k in (key if isinstance(key, tuple) else (key,))]
        if not any(k is None or isinstance(k, (np.ndarray, bool, np.bool_)) for k in parts):
            return None
        parts = [k.astype(np.int64) if isinstance(k, np.ndarray) and k.size == 0 and k.dtype != bool else k
                 for k in parts]
        return np.asarray(np.arange(self.size, dtype=np.int64).reshape(self.shape)[tuple(parts)])

    def _gather(self, src, dst, positions, scatter):
        positions = np.ascontiguousarray(positions, np.int64)
        self.gpu._status(self.gpu.lib.mi_MgpuGather(
            src.handle, dst.handle, positions.ctypes.data, positions.size, scatter))

    def __getitem__(self, key):
        positions = self._positions(key)
        if positions is not None:
            if positions.size == 0:
                return np.empty(positions.shape, self.dtype)  # a device array cannot be empty
            out = self.gpu.alloc(positions.shape or (1,), self.dtype)
            self._gather(self.buffer, out, positions.reshape(-1), 0)
            return Array._leaf(self.gpu, out)
        count, stride, offset, shape = self._region(key)
        if 0 in shape:
            raise IndexError("Empty selections are not supported")
        out = self.gpu.alloc(shape or (1,), self.dtype)
        self._strided(self.buffer, out, count, stride, offset, 0)
        return Array._leaf(self.gpu, out) if shape else float(out.read()[0])

    def __setitem__(self, key, value):
        positions = self._positions(key)
        if positions is not None:
            flat = positions.reshape(-1)
            data = np.broadcast_to(np.asarray(value, self.dtype), positions.shape).reshape(-1)
            if not flat.size:
                return
            # a repeated index takes the last value, as in NumPy
            _, first = np.unique(flat[::-1], return_index=True)
            keep = flat.size - 1 - first
            out = self.copy().buffer
            with self.gpu.upload(np.ascontiguousarray(data[keep])) as part:
                self._gather(part, out, flat[keep], 1)
            self._expr, self._leaves, self._nodes = Expr("VAR", data=out), {id(out): out}, 1
            return
        count, stride, offset, shape = self._region(key)
        if 0 in shape:
            return
        data = np.ascontiguousarray(np.broadcast_to(np.asarray(value, self.dtype), shape or (1,)))
        # copy first: pending expressions may still refer to the old contents
        out = self.copy().buffer
        with self.gpu.upload(data) as part:
            self._strided(part, out, count, stride, offset, 1)
        self._expr, self._leaves, self._nodes = Expr("VAR", data=out), {id(out): out}, 1

    def copy(self):
        return self.reshape(self.shape)

    def reshape(self, *shape):
        shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shape = np.empty(self.shape, np.int8).reshape(shape).shape  # NumPy's rules, including -1
        out = self.gpu.alloc(shape or (1,), self.dtype)
        one = np.array([self.size], np.int64), np.array([1], np.int64)
        self._strided(self.buffer, out, *one, 0, 0)
        return Array._leaf(self.gpu, out)

    def ravel(self):
        return self.reshape(-1)

    def astype(self, dtype):
        return self.gpu.array(self.numpy().astype(dtype))

    def item(self):
        if self.size != 1:
            raise ValueError("Only a one-element array converts to a number")
        return float(self.numpy().reshape(-1)[0])

    __float__ = item

    def clip(self, lo, hi):
        return np.minimum(np.maximum(self, lo), hi)

    def argmax(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("argmax", axis)
    def argmin(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("argmin", axis)

    def cumsum(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("cumsum", axis)

    def sorted(self):
        """A sorted copy (1-D)."""
        copy = self.copy()
        self.gpu.sort(copy.buffer)
        return copy

    def any(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        r = (self != 0).max(axis)
        return r != 0 if isinstance(r, Array) else bool(r)

    def all(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        r = (self != 0).min(axis)
        return r != 0 if isinstance(r, Array) else bool(r)

    def flip(self, axis=None):
        axes = range(self.ndim) if axis is None else [self.gpu._split(self.shape, axis)[0]]
        return self[tuple(slice(None, None, -1) if i in axes else slice(None) for i in range(self.ndim))]

    # reductions (whole array or one axis)
    def _reduce(self, name, axis):
        r = getattr(self.gpu, name)(self.buffer, axis=axis)
        return Array._leaf(self.gpu, r) if isinstance(r, Buffer) else r

    def _plain(self, numpy_args):
        # np.sum(a) and friends pass dtype=None and out=None
        if any(v is not None for v in numpy_args.values()):
            raise TypeError(f"Not supported for GPU arrays: {', '.join(numpy_args)}")

    def sum(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("sum", axis)

    def min(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("min", axis)

    def max(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("max", axis)

    def mean(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("mean", axis)

    def var(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("var", axis)

    def std(self, axis=None, **numpy_args):
        self._plain(numpy_args)
        return self._reduce("std", axis)

    def __matmul__(self, other):
        other = self.gpu.array(other)
        if self.ndim >= 2 and other.ndim >= 2 and self.dtype == other.dtype and self.shape[:-2] == other.shape[:-2]:
            return Array._leaf(self.gpu, self.gpu.matmul(self.buffer, other.buffer))
        out = self.gpu.matmul(self.numpy(), other.numpy())
        return self.gpu.array(out) if np.ndim(out) else out.item()

    def __rmatmul__(self, other):
        return self.gpu.array(other).__matmul__(self)

    @property
    def T(self):
        return Array._leaf(self.gpu, self.gpu.transpose(self.buffer))


def _binary(name, swap=False):
    def method(self, other):
        a, b = (other, self) if swap else (self, other)
        return Array._op(self.gpu, name, a, b)
    return method


for _dunder, _name in (("add", "ADD"), ("sub", "SUB"), ("mul", "MUL"), ("truediv", "DIV"), ("pow", "POW")):
    setattr(Array, f"__{_dunder}__", _binary(_name))
    setattr(Array, f"__r{_dunder}__", _binary(_name, swap=True))
for _dunder, _name in (("lt", "LT"), ("le", "LE"), ("gt", "GT"), ("ge", "GE"), ("eq", "EQ"), ("ne", "NE")):
    setattr(Array, f"__{_dunder}__", _binary(_name))
def _logic(name):
    def method(self, other):
        out = Array._op(self.gpu, name, self != 0, Array._op(self.gpu, "NE", self, 0.0) if other is self else
                        (other != 0 if isinstance(other, (Array, np.ndarray)) else float(bool(other))))
        out.boolean = True
        return out
    return method


Array.__and__ = Array.__rand__ = _logic("MUL")
Array.__or__ = Array.__ror__ = _logic("MAX")


def _invert(self):
    return self == 0


Array.__invert__ = _invert
Array.__neg__ = lambda self: Array._op(self.gpu, "NEG", self)
Array.__abs__ = lambda self: Array._op(self.gpu, "ABS", self)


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
        L.mi_MgpuIterateND.argtypes = [ptr, i32, ptr, i32, ptr, ptr, ptr, i32, ptr, i32, ptr, i32, ptr, i32, i32, f64, i32]
        L.mi_MgpuIterateND.restype = i32
        L.mi_MgpuAxisReduce.argtypes = [i64, i64, i64, i64, i32]
        L.mi_MgpuCumsum.argtypes = [i64, i64, i64, i64]
        L.mi_MgpuSort.argtypes = [i64]
        L.mi_MgpuRandom.argtypes = [i64, ctypes.c_uint64]
        L.mi_MgpuSolve.argtypes = [i64, i64, f64, ptr]
        L.mi_MgpuReleaseCache.restype = None
        L.mi_MgpuGather.argtypes = [i64, i64, ptr, i64, i32]
        L.mi_MgpuStrided.argtypes = [i64, i64, i32, ptr, ptr, i64, i32]
        L.mi_MgpuMatMul.argtypes = [i64] * 7
        L.mi_MgpuPermute.argtypes = [i64, i64, i32, ptr, ptr]
        L.mi_MgpuFFT.argtypes = [i64, i64, i64, i32]
        L.mi_MgpuHistogram.argtypes = [i64, i32, f64, f64, ptr]
        L.mi_MgpuTake.argtypes = [i64, i64, i64]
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
        small = [k for k in kinds if k.kind in "uib" and k.itemsize <= 2]
        if small and all(k in small or k == np.float32 for k in kinds):
            return np.float32  # 8/16-bit integers are exact in float32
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
        if not resident and everything:
            # NumPy broadcasting for arrays; Buffers must already have the full shape
            full = np.broadcast_shapes(*[a.shape for a in everything])
            everything = [a if isinstance(a, Buffer) else np.broadcast_to(a, full) for a in everything]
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

        dims = [1] * (8 - ndim) + list(shape) if ndim <= 8 else [1] * 7 + [int(np.prod(shape))]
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
            offs_a = np.array(offsets or [(0,) * 9], dtype=np.int32)
            dims_a = np.array(dims, dtype=np.int64)
            code = self.lib.mi_MgpuIterateND(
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

    def sum(self, arr, axis=None):
        return self._reduce(1, arr) if axis is None else self._axis(1, arr, axis)

    def min(self, arr, axis=None):
        return self._reduce(2, arr) if axis is None else self._axis(2, arr, axis)

    def max(self, arr, axis=None):
        return self._reduce(3, arr) if axis is None else self._axis(3, arr, axis)

    # Array operations: a Buffer in gives a Buffer out (nothing leaves the device).
    def mean(self, arr, axis=None):
        a = self._data(arr)
        total = self.sum(a, axis)
        if axis is None:
            return total / a.size
        n = a.shape[axis]
        if isinstance(total, Buffer):
            return self.iterate(total, lambda v: v / n)
        return total / n

    def var(self, arr, axis=None):
        a = self._data(arr)
        with self._on_device(a) as src:
            if axis is None:
                m = self.mean(src)
                with self.alloc(src.shape, src.dtype) as spread:
                    self.iterate(spread, lambda _, v: (v - m) * (v - m), y=src)
                    return self.mean(spread)
            ax, length, inner = self._split(src.shape, axis)
            with self.mean(src, ax) as m, self.alloc(src.shape, src.dtype) as spread:
                # each element looks up the mean of its own line
                lines = m.read().reshape(src.shape[:ax] + src.shape[ax + 1:])
                spread.write(np.broadcast_to(np.expand_dims(lines, ax), src.shape))
                self.iterate(spread, lambda c, v: (v - c) * (v - c), y=src)
                out = self.mean(spread, ax)
        if isinstance(a, Buffer):
            return out
        with out:
            return out.read()

    def std(self, arr, axis=None):
        v = self.var(arr, axis)
        return self.iterate(v, lambda x: sqrt(x)) if isinstance(v, Buffer) else np.sqrt(v)

    def argmin(self, arr, axis=None):
        return self._arg(5, arr, axis)

    def argmax(self, arr, axis=None):
        return self._arg(6, arr, axis)

    def _arg(self, mode, arr, axis):
        a = self._data(arr)
        if axis is None:
            with self._on_device(a) as src:
                with self.alloc((1,), src.dtype) as one:
                    self._status(self.lib.mi_MgpuAxisReduce(src.handle, one.handle, src.size, 1, mode))
                    return int(one.read()[0])
        out = self._axis(mode, a, axis)
        return out if isinstance(out, Buffer) else out.astype(np.int64)

    def dot(self, a, b) -> float:
        return self._reduce(4, a, b)

    def _data(self, a):
        if isinstance(a, Buffer):
            return a
        a = np.asarray(a)
        return np.ascontiguousarray(a, dtype=self._dtype(a))

    @contextlib.contextmanager
    def _on_device(self, a):
        """The Buffer itself, or a temporary upload that is freed afterwards."""
        if isinstance(a, Buffer):
            yield a
        else:
            with self.upload(a) as b:
                yield b

    def _new(self, like, shape, fill):
        """Run fill(buffer) on a new buffer; hand back the Buffer or its contents."""
        out = self.alloc(shape, like.dtype)
        try:
            self._status(fill(out))
        except Exception:
            out.free()
            raise
        if isinstance(like, Buffer):
            return out
        with out:
            return out.read()

    @staticmethod
    def _split(shape, axis):
        if not -len(shape) <= axis < len(shape):
            raise ValueError(f"axis {axis} is out of range for {len(shape)} dimensions")
        axis %= len(shape)
        return axis, shape[axis], int(np.prod(shape[axis + 1:]))

    def _axis(self, mode, arr, axis):
        a = self._data(arr)
        axis, length, inner = self._split(a.shape, axis)
        rest = a.shape[:axis] + a.shape[axis + 1:]
        if a.size == 0:
            raise ValueError("Cannot reduce an empty array")
        with self._on_device(a) as src:
            return self._new(a, rest, lambda d: self.lib.mi_MgpuAxisReduce(src.handle, d.handle, length, inner, mode))

    def cumsum(self, arr, axis=None):
        a = self._data(arr)
        shape = a.shape
        if axis is None:
            shape, axis = (a.size,), 0
        axis, length, inner = self._split(shape, axis)
        if a.size == 0:
            return a.copy().reshape(shape)
        with self._on_device(a) as src:
            return self._new(a, shape, lambda d: self.lib.mi_MgpuCumsum(src.handle, d.handle, length, inner))

    def sort(self, arr):
        """Ascending 1-D sort (no NaNs). A Buffer is sorted in place."""
        a = self._data(arr)
        if len(a.shape) != 1:
            raise ValueError("sort works on 1-D arrays")
        if a.size == 0:
            return a.copy()
        with self._on_device(a) as b:
            self._status(self.lib.mi_MgpuSort(b.handle))
            return b if isinstance(a, Buffer) else b.read()

    def random(self, shape, seed: int = 0, dtype=np.float32, device: bool = False):
        """Uniform values in [0, 1), repeatable by seed. device=True returns a Buffer."""
        b = self.alloc(shape, dtype)
        self._status(self.lib.mi_MgpuRandom(b.handle, seed & (2**64 - 1)))
        if device:
            return b
        with b:
            return b.read()

    def take(self, table, index):
        """table[index]; indices are truncated and clamped. A Buffer index gives a Buffer."""
        t, i = self._data(table), self._data(index)
        if t.size == 0 or (t.dtype == np.float32 and t.size > 2**24):
            raise ValueError("table must have 1 to 2**24 entries (float32)")
        if not isinstance(i, Buffer):
            i = np.ascontiguousarray(i, dtype=t.dtype)
            if i.size == 0:
                return i.copy()
        with self._on_device(t) as d, self._on_device(i) as ix:
            return self._new(i, i.shape, lambda o: self.lib.mi_MgpuTake(d.handle, ix.handle, o.handle))

    def histogram(self, arr, bins: int = 10, range=None):
        """(counts, edges) like np.histogram. Values within rounding of an edge may differ."""
        a = self._data(arr)
        if a.size == 0:
            raise ValueError("Cannot histogram an empty array")
        with self._on_device(a) as src:
            lo, hi = range if range is not None else (self.min(src), self.max(src))
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            if bins < 1 or not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError("histogram needs bins >= 1 and a finite, increasing range")
            counts = np.zeros(bins, np.int32)
            self._status(self.lib.mi_MgpuHistogram(src.handle, bins, lo, hi, counts.ctypes.data))
        return counts.astype(np.int64), np.linspace(lo, hi, bins + 1)

    def convolve(self, arr, kernel, boundary: str = "zero") -> np.ndarray:
        """Same-size convolution (1-D to 4-D) with a small kernel that has odd side lengths."""
        a, k = self._data(arr.read() if isinstance(arr, Buffer) else arr), np.asarray(kernel, dtype=np.float64)
        if k.ndim != a.ndim or a.ndim > 4 or any(n % 2 == 0 for n in k.shape):
            raise ValueError("kernel needs the same number of dimensions as the array, with odd sides")
        flipped = k[(slice(None, None, -1),) * k.ndim]
        taps = [(tuple(int(j) - n // 2 for j, n in zip(ix, k.shape)), float(w))
                for ix, w in np.ndenumerate(flipped) if w != 0]
        if len(taps) > 600:
            raise ValueError("kernel has more than 600 non-zero weights")

        def total(x, part):
            if len(part) == 1:
                return x[part[0][0]] * part[0][1]
            half = len(part) // 2
            return total(x, part[:half]) + total(x, part[half:])

        return self.stencil(a, lambda x: total(x, taps) if taps else x * 0.0, boundary=boundary)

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

    # --- GPU arrays ---
    def array(self, data) -> "Array":
        """A device array with NumPy-style operators. Maths is fused until a result is needed."""
        if isinstance(data, Array):
            return data
        return Array._leaf(self, self.upload(np.asarray(data)))

    def concatenate(self, arrays, axis: int = 0) -> "Array":
        items = [self.array(a) for a in arrays]
        if not items:
            raise ValueError("Nothing to concatenate")
        first = items[0].shape
        axis = self._split(first, axis)[0]
        rest = lambda s: s[:axis] + s[axis + 1:]
        if any(len(a.shape) != len(first) or rest(a.shape) != rest(first) for a in items):
            raise ValueError("Shapes must match except on the joined axis")
        dt = np.float64 if any(a.dtype == np.float64 for a in items) else np.float32
        items = [a if a.dtype == dt else a.astype(dt) for a in items]
        shape = first[:axis] + (sum(a.shape[axis] for a in items),) + first[axis + 1:]
        out = self.alloc(shape, dt)
        stride = np.array([int(np.prod(shape[i + 1:])) for i in range(len(shape))], np.int64)
        offset = 0
        for a in items:
            a._strided(a.buffer, out, np.array(a.shape, np.int64), stride, offset, 1)
            offset += a.shape[axis] * int(stride[axis])
        return Array._leaf(self, out)

    def stack(self, arrays, axis: int = 0) -> "Array":
        items = [self.array(a) for a in arrays]
        if not items or any(a.shape != items[0].shape for a in items):
            raise ValueError("stack needs arrays of one shape")
        shape = list(items[0].shape)
        shape.insert(axis % (len(shape) + 1), 1)
        return self.concatenate([a.reshape(shape) for a in items], axis)

    def where(self, condition, a, b) -> "Array":
        return Array._op(self, "WHERE", condition, a, b)

    # --- Making and reshaping GPU arrays ---
    def full(self, shape, value, dtype=np.float32) -> "Array":
        buf = self.alloc(shape, dtype)
        self.iterate(buf, lambda _: value)
        return Array._leaf(self, buf)

    def zeros(self, shape, dtype=np.float32) -> "Array":
        return self.full(shape, 0.0, dtype)

    def ones(self, shape, dtype=np.float32) -> "Array":
        return self.full(shape, 1.0, dtype)

    def arange(self, start, stop=None, step=1, dtype=np.float32) -> "Array":
        if stop is None:
            start, stop = 0, start
        n = int(np.ceil((stop - start) / step))
        if n <= 0:
            raise ValueError("Empty range (a device array cannot be empty)")
        buf = self.alloc(n, dtype)
        self.iterate(buf, lambda _: start + coord(0) * step)
        return Array._leaf(self, buf)

    def linspace(self, start, stop, num=50, dtype=np.float32) -> "Array":
        step = (stop - start) / max(num - 1, 1)
        buf = self.alloc(num, dtype)
        self.iterate(buf, lambda _: where((coord(0) == num - 1) & (num > 1), stop, start + coord(0) * step))
        return Array._leaf(self, buf)

    def eye(self, n, m=None, dtype=np.float32) -> "Array":
        buf = self.alloc((n, n if m is None else m), dtype)
        self.iterate(buf, lambda _: where(coord(0) == coord(1), 1.0, 0.0))
        return Array._leaf(self, buf)

    def roll(self, arr, shift: int, axis=None) -> "Array":
        a = self.array(arr)
        shape = a.shape
        if axis is None:
            a, axis = a.ravel(), 0
        axis, length, _ = self._split(a.shape, axis)
        k = shift % length
        if not k:
            return a.copy().reshape(shape)
        cut = lambda part: a[(slice(None),) * axis + (part,)]
        return self.concatenate([cut(slice(length - k, None)), cut(slice(0, length - k))], axis).reshape(shape)

    def pad(self, arr, width, value: float = 0.0) -> "Array":
        """Constant padding. width is an int, (before, after), or one pair per axis."""
        a = self.array(arr)
        widths = np.broadcast_to(np.asarray(width, np.int64), (a.ndim, 2))
        if (widths < 0).any():
            raise ValueError("Pad widths cannot be negative")
        out = self.full(tuple(n + b + e for n, (b, e) in zip(a.shape, widths)), value, a.dtype)
        region = tuple(slice(int(b), int(b) + n) for n, (b, e) in zip(a.shape, widths))
        count, stride, offset, _ = out._region(region)
        a._strided(a.buffer, out.buffer, count, stride, offset, 1)
        return out

    def diff(self, arr, axis: int = -1) -> "Array":
        a = self.array(arr)
        axis = self._split(a.shape, axis)[0]
        lead = (slice(None),) * axis
        return (a[lead + (slice(1, None),)] - a[lead + (slice(None, -1),)]).eval()

    def diag(self, arr) -> "Array":
        """2-D: the main diagonal. 1-D: a matrix with those values on the diagonal."""
        a = self.array(arr)
        if a.ndim == 2:
            i = np.arange(min(a.shape))
            return a[i, i]
        if a.ndim != 1:
            raise ValueError("diag needs a 1-D or 2-D array")
        out = self.zeros((a.size, a.size), a.dtype)
        i = np.arange(a.size, dtype=np.int64) * (a.size + 1)
        a._gather(a.buffer, out.buffer, i, 1)
        return out

    def trace(self, arr) -> float:
        return self.diag(arr).sum()

    def count_nonzero(self, arr, axis=None):
        a = self.array(arr)
        r = (a != 0).sum(axis)
        return r if isinstance(r, Array) else int(round(r))

    # --- Linear equations ---
    def _gauss(self, a, rhs):
        n = a.shape[0]
        aug = np.ascontiguousarray(np.concatenate([a, rhs], axis=1))
        tiny = float(np.finfo(a.dtype).eps * np.abs(a).max() * n)
        det = ctypes.c_double()
        with self.upload(aug) as buf:
            code = self.lib.mi_MgpuSolve(buf.handle, n, tiny, ctypes.byref(det))
            if code == -8:
                raise np.linalg.LinAlgError("Matrix is singular (to working precision)")
            self._status(code)
            return buf.read()[:, n:], det.value

    def _square(self, a, *others):
        dt = self._dtype(a, *others)
        a = np.asarray(a, dtype=dt)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size:
            raise ValueError(f"Need a non-empty square matrix, got shape {a.shape}")
        return a

    def solve(self, a, b) -> np.ndarray:
        """x with a @ x = b, like np.linalg.solve."""
        a = self._square(a, b)
        b = np.asarray(b, dtype=a.dtype)
        if b.ndim not in (1, 2) or b.shape[0] != a.shape[0] or not b.size:
            raise ValueError(f"Right-hand side does not fit: {b.shape}")
        x, _ = self._gauss(a, b.reshape(len(a), -1))
        return x.reshape(b.shape)

    def inv(self, a) -> np.ndarray:
        a = self._square(a)
        return self._gauss(a, np.eye(len(a), dtype=a.dtype))[0]

    def det(self, a) -> float:
        a = self._square(a)
        try:
            return self._gauss(a, np.empty((len(a), 0), a.dtype))[1]
        except np.linalg.LinAlgError:
            return 0.0

    def release_cache(self):
        """Return cached device memory to the driver."""
        self.lib.mi_MgpuReleaseCache()

    # --- N-D matrices ---
    def matmul(self, a, b):
        """Like np.matmul: 1-D vectors, matrices, and stacks of matrices with broadcasting.
        Two Buffers give a Buffer (their leading dimensions must already match)."""
        if isinstance(a, Buffer) or isinstance(b, Buffer):
            if not (isinstance(a, Buffer) and isinstance(b, Buffer)):
                raise TypeError("Pass two Buffers or two arrays")
            if len(a.shape) < 2 or len(b.shape) < 2 or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-2]:
                raise ValueError(f"matmul shapes do not align: {a.shape} and {b.shape}")
            return self._gemm(a, b, a.shape[:-2])
        dt = self._dtype(a, b)
        a, b = np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)
        if not a.ndim or not b.ndim:
            raise ValueError("matmul needs at least 1-D inputs")
        left, right = a.ndim == 1, b.ndim == 1
        a = a[None, :] if left else a
        b = b[:, None] if right else b
        if a.shape[-1] != b.shape[-2]:
            raise ValueError(f"matmul shapes do not align: {a.shape} and {b.shape}")
        lead = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = np.broadcast_to(a, lead + a.shape[-2:])
        b = np.broadcast_to(b, lead + b.shape[-2:])
        if a.size == 0 or b.size == 0:
            out = np.zeros(lead + (a.shape[-2], b.shape[-1]), dt)
        else:
            with self.upload(a) as x, self.upload(b) as y, self._gemm(x, y, lead) as z:
                out = z.read()
        if left:
            out = out[..., 0, :]
        return out[..., 0] if right else out

    def _gemm(self, a, b, lead):
        n, m = a.shape[-2:]
        p = b.shape[-1]
        out = self.alloc(tuple(lead) + (n, p), a.dtype)
        t = time.perf_counter()
        code = self.lib.mi_MgpuMatMul(a.handle, b.handle, out.handle, int(np.prod(lead)), n, m, p)
        if code:
            out.free()
            self._status(code)
        self._engine["dispatches"] += 1
        self._engine["elements"] += out.size
        self._engine["last"] = (time.perf_counter() - t, 0.0)
        return out

    def transpose(self, arr, axes=None):
        """Like np.transpose, up to 8 dimensions."""
        a = self._data(arr)
        nd = len(a.shape)
        axes = tuple(range(nd))[::-1] if axes is None else tuple(x % nd if -nd <= x < nd else -1 for x in axes)
        if not 1 <= nd <= 8 or sorted(axes) != list(range(nd)):
            raise ValueError("axes must be a permutation of 1 to 8 dimensions")
        shape = tuple(a.shape[x] for x in axes)
        if a.size == 0:
            return np.transpose(a, axes).copy()
        sh, pm = np.array(a.shape, np.int64), np.array(axes, np.int32)
        with self._on_device(a) as src:
            return self._new(a, shape, lambda d: self.lib.mi_MgpuPermute(
                src.handle, d.handle, nd, sh.ctypes.data, pm.ctypes.data))

    def tensordot(self, a, b, axes=2) -> np.ndarray:
        """Like np.tensordot for NumPy arrays."""
        dt = self._dtype(a, b)
        a, b = np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)
        if isinstance(axes, int):
            ax, bx = list(range(a.ndim - axes, a.ndim)), list(range(axes))
        else:
            ax, bx = ([x] if isinstance(x, int) else list(x) for x in axes)
        ax, bx = [x % a.ndim for x in ax], [x % b.ndim for x in bx]
        if len(ax) != len(bx) or [a.shape[i] for i in ax] != [b.shape[i] for i in bx]:
            raise ValueError("tensordot axes do not match")
        keep_a = [i for i in range(a.ndim) if i not in ax]
        keep_b = [i for i in range(b.ndim) if i not in bx]
        inner = int(np.prod([a.shape[i] for i in ax]))
        out_shape = [a.shape[i] for i in keep_a] + [b.shape[i] for i in keep_b]
        x = self.transpose(a, keep_a + ax) if a.ndim else a
        y = self.transpose(b, bx + keep_b) if b.ndim else b
        rows = int(np.prod([a.shape[i] for i in keep_a]))
        cols = int(np.prod([b.shape[i] for i in keep_b]))
        return self.matmul(x.reshape(rows, inner), y.reshape(inner, cols)).reshape(out_shape)

    def outer(self, a, b) -> np.ndarray:
        dt = self._dtype(a, b)
        return self.matmul(np.asarray(a, dt).reshape(-1, 1), np.asarray(b, dt).reshape(1, -1))

    def norm(self, arr) -> float:
        return float(np.sqrt(self.dot(arr, arr)))

    # --- FFT (last axis, power-of-two length) ---
    def fft(self, arr) -> np.ndarray:
        return self._fft(arr, False)

    def ifft(self, arr) -> np.ndarray:
        return self._fft(arr, True)

    def _fft(self, arr, inverse):
        a = np.asarray(arr)
        single = a.dtype in (np.float32, np.complex64)
        a = a.astype(np.complex64 if single else np.complex128)
        if not a.ndim or a.shape[-1] < 1 or a.shape[-1] & (a.shape[-1] - 1):
            raise ValueError("fft needs a last axis whose length is a power of two")
        if a.size == 0:
            return a
        n = a.shape[-1]
        with self.upload(np.ascontiguousarray(a.real)) as re, self.upload(np.ascontiguousarray(a.imag)) as im:
            self._status(self.lib.mi_MgpuFFT(re.handle, im.handle, n, int(inverse)))
            out = (re.read() + 1j * im.read()).astype(a.dtype)
        return out / n if inverse else out

    # --- Expression compiler ---
    def _trace(self, fn, nstate, nvars):
        if isinstance(fn, _Traced):
            return fn.expr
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
            if ndim > 8 or any(off[:8 - ndim]):
                raise ValueError(f"Neighbour offset has more axes than the {ndim}-D array")
            arg = len(offsets)
            offsets.append((var, *off))
        elif node.op == "COORD":
            if not 0 <= node.data < ndim <= 8:
                raise ValueError(f"coord({node.data}) is invalid for a {ndim}-D array")
            arg = 8 - ndim + node.data
        ops.append(self.OPS[node.op])
        args.append(arg)
