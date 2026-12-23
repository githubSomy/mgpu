import ast
import contextlib
import ctypes
import inspect
import os
import platform
import shutil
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


class Mgpu:
    OPS = {
        "PUSH_X": 1, "PUSH_CONST": 2,
        "ADD": 3, "SUB": 4, "MUL": 5, "DIV": 6,
        "SIN": 7, "COS": 8, "TANH": 9, "SQRT": 10, "ABS": 11, "POW": 12,
        "PUSH_Y": 13, "EXP": 14, "LOG": 15, "MIN": 16, "MAX": 17, "NEG": 18,
        "FLOOR": 19, "CEIL": 20, "ATAN": 21
    }

    def __init__(self, dll_path: str | None = None, allow_integrated: bool = True, verbose: bool = False):
        if allow_integrated:
            os.environ.setdefault("MIRAI_GPU", "any")
        if verbose:
            os.environ["MIRAI_GPU_VERBOSE"] = "1"
        self.lib = ctypes.CDLL(_find_native_lib(dll_path))
        self._bind()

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

    @contextlib.contextmanager
    def batch(self):
        self.lib.mi_MgpuBegin()
        try:
            yield self
        finally:
            self.lib.mi_MgpuEnd()

    def stats(self) -> dict:
        L = self.lib
        return {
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

    # --- Compute Methods (Auto-dispatches F32 vs F64 by array dtype) ---
    def saxpy(self, x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        is_f32 = (x.dtype == np.float32 or y.dtype == np.float32)
        dt = np.float32 if is_f32 else np.float64
        x, y = np.ascontiguousarray(x, dtype=dt), np.ascontiguousarray(y, dtype=dt)
        fn = self.lib.mi_MgpuSaxpyF32 if is_f32 else self.lib.mi_MgpuSaxpyF64
        fn(x.ctypes.data, y.ctypes.data, x.size, alpha)
        return y

    def normalize(self, arr: np.ndarray) -> np.ndarray:
        is_f32 = (arr.dtype == np.float32)
        arr = np.ascontiguousarray(arr, dtype=np.float32 if is_f32 else np.float64)
        out = np.empty_like(arr)
        fn = self.lib.mi_MgpuNormalizeF32 if is_f32 else self.lib.mi_MgpuNormalizeF64
        fn(arr.ctypes.data, out.ctypes.data, arr.size)
        return out

    def map(self, arr: np.ndarray, fn) -> np.ndarray:
        is_f32 = (arr.dtype == np.float32)
        dt = np.float32 if is_f32 else np.float64
        params, body = self._extract_lambda(fn, ["x"])
        ops, args, consts = self._compile_ast(body, params)
        arr = np.ascontiguousarray(arr, dtype=dt)
        out = np.empty_like(arr)
        ops_a = np.array(ops, dtype=np.int32)
        args_a = np.array(args, dtype=np.int32)
        consts_a = np.array(consts if consts else [0.0], dtype=dt)
        c_fn = self.lib.mi_MgpuExecVmF32 if is_f32 else self.lib.mi_MgpuExecVmF64
        c_fn(
            arr.ctypes.data, out.ctypes.data, arr.size,
            ops_a.ctypes.data, args_a.ctypes.data, ops_a.size,
            consts_a.ctypes.data, len(consts)
        )
        return out

    def zip_with(self, a: np.ndarray, b: np.ndarray, fn) -> np.ndarray:
        is_f32 = (a.dtype == np.float32 or b.dtype == np.float32)
        dt = np.float32 if is_f32 else np.float64
        params, body = self._extract_lambda(fn, ["x", "y"])
        ops, args, consts = self._compile_ast(body, params)
        a, b = np.ascontiguousarray(a, dtype=dt), np.ascontiguousarray(b, dtype=dt)
        out = np.empty_like(a)
        ops_a = np.array(ops, dtype=np.int32)
        args_a = np.array(args, dtype=np.int32)
        consts_a = np.array(consts if consts else [0.0], dtype=dt)
        c_fn = self.lib.mi_MgpuZipVmF32 if is_f32 else self.lib.mi_MgpuZipVmF64
        c_fn(
            a.ctypes.data, b.ctypes.data, out.ctypes.data, a.size,
            ops_a.ctypes.data, args_a.ctypes.data, ops_a.size,
            consts_a.ctypes.data, len(consts)
        )
        return out

    def sum(self, arr: np.ndarray) -> float:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        return self.lib.mi_MgpuReduceF64(a.ctypes.data, a.size, 1)

    def min(self, arr: np.ndarray) -> float:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        return self.lib.mi_MgpuReduceF64(a.ctypes.data, a.size, 2)

    def max(self, arr: np.ndarray) -> float:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        return self.lib.mi_MgpuReduceF64(a.ctypes.data, a.size, 3)

    def dot(self, a: np.ndarray, b: np.ndarray) -> float:
        is_f32 = (a.dtype == np.float32 or b.dtype == np.float32)
        dt = np.float32 if is_f32 else np.float64
        a, b = np.ascontiguousarray(a, dtype=dt), np.ascontiguousarray(b, dtype=dt)
        fn = self.lib.mi_MgpuDotF32 if is_f32 else self.lib.mi_MgpuDotF64
        return fn(a.ctypes.data, b.ctypes.data, a.size)

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(a, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        n, m = a.shape
        _, p = b.shape
        out = np.empty((n, p), dtype=np.float64)
        self.lib.mi_MgpuMatMulF64(a.ctypes.data, b.ctypes.data, out.ctypes.data, n, m, p)
        return out

    def _extract_lambda(self, fn, default_params):
        if callable(fn):
            src = inspect.getsource(fn).strip()
            tree = ast.parse(src)
            lam = next(node for node in ast.walk(tree) if isinstance(node, ast.Lambda))
            return [a.arg for a in lam.args.args], lam.body
        return default_params, ast.parse(fn, mode="eval").body

    def _compile_ast(self, body, params):
        ops, args, consts = [], [], []
        x_name = params[0]
        y_name = params[1] if len(params) > 1 else None

        def emit(op, arg=0):
            ops.append(self.OPS[op])
            args.append(arg)

        def visit(node):
            if isinstance(node, ast.Name):
                if node.id == x_name:
                    emit("PUSH_X")
                elif y_name and node.id == y_name:
                    emit("PUSH_Y")
                else:
                    raise ValueError(f"Unknown variable: {node.id}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                consts.append(float(node.value))
                emit("PUSH_CONST", len(consts) - 1)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                visit(node.operand)
                emit("NEG")
            elif isinstance(node, ast.BinOp):
                visit(node.left)
                visit(node.right)
                m = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.Div: "DIV", ast.Pow: "POW"}
                emit(m[type(node.op)])
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn = node.func.id.upper()
                if fn in ("MIN", "MAX"):
                    visit(node.args[0])
                    visit(node.args[1])
                    emit(fn)
                elif fn in self.OPS:
                    visit(node.args[0])
                    emit(fn)
                else:
                    raise ValueError(f"Unsupported GPU function: {fn}")
            else:
                raise ValueError(f"Unsupported AST: {ast.dump(node)}")

        visit(body)
        return ops, args, consts
