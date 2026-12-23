import math
import sys
import time
from pathlib import Path
import numpy as np

# Allow importing mgpu from ../wrappers
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrappers"))
from mgpu import Mgpu

def run_demo():
    # 1. Explicit lifecycle: you decide when to init & warmup
    gpu = Mgpu(allow_integrated=True, verbose=False)
    has_hw_gpu = gpu.init()
    warmup_ms = gpu.warmup()
    print(f"[mgpu] Hardware OpenCL GPU: {has_hw_gpu} (warmup: {warmup_ms} ms)")

    # 2. Pass custom Python functions directly to the GPU (F32 for speed, F64 for precision)
    x = np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32)
    y = np.array([2.0, 2.0, 3.0, 4.0], dtype=np.float32)

    mapped = gpu.map(x, lambda a: sqrt(a) * 10.0 + 1.0)
    dist = gpu.zip_with(x, y, lambda a, b: sqrt(a * a + b * b))
    normed = gpu.normalize(x)
    dot_val = gpu.dot(x, y)

    print("Input x:          ", x)
    print("map(sqrt*10 + 1): ", mapped)
    print("zip_with(hypot):  ", dist)
    print("normalize(0..1):  ", normed)
    print("dot(x, y):        ", dot_val)

    # 3. Inspect live telemetry at any point
    print("Telemetry:        ", gpu.stats())
    gpu.finish()

def run_benchmark():
    N = 4_000_000
    data = [float(i % 100) + 1.0 for i in range(N)]
    np_f32 = np.array(data, dtype=np.float32)

    t0 = time.perf_counter()
    py_out = [math.sin(v) * 2.5 + math.sqrt(abs(v)) - math.tanh(v) for v in data]
    py_ms = (time.perf_counter() - t0) * 1000

    gpu = Mgpu(allow_integrated=True)
    gpu.init()
    gpu.warmup()

    t1 = time.perf_counter()
    gpu_out = gpu.map(np_f32, lambda v: sin(v) * 2.5 + sqrt(abs(v)) - tanh(v))
    gpu_ms = (time.perf_counter() - t1) * 1000

    assert np.allclose(py_out[:1000], gpu_out[:1000], rtol=1e-4)
    print(f"\n--- Benchmark ({N:,} items) ---")
    print(f"Without mgpu (Pure Python): {py_ms:.2f} ms")
    print(f"With    mgpu (F32 GPU):     {gpu_ms:.2f} ms ({py_ms / gpu_ms:.1f}x faster)")
    print("Stats:", gpu.stats())
    gpu.finish()

if __name__ == "__main__":
    run_demo()
    if "--bench" in sys.argv:
        run_benchmark()