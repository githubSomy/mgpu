"""mgpu 0.2.0 Python tour.  Run with --bench for a NumPy comparison."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrappers"))
from mgpu import Mgpu


def demo(gpu):
    x = np.array([1, 4, 9, 16], dtype=np.float32)
    y = np.array([2, 2, 3, 4], dtype=np.float32)

    # Lambdas become GPU kernels. sqrt, sin, where, ... need no import inside them.
    print("map:      ", gpu.map(x, lambda a: sqrt(a) * 10 + 1))
    print("zip_with: ", gpu.zip_with(x, y, lambda a, b: sqrt(a * a + b * b)))
    print("where:    ", gpu.map(x, lambda a: where(a > 5, a, 0.0)))
    print("dot, sum: ", gpu.dot(x, y), gpu.sum(x))

    # Stencil with early stop: heat spreading around a ring
    u = np.zeros(8, np.float32)
    u[4] = 100
    u = gpu.stencil(u, lambda a: a + 0.25 * (a[-1] + a[1] - 2 * a),
                    steps=1000, boundary="wrap", tol=1e-3)
    print(f"heat:      {u.round(2)} after {gpu.last_steps} steps")

    # Two fields updated together
    pos, vel = np.array([1.0, 2.0], np.float32), np.zeros(2, np.float32)
    pos, vel = gpu.iterate((pos, vel), lambda p, v: (p + 0.1 * v, v - 0.1 * p), steps=10)
    print("fields:   ", pos, vel)

    # Buffers stay on the device between calls
    with gpu.upload(x) as data, gpu.upload(y) as add:
        for _ in range(3):
            gpu.iterate(data, lambda a, b: a + b, y=add)
        print("buffer:   ", data.read(), "max =", gpu.max(data))


def bench(gpu):
    u = np.random.random((45, 45, 45, 45)).astype(np.float32)
    steps = 20

    def with_numpy():
        w = u
        for _ in range(steps):
            w = w * np.float32(0.99) + np.sin(w) * np.float32(0.01)
        return w

    def with_mgpu():
        return gpu.iterate(u, lambda a: a * 0.99 + sin(a) * 0.01, steps=steps)

    with_mgpu()  # compile once before timing
    for name, fn in (("NumPy", with_numpy), ("mgpu", with_mgpu)):
        t = time.perf_counter()
        fn()
        print(f"{name:6s}{time.perf_counter() - t:.3f} s")


if __name__ == "__main__":
    gpu = Mgpu()
    gpu.init()
    print("device:   ", gpu.device)
    demo(gpu)
    if "--bench" in sys.argv:
        bench(gpu)
    gpu.finish()
