import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrappers"))
from mgpu import Mgpu

g = Mgpu(); g.init(); g.warmup()
u = np.random.random((45, 45, 45, 45)).astype(np.float32)  # about 4.1M elements
STEPS = 20
f = lambda a: a * 0.99 + sin(a) * 0.01

def numpy_run():
    w = u
    for _ in range(STEPS):
        w = w * np.float32(0.99) + np.sin(w) * np.float32(0.01)
    return w

def per_step():
    w = u
    for _ in range(STEPS):
        w = g.map(w, f)
    return w

def best(name, fn):
    times = []
    for _ in range(3):
        t = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t)
    print(f"{name:26s}{min(times):.3f} s")
    return out

ref = best("NumPy", numpy_run)
a = best("mgpu, one call per step", per_step)
b = best("mgpu, iterate(steps=20)", lambda: g.iterate(u, f, steps=STEPS))
s = g.stats()
print(f"last iterate: copy {s['last_copy_ms']} ms, device {s['last_gpu_ms']} ms")
print("max difference from NumPy:", max(np.abs(ref - a).max(), np.abs(ref - b).max()))
