import ctypes, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrappers"))
from mgpu import Mgpu

def peak_mb():
    """Peak memory of this process in MB (the resource module does not exist on Windows)."""
    if os.name != "nt":
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / (1024 * 1024 if sys.platform == "darwin" else 1024)
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters(cb=ctypes.sizeof(Counters))
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return c.PeakWorkingSetSize / (1024 * 1024)


g = Mgpu(); g.init(); g.warmup()
rng = np.random.default_rng(1)
fails = 0

def check(name, got, want, tol=1e-4):
    global fails
    ok = got.shape == want.shape and np.allclose(got, want, rtol=tol, atol=tol)
    fails += not ok
    print("ok  " if ok else "FAIL", name)

def raises(name, f):
    global fails
    try:
        f(); fails += 1; print("FAIL", name, "(no error)")
    except (RuntimeError, ValueError, TypeError) as e:
        print("ok  ", name, "->", e)

for dt in (np.float32, np.float64):
    print("---", dt.__name__)
    n = 100_000
    x, y = rng.random(n, dtype=dt), rng.random(n, dtype=dt)
    freq = 3.0
    assert g.map(x, "x").dtype == dt, "dtype not preserved"
    check("map + closure", g.map(x, lambda a: a + sin(a * freq + 0.5) * 0.25), x + np.sin(x * freq + 0.5) * dt(0.25))
    check("numpy ufuncs", g.map(x, lambda a: np.sqrt(np.maximum(a, 0.5))), np.sqrt(np.maximum(x, 0.5)))
    check("string expr", g.map(x, "exp(x) - x**2"), np.exp(x) - x ** 2)
    with g.batch():
        s = g.zip_with(x, y, lambda a, b: a + b)
        s = g.zip_with(s, y, lambda a, b: a * b)
        m = g.map(s, "x+1")
        ys = g.saxpy(x, y.copy(), 2.0)
        d = g.dot(x, y)
    check("chained in batch", m, (x + y) * y + 1)
    check("saxpy in batch", ys, 2 * x + y)
    check("dot in batch", np.array(d), np.array(np.dot(x.astype(float), y.astype(float))), 1e-3)
    check("depth 16", g.map(x, "x+(" * 15 + "x" + ")" * 15), 16 * x)
    check("depth 40", g.map(x, "x+(" * 39 + "x" + ")" * 39), 40 * x)
    raises("shape mismatch", lambda: g.zip_with(x, y[:5], "x+y"))
    raises("y without input", lambda: g.map(x, "x+y"))
    raises("python if", lambda: g.map(x, lambda a: a if a > 0 else -a))

    for steps in (1, 2, 7):
        u = rng.random((40, 50), dtype=dt)
        for mode, pad in (("clamp", "edge"), ("wrap", "wrap"), ("zero", "constant")):
            w = u.copy()
            for _ in range(steps):
                p = np.pad(w, 1, mode=pad)
                w = w + dt(0.1) * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * w)
            got = g.stencil(u, lambda a: a[0, 0] + 0.1 * (a[-1, 0] + a[1, 0] + a[0, -1] + a[0, 1] - 4 * a), steps, mode)
            check(f"heat {mode} x{steps}", got, w)

    v = rng.random((5, 6, 7, 8), dtype=dt)
    check("4D neighbour", g.stencil(v, lambda a: a[1, 0, 0, 0] + a[0, 0, 0, -1], boundary="wrap"), np.roll(v, -1, 0) + np.roll(v, 1, 3))
    check("coord", g.map(v, lambda a: coord(1) * 10 + coord(3)), np.indices(v.shape, dtype=dt)[1] * 10 + np.indices(v.shape, dtype=dt)[3])
    st = g.iterate(x, [lambda a, b: a + b, lambda a: a * 0.5], steps=5, y=y)
    w = x
    for _ in range(5): w = (w + y) * dt(0.5)
    check("multi-stage iterate", st, w)

    a, b = rng.random((37, 51), dtype=dt), rng.random((51, 23), dtype=dt)
    check("matmul", g.matmul(a, b), a @ b)
    check("normalize", g.normalize(x), (x - x.min()) / (x.max() - x.min()))
    check("sum/min/max", np.array([g.sum(x), g.min(x), g.max(x)]), np.array([x.astype(float).sum(), x.min(), x.max()]))

for dt in (np.float32, np.float64):
    print("--- new in engine,", dt.__name__, "on", g.device)
    x, y = rng.random((30, 40), dtype=dt), rng.random((30, 40), dtype=dt)
    check("where", g.map(x, lambda a: where((a > 0.3) & (a < 0.7), 1.0, a)), np.where((x > 0.3) & (x < 0.7), dt(1), x))
    p, q = g.iterate((x, y), lambda a, b: (a + 0.1 * b[0, 1], b - 0.1 * a[0, -1]), steps=5, boundary="wrap")
    a, b = x, y
    for _ in range(5):
        a, b = a + dt(0.1) * np.roll(b, -1, 1), b - dt(0.1) * np.roll(a, 1, 1)
    check("two fields", np.stack([p, q]), np.stack([a, b]))
    r = g.iterate(x, lambda a: a * 0.5, steps=1000, tol=1e-3, check_every=1)
    w, k = x, 0
    while True:
        k += 1; new = w * dt(0.5); stop = np.abs(new - w).max() <= 1e-3; w = new
        if stop: break
    check("early stop", r, w)
    check("early stop count", np.array(g.last_steps), np.array(k))
    with g.upload(x) as u, g.upload(y) as f:
        g.iterate(u, lambda a, s: a + s, y=f)
        g.iterate(u, lambda a, s: a + s, steps=2, y=f)
        check("persistent buffer", u.read(), ((x + y) + y) + y)
        check("buffer reductions", np.array([g.sum(u), g.min(u), g.max(u), g.dot(u, f)]),
              np.array([f_(u.read().astype(float)) for f_ in (np.sum, np.min, np.max)] + [np.sum(u.read().astype(float) * y)]), 1e-3)
    big32 = rng.random(1_000_003, dtype=dt)
    check("large sum", np.array(g.sum(big32)), np.array(big32.astype(float).sum()), 1e-5)
    dead = g.upload(x); dead.free()
    raises("freed buffer", lambda: dead.read())
    raises("same state twice", lambda: g.iterate((u2 := g.upload(x), u2), lambda a, b: (a, b)))

big = np.ones(1_000_000, np.float32)
g.map(big, "x+1")
r0 = peak_mb()
for _ in range(100): g.map(big, "x+1")
growth = peak_mb() - r0
print("peak memory growth over 100 calls (MB):", round(growth))
if growth > 200:  # the old leak grew by about 1500 MB here
    fails += 1; print("FAIL memory growth")
print("failures:", fails)
sys.exit(bool(fails))
