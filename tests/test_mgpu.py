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
    except (RuntimeError, ValueError, TypeError, IndexError) as e:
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

for dt in (np.float32, np.float64):
    print("--- operations,", dt.__name__)
    a = rng.random((7, 9, 11), dtype=dt) * 2 - 1
    for ax in (0, 1, -1):
        for name in ("sum", "min", "max", "mean", "var", "std"):
            check(f"{name} axis={ax}", getattr(g, name)(a, axis=ax), np.asarray(getattr(np, name)(a, axis=ax), dtype=dt))
        check(f"argmin axis={ax}", g.argmin(a, ax), np.argmin(a, ax))
        check(f"argmax axis={ax}", g.argmax(a, ax), np.argmax(a, ax))
        check(f"cumsum axis={ax}", g.cumsum(a, ax), np.cumsum(a, ax), 1e-3)
    check("argmax all", np.array(g.argmax(a)), np.array(np.argmax(a)))
    check("var all", np.array(g.var(a)), np.array(a.astype(float).var()))
    for n in (1, 2, 1000, 100_003):
        v = rng.random(n, dtype=dt)
        check(f"sort {n}", g.sort(v), np.sort(v), 0)
        check(f"cumsum {n}", g.cumsum(v), np.cumsum(v.astype(float)).astype(dt), 1e-3)
    r = g.random(100_000, seed=7, dtype=dt)
    check("random repeatable", g.random(100_000, seed=7, dtype=dt), r, 0)
    check("random range", np.array([r.min() >= 0, r.max() < 1, abs(r.mean() - 0.5) < 0.01, np.array_equal(r, g.random(100_000, seed=8, dtype=dt))]), np.array([True, True, True, False]), 0)
    check("take", g.take(np.arange(5, dtype=dt) * 10, np.array([-3, 0, 2.9, 4, 99], dtype=dt)), np.array([0, 0, 20, 40, 40], dtype=dt))
    s1, k1 = rng.random(50, dtype=dt), np.array([1.0, 2.0, -1.0], dtype=dt)
    check("convolve 1D", g.convolve(s1, k1), np.convolve(s1, k1, mode="same"))
    img, k2 = rng.random((12, 15), dtype=dt), rng.random((3, 3))
    pad = np.pad(img, 1)
    want = sum(k2[2 - i, 2 - j] * pad[i:i + 12, j:j + 15] for i in range(3) for j in range(3))
    check("convolve 2D", g.convolve(img, k2), want.astype(dt))
    p, q = a.ravel(), (rng.random(a.size, dtype=dt) - 0.5)
    check("atan2", g.zip_with(p, q, lambda y, x: atan2(y, x)), np.arctan2(p, q))
    check("tan/sinh/log2", g.map(p, lambda v: tan(v) + sinh(v) + log2(v + 2)), np.tan(p) + np.sinh(p) + np.log2(p + 2))
    check("mod/clip/sigmoid", g.map(p, lambda v: v % 0.3 + clip(v, -0.5, 0.5) + sigmoid(v)), np.mod(p, dt(0.3)) + np.clip(p, -0.5, 0.5) + 1 / (1 + np.exp(-p)))
    check("asin/sign", g.map(p, lambda v: asin(v) + sign(v)), np.arcsin(p) + np.sign(p), 1e-3)

for dt in (np.float32, np.float64):
    print("--- buffers,", dt.__name__)
    a = rng.random((8, 9), dtype=dt)
    with g.upload(a) as b:
        for name in ("sum", "max", "mean", "var", "std"):
            with getattr(g, name)(b, axis=1) as r:
                check(f"buffer {name}", r.read(), np.asarray(getattr(np, name)(a, axis=1), dtype=dt))
        check("buffer var all", np.array(g.var(b)), np.array(a.astype(float).var()))
        check("buffer argmax all", np.array(g.argmax(b)), np.array(a.argmax()))
        with g.cumsum(b, 0) as r:
            check("buffer cumsum", r.read(), np.cumsum(a, 0))
        with g.take(np.array([5, 6], dtype=dt), b) as r:
            check("buffer take", r.read(), np.full(a.shape, 5, dtype=dt))
        check("input unchanged", b.read(), a, 0)
    with g.random(1000, seed=3, dtype=dt, device=True) as r:
        want = np.sort(r.read())
        check("buffer sort", g.sort(r).read(), want, 0)
    v = rng.integers(0, 16, 100_000).astype(dt)
    counts, edges = g.histogram(v, bins=16, range=(0, 16))
    check("histogram", counts, np.histogram(v, 16, (0, 16))[0], 0)
    check("histogram auto edges", g.histogram(v, 5)[1], np.histogram(v, 5)[1])
    raises("bad range", lambda: g.histogram(v, 4, (2, 1)))
img = rng.integers(0, 256, (20, 30), dtype=np.uint8)
check("uint8 -> float32", g.map(img, lambda p: 255 - p), (255 - img).astype(np.float32), 0)

for dt in (np.float32, np.float64):
    print("--- N-D,", dt.__name__)
    R = lambda *s: (rng.random(s, dtype=dt) - 0.5)
    for sa, sb in (((3, 4), (4, 5)), ((37, 51), (51, 23)), ((300, 257), (257, 129)), ((5, 2, 7, 9), (2, 9, 4)),
                   ((9,), (9, 3)), ((3, 9), (9,)), ((9,), (9,)), ((1, 1), (1, 1))):
        a, b = R(*sa), R(*sb)
        check(f"matmul {sa}@{sb}", np.asarray(g.matmul(a, b)), np.asarray(np.matmul(a, b)))
    with g.upload(R(2, 20, 30)) as a, g.upload(R(2, 30, 10)) as b, g.matmul(a, b) as c:
        check("matmul buffers", c.read(), a.read() @ b.read())
    a = R(2, 3, 4, 5, 2, 3)
    for perm in (None, (0, 2, 1, 3, 5, 4), (5, 0, 1, 2, 3, 4)):
        check(f"transpose {perm}", g.transpose(a, perm), np.transpose(a, perm), 0)
    a, b = R(3, 4, 5), R(4, 5, 6)
    check("tensordot", g.tensordot(a, b), np.tensordot(a, b))
    check("tensordot axes", g.tensordot(a, b, ([1], [0])), np.tensordot(a, b, ([1], [0])))
    check("outer", g.outer(a[0, 0], b[0, 0]), np.outer(a[0, 0], b[0, 0]))
    check("norm", np.array(g.norm(a)), np.array(np.linalg.norm(a)))
    v = R(2, 3, 2, 3, 2, 3)
    check("6D stencil", g.stencil(v, lambda x: x[1, 0, 0, 0, 0, 0] + x[0, 0, 0, 0, 0, -1], boundary="wrap"), np.roll(v, -1, 0) + np.roll(v, 1, 5))
    check("6D coord", g.map(v, lambda x: coord(0) * 10 + coord(4)), (np.indices(v.shape)[0] * 10 + np.indices(v.shape)[4]).astype(dt))
    a, b = R(4, 1, 5), R(3, 1)
    check("broadcast", g.zip_with(a, b, lambda p, q: p * q), a * b)
    for n in (1, 2, 8, 1024):
        z = R(3, n) + 1j * R(3, n)
        z = z.astype(np.complex64 if dt == np.float32 else np.complex128)
        check(f"fft {n}", g.fft(z), np.fft.fft(z).astype(z.dtype))
        check(f"ifft {n}", g.ifft(g.fft(z)), z)
    raises("fft length", lambda: g.fft(R(6)))

for dt in (np.float32, np.float64):
    print("--- GPU arrays,", dt.__name__)
    x, y = rng.random((20, 30), dtype=dt), rng.random((20, 30), dtype=dt)
    a, b = g.array(x), g.array(y)
    r = np.sqrt(a * a + b ** 2) * 2 - 1 / (b + 1)
    want = np.sqrt(x * x + y ** 2) * 2 - 1 / (y + 1)
    before = g.stats()["dispatches"]
    check("fused maths", r.numpy(), want)
    check("one kernel", np.array(g.stats()["dispatches"] - before), np.array(1))
    check("numpy on the left", (x + a).numpy(), x + x)
    check("where", g.where(a > b, a, 0.0).numpy(), np.where(x > y, x, dt(0)))
    check("sum", np.array((a * b).sum()), np.array((x * y).astype(float).sum()))
    check("mean axis", (a + 1).mean(axis=0).numpy(), (x + 1).mean(axis=0))
    check("matmul T", (a @ b.T).numpy(), x @ y.T)
    check("matrix @ vector", np.asarray(a @ y[0]), x @ y[0])
    c, w = a, x
    for i in range(700):
        c, w = c * dt(0.999) + b, w * dt(0.999) + y
    check("long chain", c.numpy(), w, 1e-3)
    acc, w = a, x
    for i in range(20):
        v = rng.random((20, 30), dtype=dt); acc, w = acc + g.array(v), w + v
    check("many inputs", acc.numpy(), w)
    check("inputs unchanged", a.numpy(), x, 0)
    for k in (2.0, 3.0, 4.5):
        check(f"new constant {k}", g.map(x, lambda v: v * k), x * dt(k))
    raises("array shapes", lambda: a + g.array(x[:3]))
    raises("array truth", lambda: bool(a > 0))

for dt in (np.float32, np.float64):
    print("--- slicing,", dt.__name__)
    x = rng.random((6, 7, 8), dtype=dt)
    a = g.array(x)
    for key in (2, -1, slice(1, 5), (slice(None), 3), (slice(None, None, -1), slice(1, 7, 2), -2), (..., 0), (1, ..., slice(6, 1, -2))):
        check(f"slice {key}", a[key].numpy(), x[key], 0)
    check("one element", np.array(a[1, 2, 3]), np.array(x[1, 2, 3], float), 0)
    w, b = x.copy(), g.array(x)
    pending = b * 2
    for key, value in (((slice(1, 4), slice(None, None, 2)), 5.0), (0, x[1]), ((..., -1), x[..., 0]), ((2, 3, 4), 9.0)):
        b[key] = value
        w[key] = value
    check("assignment", b.numpy(), w, 0)
    check("pending expression keeps old values", pending.numpy(), x * 2, 0)
    check("reshape", a.reshape(-1, 4).numpy(), x.reshape(-1, 4), 0)
    for ax in (0, 1, -1):
        check(f"concatenate {ax}", g.concatenate([a, x], ax).numpy(), np.concatenate([x, x], ax), 0)
        check(f"stack {ax}", g.stack([a, x], ax).numpy(), np.stack([x, x], ax), 0)
    check("heat via slices", ((a[2:] + a[:-2]) * 0.5).numpy(), (x[2:] + x[:-2]) * dt(0.5))
    raises("index range", lambda: a[9])
    raises("float index", lambda: a[g.array(x)])

for dt in (np.float32, np.float64):
    print("--- masks and index lists,", dt.__name__)
    x = rng.random((6, 7), dtype=dt)
    a = g.array(x)
    keys = {"mask": x > 0.5, "list": [4, 0, 0, -1], "pair": ([1, 2, 3], [0, 3, 6]), "column list": (slice(None), [5, 1]),
            "row mask": x[:, 0] > 0.5, "new axis": (None, 2), "2D indices": np.array([[0, 1], [2, 3]])}
    for name, key in keys.items():
        check(f"read {name}", np.asarray(a[key]), x[key], 0)
        w, b = x.copy(), g.array(x)
        w[key] = 7.0
        b[key] = 7.0
        check(f"write {name}", b.numpy(), w, 0)
    w, b = x.copy(), g.array(x)
    w[[1, 1, 2]] = x[[3, 4, 5]]
    b[[1, 1, 2]] = x[[3, 4, 5]]
    check("repeated index takes last", b.numpy(), w, 0)
    check("GPU mask", a[a > 0.5].numpy(), x[x > 0.5], 0)
    check("combined mask", a[(a > 0.2) & ~(a > 0.8)].numpy(), x[(x > 0.2) & ~(x > 0.8)], 0)
    check("or mask", a[(a < 0.2) | (a > 0.8)].numpy(), x[(x < 0.2) | (x > 0.8)], 0)
    check("index array from GPU", a[g.array(np.array([2.0, 0.0], dt))].numpy(), x[[2, 0]], 0)
    check("empty result", a[x > 2], x[x > 2], 0)
    check("source unchanged", a.numpy(), x, 0)
    raises("list out of range", lambda: a[[9]])
    raises("wrong mask shape", lambda: a[np.ones((2, 2), bool)])

for dt in (np.float32, np.float64):
    print("--- array helpers,", dt.__name__)
    x = rng.random((5, 6), dtype=dt) - 0.5
    a = g.array(x)
    check("zeros", g.zeros((2, 3), dt).numpy(), np.zeros((2, 3), dt), 0)
    check("ones", g.ones(4, dt).numpy(), np.ones(4, dt), 0)
    check("full", g.full((2, 2), 3.5, dt).numpy(), np.full((2, 2), 3.5, dt), 0)
    check("arange", g.arange(2, 11, 3, dtype=dt).numpy(), np.arange(2, 11, 3, dtype=dt))
    check("linspace", g.linspace(-1, 1, 9, dtype=dt).numpy(), np.linspace(-1, 1, 9, dtype=dt))
    check("eye", g.eye(3, 5, dtype=dt).numpy(), np.eye(3, 5, dtype=dt), 0)
    for ax in (None, 0, -1):
        check(f"roll {ax}", g.roll(a, 7, ax).numpy(), np.roll(x, 7, ax), 0)
        check(f"flip {ax}", a.flip(ax).numpy(), np.flip(x, ax), 0)
    check("pad", g.pad(a, ((1, 0), (2, 3)), 9.0).numpy(), np.pad(x, ((1, 0), (2, 3)), constant_values=9.0), 0)
    check("diff", g.diff(a, 0).numpy(), np.diff(x, axis=0))
    check("diag", g.diag(a).numpy(), np.diag(x), 0)
    check("diag matrix", g.diag(x[0]).numpy(), np.diag(x[0]), 0)
    check("trace", np.array(g.trace(a)), np.array(float(np.trace(x))))
    check("count_nonzero", np.array(g.count_nonzero(a > 0)), np.array(np.count_nonzero(x > 0)))
    check("any all", np.array([a.any(), a.all(), (a > 9).any()]), np.array([True, True, False]), 0)
    check("any axis", (a > 0).any(0).numpy() != 0, (x > 0).any(0), 0)
    check("clip", a.clip(-0.1, 0.2).numpy(), np.clip(x, -0.1, 0.2))
    check("argmax method", a.argmax(1).numpy(), x.argmax(1).astype(dt), 0)
    check("cumsum method", a.cumsum(0).numpy(), x.cumsum(0), 1e-3)
    check("sorted", a.ravel().sorted().numpy(), np.sort(x.ravel()), 0)
    check("np.sum mean max", np.array([np.sum(a), np.mean(a), np.max(a)]), np.array([x.sum(), x.mean(), x.max()], float))

for dt in (np.float32, np.float64):
    print("--- linear equations,", dt.__name__)
    for n in (1, 3, 60):
        m = (rng.random((n, n)) + np.eye(n) * (n / 4 + 1)).astype(dt)[rng.permutation(n)]
        b, bs = rng.random(n, dtype=dt), rng.random((n, 3), dtype=dt)
        check(f"solve vector {n}", g.solve(m, b), np.linalg.solve(m, b), 1e-3)
        check(f"solve matrix {n}", g.solve(m, bs), np.linalg.solve(m, bs), 1e-3)
        check(f"inv {n}", g.inv(m), np.linalg.inv(m), 1e-3)
        check(f"det {n}", np.array(g.det(m) / np.linalg.det(m.astype(float))), np.array(1.0), 1e-3)
    bad = np.array([[1, 2], [2, 4]], dt)
    raises("singular", lambda: g.solve(bad, bad[0]))
    check("singular det", np.array(g.det(bad)), np.array(0.0))
    raises("not square", lambda: g.inv(np.ones((2, 3), dt)))
for i in range(60):  # reused buffers must never leak old values into new results
    n = int(rng.integers(1, 4)) * 1000
    v = rng.random(n, dtype=np.float32)
    if not np.array_equal((g.array(v) + 1).numpy(), v + 1):
        check(f"buffer reuse {i}", np.zeros(1), np.ones(1))
g.release_cache()
check("after release_cache", (g.ones(1000) * 2).numpy(), np.full(1000, 2, np.float32), 0)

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
