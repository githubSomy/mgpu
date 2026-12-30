"""mgpu cookbook: small complete programs.  Run:  python examples/cookbook.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrappers"))
from mgpu import Mgpu

gpu = Mgpu()


def game_of_life():
    """A glider on a wrapping board moves one cell diagonally every 4 steps."""
    board = np.zeros((16, 16), np.float32)
    board[[0, 1, 2, 2, 2], [1, 2, 0, 1, 2]] = 1

    def rule(a):
        n = (a[-1, -1] + a[-1, 0] + a[-1, 1] + a[0, -1] + a[0, 1] + a[1, -1] + a[1, 0] + a[1, 1])
        return (n == 3) | ((n == 2) & a)

    later = gpu.stencil(board, rule, steps=16, boundary="wrap")
    assert np.array_equal(later, np.roll(board, (4, 4), (0, 1)))
    print("life:        glider moved (4, 4) in 16 steps")


def mandelbrot():
    """Two fields for z and one for the escape count, updated together."""
    h, w = 24, 64
    cr = np.tile(np.linspace(-2.1, 0.7, w, dtype=np.float32), (h, 1))
    ci = np.tile(np.linspace(-1.2, 1.2, h, dtype=np.float32)[:, None], (1, w))

    def step(x, y, count, a, b):
        inside = x * x + y * y <= 4
        return (where(inside, x * x - y * y + a, x),
                where(inside, 2 * x * y + b, y),
                count + inside)

    zero = np.zeros_like(cr)
    _, _, count = gpu.iterate((zero, zero, zero), step, steps=40, y=(cr, ci))
    shades = np.array(list(" .:-=+*#%@"))
    for row in (count / 40 * 9).astype(int)[::2]:
        print("".join(shades[row]))


def blur_and_edges():
    image = np.zeros((64, 64), np.float32)
    image[16:48, 16:48] = 255
    smooth = gpu.convolve(image, np.ones((5, 5)) / 25, boundary="clamp")
    edges = gpu.stencil(smooth, lambda p: abs(p[0, 1] - p[0, -1]) + abs(p[1, 0] - p[-1, 0]))
    print(f"filters:     edge strength {edges.max():.0f}, flat area {edges[32, 32]:.0f}")


def linear_regression():
    """Gradient descent written with GPU arrays."""
    x = gpu.random((2000, 3), seed=1)
    true = np.array([[2.0], [-1.0], [0.5]], np.float32)
    y = x @ gpu.array(true)
    weights = gpu.zeros((3, 1))
    for _ in range(300):
        error = x @ weights - y
        weights = (weights - (x.T @ error) * (0.5 / 2000 * 2)).eval()
    print("regression: ", weights.numpy().ravel().round(2), "(true", true.ravel(), ")")


def xor_network():
    """A two-layer neural network trained from scratch."""
    x = gpu.array(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32))
    y = gpu.array(np.array([[0], [1], [1], [0]], np.float32))
    w1 = gpu.random((2, 8), seed=2) * 2 - 1
    w2 = gpu.random((8, 1), seed=3) * 2 - 1
    w1, w2 = gpu.array(w1), gpu.array(w2)
    b1, b2 = gpu.zeros((4, 8)), gpu.zeros((4, 1))
    ones = gpu.ones((4, 4))
    for _ in range(1500):
        hidden = np.tanh(x @ w1 + b1).eval()
        out = (1 / (1 + np.exp(-(hidden @ w2 + b2)))).eval()
        d_out = (out - y).eval()
        d_hidden = ((d_out @ w2.T) * (1 - hidden * hidden)).eval()
        w2 = (w2 - (hidden.T @ d_out) * 0.3).eval()
        w1 = (w1 - (x.T @ d_hidden) * 0.3).eval()
        b2 = (b2 - (ones @ d_out) * 0.3).eval()
        b1 = (b1 - (ones @ d_hidden) * 0.3).eval()
    print("xor:        ", out.numpy().ravel().round(2))


def kmeans():
    """Find two clusters of points."""
    pts = gpu.random((3000, 2), seed=4)
    pts[1500:] += 3
    centres = pts[[0, -1]].copy()
    points = gpu.array(pts)
    for _ in range(5):
        px, py = points[:, 0], points[:, 1]
        d = gpu.stack([(px - cx) ** 2 + (py - cy) ** 2 for cx, cy in centres.tolist()])
        label = d.argmin(axis=0)
        for k in range(2):
            mine = (label == k).eval()
            n = mine.sum()
            centres[k] = [(px * mine).sum() / n, (py * mine).sum() / n]
    print("k-means:     centres", centres.round(1).tolist())


def equations():
    a = np.array([[4, 1, 0], [1, 3, 1], [0, 1, 2]], np.float32)
    b = np.array([1, 2, 3], np.float32)
    x = gpu.solve(a, b)
    print("solve:      ", x.round(4), "residual", round(float(np.abs(a @ x - b).max()), 6))


if __name__ == "__main__":
    print("device:", gpu.device)
    for demo in (game_of_life, mandelbrot, blur_and_edges, linear_regression, xor_network, kmeans, equations):
        demo()
