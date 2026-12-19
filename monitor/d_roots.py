"""الحلقة D (المحاضرة 5): إيجاد الجذور ونقطة القرار.

السؤال: عند أي قيمة يصل النظام إلى الحد؟  نحل f(t) = T(t) - limit = 0
"""
import math
from typing import NamedTuple


class RootResult(NamedTuple):
    root: float
    iterations: int
    error_bound: float
    method: str


def bisection(f, a, b, tol=1e-8, max_iter=200):
    """التنصيف. يشترط تغيّر إشارة f على [a,b]. الخطأ <= (b-a)/2^n."""
    if not (math.isfinite(a) and math.isfinite(b)) or a >= b:
        raise ValueError("need finite a < b | يجب a < b")
    if tol <= 0:
        raise ValueError("tol must be positive")
    fa, fb = f(a), f(b)
    if fa == 0:
        return RootResult(a, 0, 0.0, "bisection")
    if fb == 0:
        return RootResult(b, 0, 0.0, "bisection")
    if fa * fb > 0:
        raise ValueError("no sign change on [a,b]: bisection invalid | لا يوجد تغيّر إشارة")
    n = 0
    while (b - a) / 2.0 > tol:
        n += 1
        if n > max_iter:
            raise RuntimeError("bisection did not converge")
        c = (a + b) / 2.0
        fc = f(c)
        if fc == 0:
            return RootResult(c, n, 0.0, "bisection")
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return RootResult((a + b) / 2.0, n, (b - a) / 2.0, "bisection")


def newton(f, df, x0, tol=1e-10, max_iter=50):
    """نيوتن-رافسون: x_{n+1} = x_n - f/f'. يفشل إذا اقتربت f' من الصفر."""
    if tol <= 0:
        raise ValueError("tol must be positive")
    if not math.isfinite(x0):
        raise ValueError("x0 must be finite")
    x = x0
    for n in range(1, max_iter + 1):
        d = df(x)
        if abs(d) < 1e-14:
            raise ValueError("derivative ~ 0: Newton fails | المشتقة صفر")
        step = f(x) / d
        x -= step
        if abs(step) < tol:
            return RootResult(x, n, abs(step), "newton")
    raise RuntimeError("newton did not converge")


def plot_roots(f, root, limit, a, b, path, hist_bis=None, hist_newton=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ts = np.linspace(a, b, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ts, [f(t) + limit for t in ts], label="Model T(t)")
    ax.axhline(limit, color="r", ls="--", label=f"Limit {limit:g} °C")
    ax.plot(root, limit, "ko", ms=8, label=f"Decision point t*={root:.3f} min")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Loop D: when does the CPU reach the limit?")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
