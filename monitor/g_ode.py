"""الحلقة G (المحاضرة 8): محاكاة التغير الزمني (ODE) والتوقع.

السؤال: كيف سيتغير النظام لاحقا؟   dT/dt = k (T_inf - T)
"""
import math
import numpy as np


def _steps(t0, t_end, h):
    if not all(math.isfinite(v) for v in (t0, t_end, h)):
        raise ValueError("t0, t_end, h must be finite")
    if h <= 0:
        raise ValueError("h must be positive | h موجبة")
    if t_end <= t0:
        raise ValueError("t_end must be greater than t0")
    n = int(round((t_end - t0) / h))
    if n < 1 or abs(n * h - (t_end - t0)) > 1e-9 * max(1.0, t_end - t0):
        raise ValueError("h must divide (t_end - t0) exactly | h لا تقسم الفترة")
    return n


def euler_solve(f, t0, y0, t_end, h):
    """أويلر: y_{n+1} = y_n + h f(t_n, y_n).  خطأ كلي O(h). يعيد المسار كاملا."""
    n = _steps(t0, t_end, h)
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4_solve(f, t0, y0, t_end, h):
    """رانج-كوتا الرابعة (RK4). خطأ كلي O(h^4). يعيد المسار كاملا."""
    n = _steps(t0, t_end, h)
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def compare_with_exact(solver, f, exact, t0, y0, t_end, h):
    t, y = solver(f, t0, y0, t_end, h)
    err = np.abs(y - exact(t))
    return {"h": h, "steps": len(t) - 1, "final_value": float(y[-1]),
            "final_error": float(err[-1]), "max_error": float(err.max())}


def plot_ode(results, exact, path, t0, t_end, limit):
    """results: dict name -> (t, y)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = np.linspace(t0, t_end, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(ts, exact(ts), "k-", lw=2, label="Exact")
    for name, (t, y) in results.items():
        ax1.plot(t, y, ".", ms=3, label=name)
        ax2.semilogy(t, np.maximum(np.abs(y - exact(t)), 1e-17), label=name)
    ax1.axhline(limit, color="r", ls="--", label=f"Limit {limit:g} °C")
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_title("Loop G: ODE forecast")
    ax1.grid(alpha=.3)
    ax1.legend(fontsize=7)
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("|error| (°C)")
    ax2.set_title("Error vs exact solution")
    ax2.grid(alpha=.3, which="both")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
