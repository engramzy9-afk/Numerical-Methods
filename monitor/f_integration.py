"""الحلقة F (المحاضرة 7): التكامل والقيمة المتراكمة.

السؤال: كم الحمل الحراري المتراكم؟   Load = ∫ (T(t) - T_ref) dt   [°C·min]
"""
import numpy as np


def _prep(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("NaN/inf not allowed")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    return x, y


def trapz(x, y):
    """قاعدة شبه المنحرف (تعمل مع تباعد غير منتظم). الخطأ O(h^2)."""
    x, y = _prep(x, y)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def simpson(x, y):
    """قاعدة سيمبسون 1/3. تشترط تباعدا موحدا وعدد فترات زوجي. الخطأ O(h^4)."""
    x, y = _prep(x, y)
    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError(f"Simpson needs an even number of intervals, got {n} | عدد الفترات فردي")
    d = np.diff(x)
    if np.max(np.abs(d - d[0])) > 1e-9 * max(1.0, abs(d[0])):
        raise ValueError("Simpson needs uniformly spaced x | التباعد غير موحد")
    h = d[0]
    return float(h / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2])))


def thermal_load(t, temp, t_ref, method="simpson"):
    """الحمل الحراري المتراكم بوحدة °C·min (درجات × دقائق)."""
    excess = np.asarray(temp, float) - t_ref
    return simpson(t, excess) if method == "simpson" else trapz(t, excess)


def plot_integration(t, temp, t_ref, path, trap_val, simp_val, exact_val):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, temp, "o-", ms=3)
    ax.fill_between(t, t_ref, temp, alpha=.25, label="Accumulated load")
    ax.axhline(t_ref, color="k", lw=.8)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Loop F: thermal load  ∫(T - T_ref) dt")
    ax.text(0.45, 0.12, f"Trapezoid = {trap_val:.2f} °C·min\nSimpson   = {simp_val:.2f} °C·min\n"
            f"Exact      = {exact_val:.2f} °C·min", transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="w"))
    ax.grid(alpha=.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
