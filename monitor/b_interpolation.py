"""الحلقة B (المحاضرة 3): الاستيفاء الخطي وتقدير قيمة ناقصة.

السؤال: ما القيمة الناقصة بين قراءتين؟
"""
from typing import NamedTuple
import numpy as np


class InterpResult(NamedTuple):
    value: float
    kind: str            # "interpolation" أو "extrapolation"
    x0: float            # بداية القطعة المستخدمة
    x1: float            # نهاية القطعة المستخدمة
    error_estimate: float  # تقدير الخطأ: |M2/2 * (x-x0)(x-x1)|
    confidence: str      # high / low


def _local_m2(x, y, i):
    """تقدير |f''| من الفروق المقسومة الثانية حول القطعة i."""
    n = len(x)
    if n < 3:
        return 0.0
    best = 0.0
    for j in range(max(1, i - 1), min(n - 2, i + 2) + 1):
        f01 = (y[j] - y[j - 1]) / (x[j] - x[j - 1])
        f12 = (y[j + 1] - y[j]) / (x[j + 1] - x[j])
        best = max(best, abs(2.0 * (f12 - f01) / (x[j + 1] - x[j - 1])))
    return best


def interpolate(x, y, xq):
    """استيفاء خطي بين أقرب نقطتين. خارج المدى = استقراء (Extrapolation).

    يرفض: تكرار x، اختلاف الأطوال، أقل من نقطتين، قيم غير منتهية.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points | نقطتان على الأقل")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.isfinite(xq)):
        raise ValueError("NaN/inf not allowed")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        raise ValueError("duplicate x values | تكرار قيم x")

    inside = x[0] <= xq <= x[-1]
    if inside:
        i = min(int(np.searchsorted(x, xq, side="right")) - 1, len(x) - 2)
    elif xq < x[0]:
        i = 0
    else:
        i = len(x) - 2
    x0, x1 = x[i], x[i + 1]
    value = y[i] + (y[i + 1] - y[i]) / (x1 - x0) * (xq - x0)
    err = 0.5 * _local_m2(x, y, i) * abs((xq - x0) * (xq - x1))
    return InterpResult(float(value), "interpolation" if inside else "extrapolation",
                        float(x0), float(x1), float(err), "high" if inside else "low")


def plot_interpolation(x, y, xq_in, res_in, xq_out, res_out, truth_fn, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.linspace(min(x), max(xq_out, max(x)) + 1, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, truth_fn(xs), "--", color="gray", label="True curve")
    ax.plot(x, y, ".", color="C0", label="Data used")
    ax.plot(xq_in, res_in.value, "go", ms=9, label=f"Interpolated t={xq_in:g}")
    ax.plot(xq_out, res_out.value, "r^", ms=10, label=f"Extrapolated t={xq_out:g}")
    ax.plot(xq_out, float(truth_fn(xq_out)), "k*", ms=11, label="True value at extrapolation")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Loop B: interpolation vs extrapolation")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
