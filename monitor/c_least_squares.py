"""الحلقة C (المحاضرة 4): المربعات الصغرى والاتجاه.

النموذج: y = a + b*x   (a = التقاطع، b = الميل)
الصيغ المغلقة (Normal Equations):
    b = Sxy / Sxx ,  a = ybar - b*xbar
"""
from typing import NamedTuple
import numpy as np


class LineFit(NamedTuple):
    a: float
    b: float
    y_pred: np.ndarray
    residuals: np.ndarray
    sse: float


def line_fit(x, y):
    """خط المربعات الصغرى. يرفض: x ثابتة، أطوال مختلفة، أقل من نقطتين، NaN."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points | نقطتان على الأقل")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("NaN/inf not allowed")
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    if sxx == 0:
        raise ValueError("all x values are equal: slope undefined | قيم x ثابتة")
    b = float(np.sum((x - xm) * (y - ym)) / sxx)
    a = float(ym - b * xm)
    y_pred = a + b * x
    res = y - y_pred
    return LineFit(a, b, y_pred, res, float(np.sum(res ** 2)))


def r_squared(y, y_pred):
    y = np.asarray(y, float)
    sst = np.sum((y - y.mean()) ** 2)
    if sst == 0:
        return 1.0
    return float(1.0 - np.sum((y - np.asarray(y_pred, float)) ** 2) / sst)


def plot_fit(x, y, fit, path, title, ylabel, slope_text):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(x, y, "o", ms=4, label="Observations")
    ax1.plot(x, fit.y_pred, "r-", label=f"Fit: y={fit.a:.3f}+{fit.b:.4f}x")
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)
    ax1.grid(alpha=.3)
    ax1.legend(fontsize=8)
    ax1.text(0.03, 0.05, slope_text, transform=ax1.transAxes, fontsize=8,
             bbox=dict(boxstyle="round", fc="w", alpha=.8))
    ax2.axhline(0, color="k", lw=.8)
    ax2.plot(x, fit.residuals, "o", ms=4, color="C3")
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Residual")
    ax2.set_title(f"Residuals (SSE={fit.sse:.3f})")
    ax2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
