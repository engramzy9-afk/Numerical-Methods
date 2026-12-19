"""الحلقة E (المحاضرة 6): الفروق المحدودة ومعدل التغير.

السؤال: كم سرعة التغير الآن؟  (°C/min)
"""
import math
import numpy as np


def _check_h(h):
    if not isinstance(h, (int, float, np.floating)) or not math.isfinite(h) or h <= 0:
        raise ValueError("h must be a positive finite number | h يجب أن تكون موجبة")


def forward_diff(f, x, h):
    """(f(x+h)-f(x))/h : خطؤها O(h)."""
    _check_h(h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """(f(x)-f(x-h))/h : خطؤها O(h)."""
    _check_h(h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """(f(x+h)-f(x-h))/(2h) : خطؤها O(h^2)."""
    _check_h(h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_diff(f, x, h):
    """(f(x+h)-2f(x)+f(x-h))/h^2 : خطؤها O(h^2)."""
    _check_h(h)
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)


def derivative_from_data(t, y):
    """مشتقة سلسلة قياسات متساوية التباعد: أمامي في البداية، مركزي في الوسط، خلفي في النهاية."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.shape != y.shape or len(t) < 3:
        raise ValueError("need >= 3 matching points")
    d = np.diff(t)
    if np.any(d <= 0) or np.max(np.abs(d - d[0])) > 1e-9:
        raise ValueError("data must be uniformly spaced with increasing t")
    h = d[0]
    out = np.empty_like(y)
    out[0] = (y[1] - y[0]) / h
    out[-1] = (y[-1] - y[-2]) / h
    out[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    return out


def h_effect_table(f, df_exact, d2f_exact, x, hs):
    """جدول أثر h: الخطأ المطلق لكل طريقة مقارنةً بالقيمة الدقيقة."""
    rows = []
    for h in hs:
        _check_h(h)
        rows.append({
            "h": h,
            "forward_err": abs(forward_diff(f, x, h) - df_exact(x)),
            "backward_err": abs(backward_diff(f, x, h) - df_exact(x)),
            "central_err": abs(central_diff(f, x, h) - df_exact(x)),
            "second_err": abs(second_diff(f, x, h) - d2f_exact(x)),
        })
    return rows


def plot_h_study(f, df_exact, x, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.logspace(-14, 0, 57)
    fw = [abs(forward_diff(f, x, h) - df_exact(x)) for h in hs]
    ce = [abs(central_diff(f, x, h) - df_exact(x)) for h in hs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hs, fw, "o-", ms=3, label="Forward  O(h)")
    ax.loglog(hs, np.maximum(ce, 1e-18), "s-", ms=3, label="Central  O(h²)")
    ax.set_xlabel("step h")
    ax.set_ylabel("|error| in dT/dt")
    ax.set_title("Loop E: truncation (right) vs rounding (left)")
    ax.grid(alpha=.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
