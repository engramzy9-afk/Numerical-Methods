"""الحلقة A (المحاضرة 1): قياس الثقة - جمع البيانات وتنظيفها وتقرير الخطأ.

السؤال: هل نعتمد على القراءة؟ وما نسبة خطئها؟
المسلسل: درجة حرارة معالج (CPU) سيرفر بعد بدء حمل ثقيل (°C) كل دقيقة (min).
"""
import csv
import math
import numpy as np

# معاملات النظام الحقيقي المستخدم في التوليد (معروفة لنا فقط لأن البيانات مولّدة)
T_AMB = 25.0     # °C حرارة الغرفة/بداية التشغيل
T_INF = 85.0     # °C الحرارة النهائية تحت الحمل الكامل
K_TRUE = 0.05    # 1/min ثابت التسخين الحقيقي


def true_temperature(t):
    """الحل الحقيقي: T(t) = T_inf - (T_inf - T_amb) * exp(-k t)."""
    t = np.asarray(t, dtype=float)
    return T_INF - (T_INF - T_AMB) * np.exp(-K_TRUE * t)


def generate_series(n=51, dt=1.0, noise=0.02, seed=42,
                    missing_index=20, known_error_index=30, known_error=0.04):
    """يولّد سلسلة قياسات: ضوضاء 2%، قيمة ناقصة، وقراءة بخطأ معروف 4%.

    يعيد (t, truth, raw) حيث raw فيها NaN مكان القيمة الناقصة.
    """
    if n < 40:
        raise ValueError("n must be >= 40 | عدد النقاط لا يقل عن 40")
    if dt <= 0:
        raise ValueError("dt must be positive | الخطوة موجبة")
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    truth = true_temperature(t)
    measured = truth * (1.0 + noise * rng.standard_normal(n))
    measured[known_error_index] = truth[known_error_index] * (1.0 + known_error)
    raw = np.round(measured, 2)          # دقة الحساس 0.01 °C (Rounding)
    raw[missing_index] = np.nan          # قيمة ناقصة
    return t, truth, raw


def clean_series(t, raw):
    """ينظّف السلسلة: يملأ كل قيمة ناقصة بمتوسط جارتيها ويعيد علامة imputed.

    تعديل يدوي موثّق: لا يُسمح بنقص في أول/آخر نقطة أو نقصين متتاليين.
    """
    t = np.asarray(t, float)
    y = np.asarray(raw, float).copy()
    if t.shape != y.shape:
        raise ValueError("t and y must have the same length")
    imputed = np.zeros(len(y), dtype=int)
    for i in np.where(np.isnan(y))[0]:
        if i == 0 or i == len(y) - 1 or np.isnan(y[i - 1]) or np.isnan(y[i + 1]):
            raise ValueError("cannot impute edge/consecutive missing values")
        y[i] = round((y[i - 1] + y[i + 1]) / 2.0, 2)
        imputed[i] = 1
    return t, y, imputed


def validate_dataset(t, y, min_points=40, rel_tol=1e-9):
    """شروط قبول البيانات: 40 نقطة على الأقل، تباعد موحّد، قيم منتهية."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) != len(y):
        raise ValueError("t and y lengths differ")
    if len(t) < min_points:
        raise ValueError(f"need at least {min_points} points | النقاط أقل من {min_points}")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("dataset contains NaN/inf")
    d = np.diff(t)
    if np.any(d <= 0):
        raise ValueError("t must be strictly increasing")
    if np.max(np.abs(d - d[0])) > rel_tol * max(1.0, abs(d[0])):
        raise ValueError("non-uniform spacing | التباعد غير موحد")
    return True


def save_csv(path, t, y, imputed=None):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if imputed is None:
            w.writerow(["t_min", "temp_c"])
            for a, b in zip(t, y):
                w.writerow([f"{a:g}", "" if math.isnan(b) else f"{b:.2f}"])
        else:
            w.writerow(["t_min", "temp_c", "imputed"])
            for a, b, c in zip(t, y, imputed):
                w.writerow([f"{a:g}", f"{b:.2f}", int(c)])


def load_data(path):
    """يقرأ data.csv ويعيد (t, y, imputed)."""
    t, y, imp = [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["t_min"]))
            y.append(float(row["temp_c"]) if row["temp_c"] != "" else float("nan"))
            imp.append(int(row.get("imputed", 0) or 0))
    return np.array(t), np.array(y), np.array(imp)


def report_error(measured, true_value, tolerance_pct=5.0):
    """تقرير الخطأ: مطلق، نسبي، نسبة مئوية، وقرار القبول.

    absolute = |measured - true|
    relative = absolute / |true|
    percent  = relative * 100
    accepted = percent <= tolerance_pct
    """
    for name, v in (("measured", measured), ("true_value", true_value),
                    ("tolerance_pct", tolerance_pct)):
        if not isinstance(v, (int, float, np.floating, np.integer)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number")
    if true_value == 0:
        raise ValueError("true_value = 0: relative error undefined | القيمة الحقيقية صفر")
    if tolerance_pct <= 0:
        raise ValueError("tolerance must be positive | التفاوت موجب")
    absolute = abs(measured - true_value)
    relative = absolute / abs(true_value)
    percent = relative * 100.0
    return {"absolute_error": absolute, "relative_error": relative,
            "percent_error": percent, "tolerance_pct": tolerance_pct,
            "accepted": bool(percent <= tolerance_pct)}


def plot_data(t, y, truth, imputed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, truth, "--", color="gray", label="True curve (generator)")
    ax.plot(t, y, "o", ms=4, label="Measured CPU temperature")
    m = np.asarray(imputed) == 1
    ax.plot(t[m], y[m], "s", color="red", ms=8, label="Imputed (missing) value")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Loop A: cleaned dataset")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
