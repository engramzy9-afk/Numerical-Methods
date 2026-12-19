"""الحلقة H: التكامل والتشغيل - يربط الحلقات السبع على نفس البيانات.

التشغيل:  python main.py
المخرجات: outputs/results.json  +  outputs/results.txt  +  outputs/figures/*.png
"""
import json
import math
import os
import numpy as np

from monitor import (a_data, b_interpolation as B, c_least_squares as C,
                     d_roots as D, e_differences as E, f_integration as F, g_ode as G)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FIG = os.path.join(OUT, "figures")
LIMIT_C = 70.0        # °C حد الخدمة (Throttle)
T_AMB = 25.0          # °C حرارة الغرفة (مرجع الحمل الحراري)
T_INF = 85.0          # °C الحرارة النهائية تحت الحمل الكامل (من مواصفات المعالج)

LOG = []


def say(msg=""):
    print(msg)
    LOG.append(msg)


def run(save=True):
    os.makedirs(FIG, exist_ok=True)
    R = {}   # كل النتائج

    # ------------------------------------------------------------ A
    say("=" * 70)
    say("LOOP A - Data trust (Lecture 1)")
    t, y, imputed = a_data.load_data(os.path.join(HERE, "data", "data.csv"))
    a_data.validate_dataset(t, y)
    truth = a_data.true_temperature(t)
    say(f"points={len(t)}  dt={t[1]-t[0]:g} min  imputed={int(imputed.sum())}")
    k = 30
    ea = a_data.report_error(float(y[k]), float(truth[k]), 5.0)
    eb = a_data.report_error(float(y[k]), float(truth[k]), 3.0)
    say(f"reading t={t[k]:g}: measured={y[k]:.2f} true={truth[k]:.2f} "
        f"abs={ea['absolute_error']:.3f} C  rel={ea['relative_error']:.4f}  "
        f"pct={ea['percent_error']:.2f}%")
    say(f"  tolerance 5% -> accepted={ea['accepted']} ; tolerance 3% -> accepted={eb['accepted']}")
    a_data.plot_data(t, y, truth, imputed, os.path.join(FIG, "fig_a_data.png"))
    R["A"] = {"n": len(t), "reading_t": float(t[k]), "measured": float(y[k]),
              "true": float(truth[k]), "report_5pct": ea, "report_3pct": eb}

    # ------------------------------------------------------------ B
    say("=" * 70)
    say("LOOP B - Missing value (Lecture 3)")
    i_miss = int(np.where(imputed == 1)[0][0])
    mask = np.arange(len(t)) != i_miss
    rin = B.interpolate(t[mask], y[mask], t[i_miss])
    true_in = float(truth[i_miss])
    x_out = 52.0
    rout = B.interpolate(t, y, x_out)
    true_out = float(a_data.true_temperature(x_out))
    say(f"inside  t={t[i_miss]:g}: est={rin.value:.3f} true={true_in:.3f} "
        f"|err|={abs(rin.value-true_in):.3f} bound~{rin.error_estimate:.3f} [{rin.kind}, {rin.confidence}]")
    say(f"outside t={x_out:g}: est={rout.value:.3f} true={true_out:.3f} "
        f"|err|={abs(rout.value-true_out):.3f} bound~{rout.error_estimate:.3f} [{rout.kind}, {rout.confidence}]")
    R["B"] = {"t_in": float(t[i_miss]), "est_in": rin.value, "true_in": true_in,
              "err_in": abs(rin.value - true_in), "bound_in": rin.error_estimate,
              "t_out": x_out, "est_out": rout.value, "true_out": true_out,
              "err_out": abs(rout.value - true_out), "bound_out": rout.error_estimate}
    B.plot_interpolation(t[mask], y[mask], float(t[i_miss]), rin, x_out, rout,
                         a_data.true_temperature, os.path.join(FIG, "fig_b_interpolation.png"))

    # ------------------------------------------------------------ C
    say("=" * 70)
    say("LOOP C - Trend (Lecture 4)")
    fit_all = C.line_fit(t, y)
    r2_all = C.r_squared(y, fit_all.y_pred)
    last = slice(len(t) - 10, len(t))
    fit_last = C.line_fit(t[last], y[last])
    say(f"global fit : T = {fit_all.a:.3f} + {fit_all.b:.4f}*t  [slope C/min] SSE={fit_all.sse:.2f} R2={r2_all:.4f}")
    say(f"last 10 pts: slope={fit_last.b:.4f} C/min  SSE={fit_last.sse:.2f}")
    # خطّية النموذج الأسّي: ln(T_inf - T) = ln(c) - k t   (نستخدم النقاط t<=30 لأن الضوضاء قرب T_inf تُضخَّم)
    use = (t <= 30)
    fit_log = C.line_fit(t[use], np.log(T_INF - y[use]))
    k_est = -fit_log.b
    c_est = math.exp(fit_log.a)
    say(f"log-linear fit (t<=30): k = {k_est:.5f} 1/min (true {a_data.K_TRUE}),  c = {c_est:.3f} C")
    R["C"] = {"a": fit_all.a, "b": fit_all.b, "sse": fit_all.sse, "r2": r2_all,
              "slope_last10": fit_last.b, "sse_last10": fit_last.sse,
              "k_est": k_est, "c_est": c_est, "sse_log": fit_log.sse}
    C.plot_fit(t, y, fit_all, os.path.join(FIG, "fig_c_fit.png"),
               "Loop C: global linear trend", "Temperature (°C)",
               f"slope = {fit_all.b:.3f} °C/min\n(average heating rate)")

    # النموذج المستمر المبني من بيانات الحلقة C - يستخدمه D و E و G
    def model(tt):
        return T_INF - c_est * np.exp(-k_est * tt)

    def dmodel(tt):
        return k_est * c_est * np.exp(-k_est * tt)

    def d2model(tt):
        return -k_est ** 2 * c_est * np.exp(-k_est * tt)

    # ------------------------------------------------------------ D
    say("=" * 70)
    say(f"LOOP D - Decision point: T(t) = {LIMIT_C:g} C (Lecture 5)")
    f = lambda tt: float(model(tt)) - LIMIT_C
    df = lambda tt: float(dmodel(tt))
    try:
        D.bisection(f, 0.0, 5.0)
        bad = "accepted (unexpected)"
    except ValueError as e:
        bad = f"REJECTED: {e}"
    say(f"invalid interval [0,5]: {bad}")
    rb = D.bisection(f, 0.0, 60.0, tol=1e-8)
    rn = D.newton(f, df, 10.0, tol=1e-10)
    # فحص مستقل من القياسات: أول عبور للحد بالاستيفاء الخطي
    i = int(np.argmax(y >= LIMIT_C))
    t_data = float(t[i - 1] + (LIMIT_C - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))
    t_true = -math.log((T_INF - LIMIT_C) / (T_INF - a_data.T_AMB)) / a_data.K_TRUE
    say(f"bisection: t*={rb.root:.6f} min  iterations={rb.iterations}  error<={rb.error_bound:.2e}")
    say(f"newton   : t*={rn.root:.6f} min  iterations={rn.iterations}  last step={rn.error_bound:.2e}")
    say(f"first crossing in raw data (linear interp) = {t_data:.3f} min ; true system = {t_true:.3f} min")
    R["D"] = {"limit": LIMIT_C, "invalid_interval": bad, "t_bisection": rb.root, "it_bisection": rb.iterations,
              "t_newton": rn.root, "it_newton": rn.iterations, "t_data": t_data, "t_true": t_true}
    D.plot_roots(f, rb.root, LIMIT_C, 0, 60, os.path.join(FIG, "fig_d_roots.png"))

    # ------------------------------------------------------------ E
    say("=" * 70)
    say("LOOP E - Rate of change (Lecture 6)")
    x0 = 25.0
    hs = [1e-1, 1e-5, 1e-13]
    rows = E.h_effect_table(lambda z: float(model(z)), lambda z: float(dmodel(z)),
                            lambda z: float(d2model(z)), x0, hs)
    say(f"dT/dt exact at t={x0:g} = {float(dmodel(x0)):.6f} C/min ; d2T/dt2 = {float(d2model(x0)):.3e}")
    say("   h        fwd_err     bwd_err     cen_err     2nd_err")
    for r in rows:
        say(f"{r['h']:8.0e}  {r['forward_err']:.3e}  {r['backward_err']:.3e}  {r['central_err']:.3e}  {r['second_err']:.3e}")
    dd = E.derivative_from_data(t, y)
    say(f"from raw data: dT/dt at t={t[25]:g} (central) = {dd[25]:.3f} C/min ; last point (backward) = {dd[-1]:.3f} C/min")
    say(f"model rate now (t=50) = {float(dmodel(50.0)):.3f} C/min  -> noise makes raw differences unreliable")
    R["E"] = {"x": x0, "exact_rate": float(dmodel(x0)), "rows": rows, "rate_data_25": float(dd[25]),
              "rate_data_last": float(dd[-1]), "rate_model_50": float(dmodel(50.0)),
              "rate_true_50": float(a_data.K_TRUE * (a_data.T_INF - a_data.T_AMB) * math.exp(-a_data.K_TRUE * 50))}
    E.plot_h_study(lambda z: float(model(z)), lambda z: float(dmodel(z)), x0,
                   os.path.join(FIG, "fig_e_h_study.png"))

    # ------------------------------------------------------------ F
    say("=" * 70)
    say("LOOP F - Accumulated thermal load (Lecture 7)")
    try:
        F.simpson(t[:50], y[:50])    # 49 فترة = فردي
        odd = "accepted (unexpected)"
    except ValueError as e:
        odd = f"REJECTED: {e}"
    say(f"Simpson with 49 intervals: {odd}")
    tr = F.thermal_load(t, y, T_AMB, "trapz")
    sp = F.thermal_load(t, y, T_AMB, "simpson")
    T0, T1 = float(t[0]), float(t[-1])
    ex = (a_data.T_INF - a_data.T_AMB) * ((T1 - T0) - (math.exp(-a_data.K_TRUE * T0)
                                                     - math.exp(-a_data.K_TRUE * T1)) / a_data.K_TRUE)
    say(f"Load = trapezoid {tr:.3f} | simpson {sp:.3f} | exact(true system) {ex:.3f}  [C*min]")
    say(f"  = {sp/60:.2f} C*h ; |trapz-simpson| = {abs(tr-sp):.3f}")
    R["F"] = {"odd_check": odd, "trapz": tr, "simpson": sp, "exact": ex,
              "err_trapz": abs(tr - ex), "err_simpson": abs(sp - ex), "n_intervals": len(t) - 1}
    F.plot_integration(t, y, T_AMB, os.path.join(FIG, "fig_f_integration.png"), tr, sp, ex)

    # ------------------------------------------------------------ G
    say("=" * 70)
    say("LOOP G - ODE forecast dT/dt = k (T_inf - T) (Lecture 8)")
    fode = lambda tt, T: k_est * (T_INF - T)
    y0 = float(model(0.0))
    exact = lambda tt: model(np.asarray(tt, float))
    tend = 60.0
    Gres, Gtab = {}, []
    for h in (0.5, 0.1):
        te, ye = G.euler_solve(fode, 0.0, y0, tend, h)
        tr4, yr4 = G.rk4_solve(fode, 0.0, y0, tend, h)
        Gres[f"Euler h={h}"] = (te, ye)
        Gres[f"RK4 h={h}"] = (tr4, yr4)
        Gtab.append({"method": "Euler", **G.compare_with_exact(G.euler_solve, fode, exact, 0.0, y0, tend, h)})
        Gtab.append({"method": "RK4", **G.compare_with_exact(G.rk4_solve, fode, exact, 0.0, y0, tend, h)})
    for r in Gtab:
        say(f"{r['method']:5s} h={r['h']:<4g} steps={r['steps']:4d}  T(60)={r['final_value']:.6f}  "
            f"final_err={r['final_error']:.3e}  max_err={r['max_error']:.3e}")
    T60_true = float(a_data.true_temperature(60.0))
    say(f"forecast T(60)={Gtab[3]['final_value']:.3f} C vs true system {T60_true:.3f} C ; steady state = {T_INF:g} C")
    R["G"] = {"table": Gtab, "T60_forecast": Gtab[3]["final_value"], "T60_true": T60_true}
    G.plot_ode(Gres, exact, os.path.join(FIG, "fig_g_ode.png"), 0.0, tend, LIMIT_C)

    # ------------------------------------------------------------ القرار النهائي
    say("=" * 70)
    margin = 5.0
    act_at = rb.root - margin
    say("FINAL DECISION")
    say(f"* The CPU WILL reach {LIMIT_C:g} C at t* = {rb.root:.2f} min (data check {t_data:.2f}, true {t_true:.2f}).")
    say(f"* Heating rate at t*: {float(dmodel(rb.root)):.3f} C/min; steady state {T_INF:g} C > limit -> overheating is certain without action.")
    say(f"* Accumulated thermal load so far: {sp:.1f} C*min ({sp/60:.1f} C*h).")
    say(f"* Recommended action: increase cooling / throttle load by t = {act_at:.1f} min (safety margin {margin:g} min).")
    say(f"* Limits: model assumes first-order heating, constant T_inf; data noise 2% -> in this synthetic dataset t* differs from the generator truth by {abs(rb.root - t_true):.2f} min.")
    R["decision"] = {"t_star": rb.root, "act_at": act_at, "margin": margin}

    if save:
        with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(R, fh, indent=2, ensure_ascii=False, default=float)
        with open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(LOG))
    return R


if __name__ == "__main__":
    run()
