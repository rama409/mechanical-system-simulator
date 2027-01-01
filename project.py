
"""Control Systems HW2: Mechanical Systems Simulator. Run: streamlit run app.py"""
import io
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.patches import FancyArrowPatch, Rectangle
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp
from scipy.signal import residue

st.set_page_config(page_title="Mechanical Systems Simulator", page_icon="⚙️", layout="wide")

CONFIGS = {"ms": "1: Mass–Spring", "md": "2: Mass–Damper", "msd": "3: Mass–Spring–Damper",
           "reg": "4: Damping Regimes (ζ=0.25, 1, 2)"}
INPUTS = ["Step", "Sinusoidal", "Ramp", "Pulse"]
NUMS = {  # key: (label, min, max, default, step)
    "m": ("m [kg]", 0.1, 100.0, 1.0, 0.1),
    "k": ("k [N/m]", 1.0, 10000.0, 20.0, 1.0),
    "c": ("c [N·s/m]", 0.1, 1000.0, 2.0, 0.1),
    "f0": ("Amplitude F0 [N]", 0.0, 100.0, 1.0, 0.5),
    "sine_w": ("Frequency Ω [rad/s]", 0.1, 50.0, 3.0, 0.1),
    "sine_phase": ("Phase [deg]", -180.0, 180.0, 0.0, 5.0),
    "ramp_slope": ("Ramp slope [N/s]", 0.0, 50.0, 1.0, 0.5),
    "pulse_tp": ("Pulse duration [s]", 0.1, 20.0, 2.0, 0.1),
}
FIELDS = {"x0": 0.0, "v0": 0.0, "T": 10.0, "dt": 0.01, "rtol": 1e-8, "atol": 1e-10}


# ===== 1) المعاملات الفعالة حسب التكوين =====
def _effective(cfg, m, k, c):
    if cfg == "ms":
        return m, k, 0.0
    if cfg == "md":
        return m, 0.0, c
    if cfg == "msd_regimes":
        return m, k, 2 * math.sqrt(k * m)
    return m, k, c


# ---------- 3.c Classical method: x = x_h + x_p ----------
# ===== 2) الحل التقليدي للمعادلة التفاضلية =====
def _particular(kind, m, k, c, p):
    """Return (function t -> (xp, vp), LaTeX text)."""
    if kind == "Ramp":
        a = p["ramp_slope"]
        if k > 0:
            coef = [a / k, -a * c / k**2]
        elif c > 0:
            coef = [a / (2 * c), -a * m / c**2, 0]
        else:
            coef = [a / (6 * m), 0, 0, 0]
    elif kind == "Sinusoidal":
        F, w, ph = p["f0"], p["sine_w"], math.radians(p["sine_phase"])
        re, im = k - m * w**2, c * w
        if math.hypot(re, im) < 1e-9 * max(k, 1):  # undamped resonance
            A = -F / (2 * m * w)
            return (lambda t: (A * t * np.cos(w * t + ph),
                               A * np.cos(w * t + ph) - A * w * t * np.sin(w * t + ph)),
                    rf"x_p={A:.4g}\,t\cos({w:.4g}t+{ph:.4g})")
        P, Q = F * re / (re**2 + im**2), -F * im / (re**2 + im**2)
        return (lambda t: (P * np.sin(w * t + ph) + Q * np.cos(w * t + ph),
                           w * (P * np.cos(w * t + ph) - Q * np.sin(w * t + ph))),
                rf"x_p={P:.4g}\sin({w:.4g}t+{ph:.4g})+({Q:.4g})\cos({w:.4g}t+{ph:.4g})")
    else:  # step
        F = p["f0"]
        if k > 0:
            coef = [F / k]
        elif c > 0:
            coef = [F / c, 0]
        else:
            coef = [F / (2 * m), 0, 0]
    poly = np.array(coef, dtype=float)
    dpoly = np.polyder(poly)
    n = len(poly) - 1
    text = "+".join(f"({v:.4g})t^{{{n - i}}}" for i, v in enumerate(poly))
    return (lambda t: (np.polyval(poly, t), np.polyval(dpoly, t))), "x_p=" + text


def _homogeneous_fit(t, m, k, c, xp, x0, v0):
    """Solve C1, C2 from initial conditions."""
    r1, r2 = np.roots([m, c, k]).astype(complex) if (c or k) else (0j, 0j)
    xp0, vp0 = xp(0.0)
    a, b = x0 - xp0, v0 - vp0
    if abs(r1 - r2) < 1e-7 * max(1, abs(r1)):
        r = (r1 + r2) / 2
        C1, C2 = a, b - r * a
        e = np.exp(r * t)
        xh = (C1 + C2 * t) * e
        vh = (C2 + r * (C1 + C2 * t)) * e
        text = rf"x_h=({C1.real:.4g}+{C2.real:.4g}t)e^{{{r.real:.4g}t}}"
    else:
        C2 = (b - r1 * a) / (r2 - r1)
        C1 = a - C2
        xh = C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
        vh = C1 * r1 * np.exp(r1 * t) + C2 * r2 * np.exp(r2 * t)
        if abs(r1.imag) > 1e-9:
            s, wd = r1.real, abs(r1.imag)
            B = (b - s * a) / wd
            text = (rf"x_h=e^{{{s:.4g}t}}[({a:.4g})\cos({wd:.4g}t)"
                    rf"+({B.real:.4g})\sin({wd:.4g}t)]")
        else:
            text = (rf"x_h=({C1.real:.4g})e^{{{r1.real:.4g}t}}"
                    rf"+({C2.real:.4g})e^{{{r2.real:.4g}t}}")
    return np.real(xh), np.real(vh), text


def classical(t, m, k, c, x0, v0, p):
    """Return x, v, list of LaTeX lines."""
    t = np.asarray(t, dtype=float)
    kind = p["input_type"]
    xp, xp_text = _particular(kind, m, k, c, p)
    xh, vh, xh_text = _homogeneous_fit(t, m, k, c, xp, x0, v0)
    x, v = xh + xp(t)[0], vh + xp(t)[1]
    lines = [rf"{m:.4g}\ddot x+{c:.4g}\dot x+{k:.4g}x=F(t)", xh_text, xp_text, "x(t)=x_h+x_p"]
    if kind == "Pulse":  # superposition: u(t) - u(t - Tp)
        tp = p["pulse_tp"]
        tau = np.maximum(t - tp, 0)
        xh2, vh2, _ = _homogeneous_fit(tau, m, k, c, xp, 0, 0)
        on = t > tp
        x = x - on * (xh2 + xp(tau)[0])
        v = v - on * (vh2 + xp(tau)[1])
        lines.append(rf"t>{tp:.3g}:\ x(t)=x(t)-x_{{zs,step}}(t-{tp:.3g})")
    return x, v, lines


def input_force(t, p):
    """F(t) for the selected input."""
    kind = p["input_type"]
    if kind == "Step":
        return np.full_like(t, p["f0"])
    if kind == "Ramp":
        return p["ramp_slope"] * t
    if kind == "Pulse":
        return np.where(t <= p["pulse_tp"], p["f0"], 0.0)
    return p["f0"] * np.sin(p["sine_w"] * t + math.radians(p["sine_phase"]))


# ---------- 3.d Inverse Laplace by partial fractions ----------
# ===== 3) تحويل لابلاس العكسي =====
def _invert(num, den, t):
    num = np.trim_zeros(np.asarray(num, dtype=float), "f")
    total = np.zeros_like(t, dtype=complex)
    terms, seen = [], []
    if num.size == 0:
        return total.real, "0"
    r, poles, _ = residue(num, den, tol=1e-6)
    for ri, pi in zip(r, poles):
        n = 1 + sum(abs(pi - q) < 1e-6 for q in seen)
        seen.append(pi)
        total += ri * t ** (n - 1) / math.factorial(n - 1) * np.exp(pi * t)
        terms.append(rf"\frac{{{ri:.3g}}}{{(s-({pi:.3g}))^{{{n}}}}}")
    return total.real, "+".join(terms)


def laplace_velocity(t, m, k, c, x0, v0, p):
    """V(s) = sX(s) - x(0). Return v_total, v_zero_input, v_zero_state, texts."""
    t = np.asarray(t, dtype=float)
    char = [m, c, k]
    kind = p["input_type"]
    v_zi, zi_text = _invert([m * v0, -k * x0], char, t)
    if kind == "Ramp":
        nf, df = [p["ramp_slope"]], [1, 0, 0]
    elif kind == "Sinusoidal":
        F, w, ph = p["f0"], p["sine_w"], math.radians(p["sine_phase"])
        nf, df = [F * math.sin(ph), F * w * math.cos(ph)], [1, 0, w**2]
    else:
        nf, df = [p["f0"]], [1, 0]
    num, den = np.polymul(nf, [1, 0]), np.polymul(char, df)
    v_zs, zs_text = _invert(num, den, t)
    if kind == "Pulse":
        late = t > p["pulse_tp"]
        shifted, _ = _invert(num, den, np.maximum(t - p["pulse_tp"], 0))
        v_zs = v_zs - late * shifted
        zs_text = rf"(1-e^{{-{p['pulse_tp']:.3g}s}})\left[{zs_text}\right]"
    return v_zi + v_zs, v_zi, v_zs, zi_text, zs_text


def laplace_solution(t, m, k, c, x0, v0, p):
    """Return x_total, x_zero_input, x_zero_state, partial-fraction texts."""
    t = np.asarray(t, dtype=float)
    char = [m, c, k]
    kind = p["input_type"]
    x_zi, zi_text = _invert([m * x0, c * x0 + m * v0], char, t)
    if kind == "Ramp":
        nf, df = [p["ramp_slope"]], [1, 0, 0]
    elif kind == "Sinusoidal":
        F, w, ph = p["f0"], p["sine_w"], math.radians(p["sine_phase"])
        nf, df = [F * math.sin(ph), F * w * math.cos(ph)], [1, 0, w**2]
    else:
        nf, df = [p["f0"]], [1, 0]
    den = np.polymul(char, df)
    x_zs, zs_text = _invert(nf, den, t)
    if kind == "Pulse":
        late = t > p["pulse_tp"]
        shifted, _ = _invert(nf, den, np.maximum(t - p["pulse_tp"], 0))
        x_zs = x_zs - late * shifted
        zs_text = rf"(1-e^{{-{p['pulse_tp']:.3g}s}})\left[{zs_text}\right]"
    return x_zi + x_zs, x_zi, x_zs, zi_text, zs_text


# ---------- helpers ----------
# ===== 4) الرسومات والدراسات والتصدير =====
def _export(fig, name):
    cols = st.columns(2)
    for col, fmt in zip(cols, ["png", "pdf"]):
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=150, bbox_inches="tight")
        col.download_button(f"⬇️ {fmt.upper()}", buf.getvalue(), f"{name}.{fmt}", key=f"{name}_{fmt}")


def _fbd(cfg):
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.add_patch(Rectangle((-0.6, -0.5), 1.2, 1, fc="#dbeafe", ec="black"))
    ax.text(0, 0, "m", ha="center", va="center", fontsize=14)

    def arrow(a, b, text, color):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=15, color=color))
        ax.text(b[0], b[1] + 0.12, text, ha="center", color=color)

    arrow((0.6, 0), (2, 0), "F(t)", "red")
    if cfg != "md":
        arrow((-0.6, 0.3), (-2, 0.3), "Fk = kx", "green")
    if cfg != "ms":
        arrow((-0.6, -0.3), (-2, -0.3), "Fc = c·dx/dt", "purple")
    arrow((-0.5, 0.9), (0.8, 0.9), "+x, +v, +a", "black")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-0.8, 1.3)
    ax.axis("off")
    return fig


def _three(v, lo, hi):
    if v / 2 < lo:
        return [v, 2 * v, 4 * v]
    if v * 2 > hi:
        return [v / 4, v / 2, v]
    return [v / 2, v, 2 * v]


# ---------- main entry ----------
def render_extras(t, x0, v0, cfg, m, k, c, params, cases, shown, tabs):
    me, ke, ce = _effective(cfg, m, k, c)
    x, v, lines = classical(t, me, ke, ce, x0, v0, params)
    force = {
        "Step": lambda: np.full_like(t, params["f0"]),
        "Ramp": lambda: params["ramp_slope"] * t,
        "Pulse": lambda: params["f0"] * (t <= params["pulse_tp"]),
        "Sinusoidal": lambda: params["f0"] * np.sin(
            params["sine_w"] * t + math.radians(params["sine_phase"])),
    }[params["input_type"]]()

    with tabs[0]:
        fig = _fbd(cfg)
        st.pyplot(fig)
        _export(fig, "fbd")
        plt.close(fig)
        st.latex(rf"m\ddot x = F(t)" + ("" if cfg == "md" else "-kx") + ("" if cfg == "ms" else r"-c\dot x"))
        st.subheader("Acceleration and element forces")
        spring = "" if cfg == "md" else "-kx"
        damper = "" if cfg == "ms" else r"-c\dot x"
        st.latex(rf"a(t)=\ddot x=\frac{{F(t){damper}{spring}}}{{m}}")
        if cfg != "md":
            st.latex(r"F_k(t)=k\,x(t)")
        if cfg != "ms":
            st.latex(r"F_c(t)=c\,\dot x(t)")
        st.markdown(
            "Positive direction: right. Input: F [N]. States: x [m], v [m/s]. "
            "Outputs: x, v. Parameters: m [kg], k [N/m], c [N·s/m]. Fixed wall, so relative "
            "displacement and velocity equal x and v."
        )
        st.latex(
            rf"A=\begin{{bmatrix}}0&1\\{-ke / me:.4g}&{-ce / me:.4g}\end{{bmatrix}},\ "
            rf"B=\begin{{bmatrix}}0\\{1 / me:.4g}\end{{bmatrix}},\ "
            r"C=\begin{bmatrix}1&0\\0&1\end{bmatrix},\ D=\begin{bmatrix}0\\0\end{bmatrix}"
        )

    with tabs[1]:
        st.subheader("Classical differential-equation method")
        for line in lines:
            st.latex(line)
        xl, xzi, xzs, zi_text, zs_text = laplace_solution(t, me, ke, ce, x0, v0, params)
        st.subheader("Inverse Laplace")
        st.latex(r"X(s)=\frac{(ms+c)x_0+mv_0}{ms^2+cs+k}+\frac{F(s)}{ms^2+cs+k}")
        st.latex("X_{zi}(s)=" + zi_text)
        st.latex("X_{zs}(s)=" + zs_text)
        st.latex(r"\mathcal{L}^{-1}\left\{\frac{r}{(s-p)^n}\right\}=\frac{r\,t^{n-1}e^{pt}}{(n-1)!}")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, x, label="Classical total")
        ax.plot(t, xl, "--", label="Inverse Laplace total")
        ax.plot(t, xzi, label="Zero input")
        ax.plot(t, xzs, label="Zero state")
        ax.set(xlabel="Time [s]", ylabel="x [m]")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        _export(fig, "analytical")
        plt.close(fig)
        st.write(f"Max |classical − Laplace| = {np.max(np.abs(x - xl)):.2e} m")

        st.subheader("Velocity")
        st.latex(r"v(t)=\dot x_h(t)+\dot x_p(t)")
        st.latex(r"V(s)=sX(s)-x_0=\frac{mv_0s-kx_0}{ms^2+cs+k}+\frac{sF(s)}{ms^2+cs+k}")
        vl, vzi, vzs, vzi_text, vzs_text = laplace_velocity(t, me, ke, ce, x0, v0, params)
        st.latex("V_{zi}(s)=" + vzi_text)
        st.latex("V_{zs}(s)=" + vzs_text)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, v, label="Classical total")
        ax.plot(t, vl, "--", label="Inverse Laplace total")
        ax.plot(t, vzi, label="Zero input")
        ax.plot(t, vzs, label="Zero state")
        ax.set(xlabel="Time [s]", ylabel="v [m/s]")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        _export(fig, "analytical_velocity")
        plt.close(fig)
        st.write(f"Max |classical − Laplace| = {np.max(np.abs(v - vl)):.2e} m/s")

    with tabs[2]:
        def series(mm, kk, cc, xx, vv, ff):
            out = [("x [m]", xx), ("v [m/s]", vv), ("a [m/s²]", (ff - cc * vv - kk * xx) / mm)]
            if kk:
                out.append(("Fk [N]", kk * xx))
            if cc:
                out.append(("Fc [N]", cc * vv))
            return out

        data = series(me, ke, ce, x, v, force)
        data.append(("F [N]", force))
        data = [d for d in data if d[0].split()[0] in shown] or data[:1]
        names = [n for n, _ in data]
        inter = make_subplots(rows=len(data), cols=1, shared_xaxes=True)
        static, axes = plt.subplots(len(data), 1, figsize=(8, 2 * len(data)), sharex=True, squeeze=False)
        axes = axes[:, 0]
        for i, (name, y) in enumerate(data):
            inter.add_trace(go.Scatter(x=t, y=y, name=name), row=i + 1, col=1)
            inter.update_yaxes(title_text=name, row=i + 1, col=1)
            axes[i].plot(t, y, label="Active")
            axes[i].set_ylabel(name)
            axes[i].grid(True)
        for case in cases:
            cm, ck, cd = _effective(case["cfg"], case["m"], case["k"], case["c"])
            cx, cv, _ = classical(t, cm, ck, cd, case["x0"], case["v0"], case["params"])
            cf = input_force(t, case["params"])
            for name, y in series(cm, ck, cd, cx, cv, cf) + [("F [N]", cf)]:
                if name not in names:
                    continue
                i = names.index(name)
                inter.add_trace(go.Scatter(x=t, y=y, name=case["label"]), row=i + 1, col=1)
                axes[i].plot(t, y, "--", label=case["label"])
        inter.update_xaxes(title_text="Time [s]", row=len(data), col=1)
        inter.update_layout(height=220 * len(data))
        st.plotly_chart(inter, use_container_width=True)
        axes[-1].set_xlabel("Time [s]")
        axes[0].legend()
        _export(static, "responses")
        plt.close(static)

    m3, k3, c3 = float(m), float(k), float(c)
    with tabs[3]:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        rows = []
        for zeta in [0.25, 1.0, 2.0]:
            cz = 2 * zeta * math.sqrt(k3 * m3)
            y = classical(t, m3, k3, cz, x0, v0, params)[0]
            ax.plot(t, y, label={0.25: "Underdamped", 1.0: "Critically Damped", 2.0: "Overdamped"}[zeta] + f" (ζ={zeta})")
            if params["input_type"] == "Step" and params["f0"] > 0 and x0 == 0 and v0 == 0:
                slow = -max(np.roots([m3, cz, k3]).real)
                tl = np.linspace(0, 10 / slow, 40000)
                yl = classical(tl, m3, k3, cz, 0, 0, params)[0]
                final = params["f0"] / k3
                outside = np.where(np.abs(yl - final) > 0.02 * final)[0]
                rows.append({"ζ": zeta, "c [N·s/m]": round(cz, 3),
                             "Overshoot %": round(max(0, (yl.max() - final) / final * 100), 2),
                             "Ts 2% [s]": round(float(tl[outside[-1] + 1]), 3)})
        ax.set(xlabel="Time [s]", ylabel="x [m]")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        _export(fig, "regimes")
        plt.close(fig)
        if rows:
            st.table(rows)
        else:
            st.info("Overshoot and settling time are reported for a step input with zero initial conditions.")
        st.markdown("Underdamped oscillates and overshoots. Critically damped is the fastest "
                    "without overshoot. Overdamped has no overshoot but is slower.")

    with tabs[4]:
        notes = {
            "m": "Larger m lowers ωn=√(k/m) and ζ=c/(2√(km)): slower, more oscillatory response.",
            "k": "Larger k raises ωn, lowers ζ and reduces the static deflection F0/k.",
            "c": "Larger c raises ζ: less oscillation; far above critical it becomes sluggish. F0/k is unchanged.",
        }
        limits = {"m": (0.1, 100), "k": (1, 10000), "c": (0.1, 1000)}
        unused = {"ms": "c", "md": "k"}.get(cfg)
        for key, note in notes.items():
            if key == unused:
                continue
            base = {"m": m3, "k": k3, "c": c3}
            fig, ax = plt.subplots(figsize=(8, 3))
            for value in _three(base[key], *limits[key]):
                q = dict(base, **{key: value})
                ax.plot(t, classical(t, *_effective(cfg, q["m"], q["k"], q["c"]), x0, v0, params)[0], label=f"{key}={value:.3g}")
            ax.set(xlabel="Time [s]", ylabel="x [m]", title=f"Sweep {key}")
            ax.grid(True)
            ax.legend()
            st.pyplot(fig)
            st.markdown(note)
            _export(fig, f"sweep_{key}")
            plt.close(fig)


# ---------- UI helpers ----------
# ===== 5) أدوات الواجهة =====
def sync(source, *targets):
    for target in targets:
        st.session_state[target] = st.session_state[source]


def numeric_control(key, disabled=False):
    label, lo, hi, _, step = NUMS[key]
    st.slider(label, lo, hi, step=step, key=key + "_s", disabled=disabled,
              on_change=sync, args=(key + "_s", key))
    st.number_input(label, lo, hi, step=step, key=key, disabled=disabled,
                    label_visibility="collapsed", on_change=sync, args=(key, key + "_s"))


def load_settings():
    file = st.session_state.upload
    if file is None:
        return
    try:
        data = json.load(file)
        for key, (_, lo, hi, _, _) in NUMS.items():
            if key in data:
                st.session_state[key] = st.session_state[key + "_s"] = float(min(hi, max(lo, data[key])))
        for key in FIELDS:
            if key in data:
                bounds = {"T": (0.5, 60.0), "dt": (0.005, 0.2), "rtol": (1e-12, 1e-2), "atol": (1e-14, 1e-2)}
                lo, hi = bounds.get(key, (-math.inf, math.inf))
                st.session_state[key] = float(min(hi, max(lo, float(data[key]))))
        if data.get("cfg") in CONFIGS:
            st.session_state.cfg = data["cfg"]
        if data.get("input_type") in INPUTS:
            st.session_state.input_type = data["input_type"]
    except (ValueError, TypeError) as error:
        st.error(f"Invalid settings file: {error}")


# ---------- numerical solution (RK45) ----------
# ===== 6) الحل العددي RK45 =====
def numeric(t, m, k, c, x0, v0, p):
    kind, tp = p["input_type"], p["pulse_tp"]

    def force(time, on):
        if kind == "Step":
            return p["f0"]
        if kind == "Ramp":
            return p["ramp_slope"] * time
        if kind == "Sinusoidal":
            return p["f0"] * math.sin(p["sine_w"] * time + math.radians(p["sine_phase"]))
        return p["f0"] if on else 0.0

    edges = [0.0, t[-1]]
    if kind == "Pulse" and tp < t[-1]:
        edges = [0.0, tp, t[-1]]
    out = np.zeros((2, len(t)))
    state = [x0, v0]
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (t >= a) & (t <= b)
        sol = solve_ivp(
            lambda s, y: [y[1], (force(s, i == 0) - c * y[1] - k * y[0]) / m],
            (a, b), state, rtol=p["rtol"], atol=p["atol"], dense_output=True)
        out[:, mask] = sol.sol(t[mask])
        state = sol.y[:, -1]
    return out[0], out[1]


# ===== 7) رسم النظام =====
def schematic(cfg):
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.plot([0, 0], [-1, 1], "k", lw=4)
    ax.add_patch(Rectangle((4, -0.8), 1.4, 1.6, fc="#dbeafe", ec="black"))
    ax.text(4.7, 0, "m", ha="center", va="center", fontsize=14)
    if cfg != "md":
        y = 0.45 if cfg == "msd" else 0
        ax.plot([0, 1, *np.linspace(1.2, 2.8, 9), 3, 4],
                [y, y, *[y + (0.22 if j % 2 else -0.22) for j in range(9)], y, y], "k")
        ax.text(2, y + 0.35, "k")
    if cfg != "ms":
        y = -0.45 if cfg == "msd" else 0
        ax.plot([0, 1.7], [y, y], "k")
        ax.plot([2.4, 1.7, 1.7, 2.4], [y + 0.22, y + 0.22, y - 0.22, y - 0.22], "k")
        ax.plot([2.1, 2.1], [y - 0.17, y + 0.17], "k")
        ax.plot([2.1, 4], [y, y], "k")
        ax.text(2, y - 0.55, "c")
    ax.add_patch(FancyArrowPatch((5.4, 0), (6.6, 0), arrowstyle="->", mutation_scale=15, color="red"))
    ax.text(6, 0.2, "F(t)", color="red")
    ax.text(4.3, -1.2, "x(t) →")
    ax.set_xlim(-0.3, 7)
    ax.set_ylim(-1.3, 1.2)
    ax.axis("off")
    return fig


# ---------- animation ----------
# ===== 8) الحركة و Settling Time =====
PAGE = """
<style>body{font-family:sans-serif;margin:0;background:#fff;color:#111}button,select{padding:6px 12px}
.comb-bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:8px 0 2px;padding:7px 10px;
background:#fafafa;border:1px solid #d4d4d8;border-radius:6px;font-size:13px}
.comb-bar label{display:inline-flex;gap:5px;align-items:center;cursor:pointer;user-select:none}
canvas{width:100%;border:1px solid #ccc;border-radius:6px;margin-top:6px}</style>
<button id="run">▶ Run</button> <button id="pause">⏸ Pause</button> <button id="reset">⟲ Reset</button> <button id="png">💾 PNG</button> <button id="pdf">📄 PDF</button>
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<input id="bar" type="range" min="0" value="0" style="width:100%">
<div id="info" style="font:13px monospace"></div>
<canvas id="sys" width="900" height="180"></canvas>
<div class="comb-bar" id="comb-bar"><strong>Combined outputs:</strong></div>
<canvas id="combined" width="900" height="270"></canvas>
<div id="plots"></div>
<canvas id="phase" width="900" height="300"></canvas>
<script src="https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js"></script>
<script>
const D=__DATA__, N=D.t.length, $=id=>document.getElementById(id);
const PALETTE={x:"#1d4ed8",v:"#dc2626",a:"#059669",Fk:"#d97706",Fc:"#7c3aed",F:"#0f172a"};
let i=0, clock=0, last=null, playing=false;
const combOn=Object.fromEntries(D.all_series.map(s=>[s.key,D.default_shown.includes(s.key)]));
$("bar").max=N-1;

const combBar=$("comb-bar");
D.all_series.forEach(s=>{
  const lbl=document.createElement("label");
  const cb=document.createElement("input");
  cb.type="checkbox";cb.checked=combOn[s.key];
  cb.onchange=()=>{combOn[s.key]=cb.checked;draw();};
  const sw=document.createElement("span");
  sw.style.cssText=`display:inline-block;width:12px;height:3px;background:${PALETTE[s.key]||"#1d4ed8"}`;
  lbl.append(cb,sw,s.name);combBar.appendChild(lbl);
});

const cv=D.series.map(()=>{const c=document.createElement("canvas");c.width=900;c.height=180;$("plots").appendChild(c);return c;});
function line(g,pts,color,dash){g.strokeStyle=color;g.lineWidth=2;g.setLineDash(dash||[]);g.beginPath();pts.forEach((q,n)=>n?g.lineTo(...q):g.moveTo(...q));g.stroke();g.setLineDash([]);}
function range(a){let lo=Math.min(...a),hi=Math.max(...a);if(hi-lo<1e-9){lo-=1;hi+=1}return [lo,hi];}
function chart(c,xs,curves,title,xlabel,m,legendStart){
  const g=c.getContext("2d"),W=c.width,H=c.height;g.clearRect(0,0,W,H);
  const ys=curves.flatMap(q=>q.y).concat(m?[m.final*1.02,m.final*0.98]:[]);
  const [a,b]=range(xs),[lo,hi]=range(ys.length?ys:[0,1]);
  const X=v=>70+(v-a)/(b-a)*(W-90), Y=v=>H-30-(v-lo)/(hi-lo)*(H-60);
  g.font="13px sans-serif";g.fillStyle="#111";
  for(let n=0;n<=4;n++){const y=lo+n*(hi-lo)/4,x=a+n*(b-a)/4;
    line(g,[[70,Y(y)],[W-20,Y(y)]],"#e5e5e5");line(g,[[X(x),30],[X(x),H-30]],"#e5e5e5");
    g.fillText(y.toPrecision(3),5,Y(y)+4);g.fillText(x.toPrecision(3),X(x)-12,H-14);}
  if(m){g.fillStyle="rgba(5,150,105,0.15)";g.fillRect(70,Y(m.final*1.02),W-90,Y(m.final*0.98)-Y(m.final*1.02));
    line(g,[[70,Y(m.final)],[W-20,Y(m.final)]],"#059669",[6,4]);g.fillStyle="#111";}
  g.fillText(title,75,18);g.fillText(xlabel,W/2,H-1);
  const start=legendStart||300, stepX=curves.length>4?105:120;
  curves.forEach((q,n)=>{
    line(g,(q.px||xs).slice(0,i+1).map((v,j)=>[X(v),Y(q.y[j])]),q.color,q.dash);
    g.fillStyle=q.color;g.fillText(q.name,start+n*stepX,18);
    g.beginPath();g.arc(X((q.px||xs)[i]),Y(q.y[i]),5,0,7);g.fill();});
  if(m){const now=xs[i];g.font="bold 14px sans-serif";
    if(m.os>0.05&&now>=m.tp){g.fillStyle="#d97706";g.beginPath();g.arc(X(m.tp),Y(m.peak),6,0,7);g.fill();g.fillText("Peak, OS="+m.os.toFixed(1)+"%",X(m.tp)+8,Y(m.peak)+4);}
    if(now>=m.ts){line(g,[[X(m.ts),30],[X(m.ts),H-30]],"#7c3aed",[5,4]);g.fillStyle="#7c3aed";g.fillText("Settling Time Ts="+m.ts.toFixed(2)+" s",Math.min(X(m.ts)+8,W-220),H-42);}
    if(m.ts>b){g.fillStyle="#7c3aed";g.fillText("Ts="+m.ts.toFixed(2)+" s (increase Duration to see it)",W-340,H-42);}}
}
function system(){
  const g=$("sys").getContext("2d");g.clearRect(0,0,900,180);
  const peak=Math.max(...D.x.map(Math.abs))||1, mx=450+D.x[i]/peak*150;
  g.lineWidth=5;line(g,[[60,20],[60,150]],"#111");g.lineWidth=2;
  if(D.cfg!="md"){const y=D.cfg=="msd"?60:85,q=[[60,y]];for(let n=1;n<16;n++)q.push([60+n*(mx-60)/16,y+(n%2?-14:14)]);q.push([mx,y]);line(g,q,"#059669");}
  if(D.cfg!="ms"){const y=D.cfg=="msd"?115:85;line(g,[[60,y],[180,y]],"#7c3aed");line(g,[[260,y-14],[180,y-14],[180,y+14],[260,y+14]],"#7c3aed");line(g,[[230,y-11],[230,y+11]],"#7c3aed");line(g,[[230,y],[mx,y]],"#7c3aed");}
  g.fillStyle="#dbeafe";g.fillRect(mx,40,90,90);g.strokeRect(mx,40,90,90);
  g.fillStyle="#111";g.font="22px sans-serif";g.fillText("m",mx+36,92);
  const f=D.f[i];if(Math.abs(f)>1e-9){const s=Math.sign(f),a=s>0?mx+90:mx,e=a+s*80;line(g,[[a,85],[e,85]],"#dc2626");line(g,[[e-s*12,77],[e,85],[e-s*12,93]],"#dc2626");}
  line(g,[[495,20],[495,165]],"#999",[5,5]);g.font="14px sans-serif";g.fillText("x = "+D.x[i].toFixed(4)+" m (visual scale)",60,172);
  g.font="bold 16px sans-serif";g.fillText(D.type,600,25);
}
function draw(){
  $("bar").value=i;system();
  $("info").textContent=`t=${D.t[i].toFixed(2)} s | x=${D.x[i].toFixed(4)} m | v=${D.v[i].toFixed(4)} m/s | F=${D.f[i].toFixed(2)} N`;
  const combCurves=D.all_series.filter(s=>combOn[s.key]).map(s=>({name:s.name,y:s.y,color:PALETTE[s.key]||"#1d4ed8"}));
  chart($("combined"),D.t,combCurves,"Combined Outputs","Time [s]",null,210);
  D.series.forEach((s,n)=>{const c=[{name:"Active",y:s.y,color:"#1d4ed8"}];
    if(s.rk)c.push({name:"RK45",y:s.rk,color:"#dc2626",dash:[6,6]});
    s.cases.forEach((q,j)=>c.push({name:"Case "+q.id,y:q.y,color:["#d97706","#059669","#db2777","#7c3aed"][j%4]}));
    chart(cv[n],D.t,c,s.name,"Time [s]",s.mark);});
  chart($("phase"),D.x,[{name:"Trajectory",y:D.v,px:D.x,color:"#1d4ed8"}],"Phase portrait: v [m/s]","x [m]");
}
function step(now){if(!playing)return;if(last!==null)clock+=(now-last)/1000*$("speed").value;last=now;
  while(i<N-1&&D.t[i+1]<=clock)i++;if(i>=N-1)playing=false;draw();if(playing)requestAnimationFrame(step);}
$("run").onclick=()=>{if(playing)return;if(i>=N-1)i=0;clock=D.t[i];last=null;playing=true;requestAnimationFrame(step);};
$("pause").onclick=()=>playing=false;
$("reset").onclick=()=>{playing=false;i=0;draw();};
$("bar").oninput=e=>{playing=false;i=+e.target.value;draw();};
function shot(){const cs=[...document.querySelectorAll("canvas")],o=document.createElement("canvas");
  o.width=900;o.height=cs.reduce((h,c)=>h+c.height+10,0);const g=o.getContext("2d");
  g.fillStyle="#fff";g.fillRect(0,0,o.width,o.height);let y=0;cs.forEach(c=>{g.drawImage(c,0,y);y+=c.height+10;});return o;}
$("png").onclick=()=>{const a=document.createElement("a");a.href=shot().toDataURL("image/png");a.download="simulation.png";a.click();};
$("pdf").onclick=()=>{if(!window.jspdf){alert("PDF library not loaded");return;}const o=shot(),
  d=new window.jspdf.jsPDF({unit:"px",format:[o.width,o.height],orientation:o.width>o.height?"l":"p",hotfixes:["px_scaling"]});
  d.addImage(o.toDataURL("image/png"),"PNG",0,0,o.width,o.height);d.save("simulation.pdf");};
draw();
</script>
"""


def animate(t, x, v, xn, vn, cfg, m, k, c, x0, v0, p, shown, cases):
    kind = p["input_type"]
    if kind == "Step":
        f = np.full_like(t, p["f0"])
    elif kind == "Ramp":
        f = p["ramp_slope"] * t
    elif kind == "Pulse":
        f = np.where(t <= p["pulse_tp"], p["f0"], 0.0)
    else:
        f = p["f0"] * np.sin(p["sine_w"] * t + math.radians(p["sine_phase"]))
    signals = {"x": ("x [m]", x, xn), "v": ("v [m/s]", v, vn),
               "a": ("a [m/s²]", (f - c * v - k * x) / m, None),
               "Fk": ("Fk [N]", k * x, None), "Fc": ("Fc [N]", c * v, None), "F": ("F [N]", f, None)}
    overlays = {key: [] for key in signals}
    for number, case in enumerate(cases, 1):
        cm, ck, cd = _effective(case["cfg"], case["m"], case["k"], case["c"])
        cx, cvel, _ = classical(t, cm, ck, cd, case["x0"], case["v0"], case["params"])
        cf = input_force(t, case["params"])
        for key, y in [("x", cx), ("v", cvel), ("a", (cf - cd * cvel - ck * cx) / cm),
                       ("Fk", ck * cx), ("Fc", cd * cvel), ("F", cf)]:
            if not (key == "Fk" and not ck) and not (key == "Fc" and not cd):
                overlays[key].append((number, y))
    step = max(1, len(t) // 1500)

    def pack(y):
        return np.round(y[::step], 7).tolist()

    avail = [key for key in signals if not (key == "Fk" and not k) and not (key == "Fc" and not c)]
    all_series = [{"key": key, "name": signals[key][0], "y": pack(signals[key][1])} for key in avail]
    default_shown = [key for key in (shown or ["x", "v"]) if key in avail] or avail[:1]

    series = [{"name": name, "y": pack(y), "rk": None if rk is None else pack(rk),
               "cases": [{"id": n, "y": pack(q)} for n, q in overlays.get(key, [])]}
              for key, (name, y, rk) in signals.items()
              if key in shown and not (key == "Fk" and not k) and not (key == "Fc" and not c)]
    # settling time / peak marks: step input, zero initial conditions only
    if kind == "Step" and p["f0"] > 0 and c > 0 and x0 == 0 and v0 == 0:
        key = "v" if not k else "x"
        final = p["f0"] / (k or c)
        slow = c / m if not k else -max(np.roots([m, c, k]).real)
        tl = np.linspace(0, 10 / slow, 100000)
        yl = classical(tl, m, k, c, 0, 0, p)[1 if key == "v" else 0]
        out = np.where(np.abs(yl - final) > 0.02 * final)[0]
        top = int(np.argmax(yl))
        mark = {"final": final, "ts": float(tl[out[-1] + 1]),
                "os": max(0.0, float(yl[top] / final - 1) * 100),
                "tp": float(tl[top]), "peak": float(yl[top])}
        for item in series:
            if item["name"].startswith(key + " "):
                item["mark"] = mark
    zeta = c / (2 * math.sqrt(k * m)) if k else None
    if zeta is None:
        kind_name = "Mass–Damper (no spring)"
    elif zeta == 0:
        kind_name = "Undamped (ζ=0)"
    elif abs(zeta - 1) < 0.005:
        kind_name = f"Critically Damped (ζ={zeta:.2f})"
    else:
        kind_name = ("Underdamped" if zeta < 1 else "Overdamped") + f" (ζ={zeta:.3f})"
    data = {"type": kind_name, "cfg": cfg, "t": pack(t), "x": pack(x), "v": pack(v), "f": pack(f),
            "series": series, "all_series": all_series, "default_shown": default_shown}
    components.html(PAGE.replace("__DATA__", json.dumps(data)),
                    height=1110 + 200 * len(series), scrolling=True)


# ===== حركة الحالة الرابعة: ثلاث حالات تخميد =====
REG_PAGE = """
<style>body{font-family:sans-serif;margin:0;background:#fff;color:#111}button,select{padding:6px 12px}
canvas{width:100%;border:1px solid #ccc;border-radius:6px;margin-top:6px}</style>
<button id="run">▶ Run</button> <button id="pause">⏸ Pause</button> <button id="reset">⟲ Reset</button> <button id="png">💾 PNG</button> <button id="pdf">📄 PDF</button>
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<input id="bar" type="range" min="0" value="0" style="width:100%">
<canvas id="sys" width="900" height="330"></canvas><canvas id="plot" width="900" height="360"></canvas>
<script src="https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js"></script>
<script>
const D=__DATA__,N=D.t.length,$=id=>document.getElementById(id),COL=["#2563eb","#ea580c","#16a34a"];
let i=0,clock=0,last=null,playing=false;$("bar").max=N-1;
const all=D.cases.flatMap(q=>q.x).concat(0);let lo=Math.min(...all),hi=Math.max(...all);if(hi-lo<1e-9)hi=lo+1;
const peak=Math.max(...all.map(Math.abs))||1,T=D.t[N-1];
function line(g,pts,color,dash){g.strokeStyle=color;g.lineWidth=2;g.setLineDash(dash||[]);g.beginPath();pts.forEach((q,n)=>n?g.lineTo(...q):g.moveTo(...q));g.stroke();g.setLineDash([]);}
function draw(){
  $("bar").value=i;
  const s=$("sys").getContext("2d");s.clearRect(0,0,900,330);
  D.cases.forEach((q,n)=>{const y=60+n*105,mx=450+q.x[i]/peak*150,z=[[60,y-18]];
    line(s,[[60,y-45],[60,y+45]],"#111");
    for(let j=1;j<16;j++)z.push([60+j*(mx-60)/16,y-18+(j%2?-10:10)]);z.push([mx,y-18]);line(s,z,COL[n]);
    line(s,[[60,y+18],[180,y+18]],COL[n]);line(s,[[260,y+6],[180,y+6],[180,y+30],[260,y+30]],COL[n]);
    line(s,[[230,y+9],[230,y+27]],COL[n]);line(s,[[230,y+18],[mx,y+18]],COL[n]);
    s.fillStyle=COL[n];s.fillRect(mx,y-35,70,70);s.fillStyle="#fff";s.font="bold 18px sans-serif";s.fillText("m",mx+28,y+6);
    s.fillStyle="#111";s.font="14px sans-serif";s.fillText(q.name+" (ζ="+q.z+")",690,y-6);s.fillText("x="+q.x[i].toFixed(4)+" m",690,y+14);});
  const g=$("plot").getContext("2d");g.clearRect(0,0,900,360);
  const X=t=>70+t/T*800,Y=v=>310-(v-lo)/(hi-lo)*260;g.font="13px sans-serif";
  for(let n=0;n<=5;n++){const t=n*T/5,v=lo+n*(hi-lo)/5;
    line(g,[[70,Y(v)],[870,Y(v)]],"#e5e5e5");line(g,[[X(t),50],[X(t),310]],"#e5e5e5");
    g.fillStyle="#111";g.fillText(v.toPrecision(3),5,Y(v)+4);g.fillText(t.toFixed(1),X(t)-10,330);}
  g.fillText("x [m]",10,30);g.fillText("Time [s]",440,352);
  D.cases.forEach((q,n)=>{line(g,D.t.slice(0,i+1).map((t,j)=>[X(t),Y(q.x[j])]),COL[n]);
    g.fillStyle=COL[n];g.beginPath();g.arc(X(D.t[i]),Y(q.x[i]),5,0,7);g.fill();
    g.fillText(q.name+" (ζ="+q.z+")"+(q.ts===null?"":"  Ts="+q.ts.toFixed(2)+" s, OS="+q.os.toFixed(1)+"%"),90,14+n*15);
    if(q.ts!==null&&D.t[i]>=q.ts){line(g,[[X(q.ts),50],[X(q.ts),310]],COL[n],[5,4]);g.fillText("Ts",X(q.ts)+4,295-n*16);}});
}
function step(now){if(!playing)return;if(last!==null)clock+=(now-last)/1000*$("speed").value;last=now;
  while(i<N-1&&D.t[i+1]<=clock)i++;if(i>=N-1)playing=false;draw();if(playing)requestAnimationFrame(step);}
$("run").onclick=()=>{if(playing)return;if(i>=N-1)i=0;clock=D.t[i];last=null;playing=true;requestAnimationFrame(step);};
$("pause").onclick=()=>playing=false;
$("reset").onclick=()=>{playing=false;i=0;draw();};
$("bar").oninput=e=>{playing=false;i=+e.target.value;draw();};
function shot(){const cs=[...document.querySelectorAll("canvas")],o=document.createElement("canvas");
  o.width=900;o.height=cs.reduce((h,c)=>h+c.height+10,0);const g=o.getContext("2d");
  g.fillStyle="#fff";g.fillRect(0,0,o.width,o.height);let y=0;cs.forEach(c=>{g.drawImage(c,0,y);y+=c.height+10;});return o;}
$("png").onclick=()=>{const a=document.createElement("a");a.href=shot().toDataURL("image/png");a.download="simulation.png";a.click();};
$("pdf").onclick=()=>{if(!window.jspdf){alert("PDF library not loaded");return;}const o=shot(),
  d=new window.jspdf.jsPDF({unit:"px",format:[o.width,o.height],orientation:o.width>o.height?"l":"p",hotfixes:["px_scaling"]});
  d.addImage(o.toDataURL("image/png"),"PNG",0,0,o.width,o.height);d.save("simulation.pdf");};
draw();
</script>
"""


def animate_regimes(t, x0, v0, m, k, p):
    step = max(1, len(t) // 1500)
    cases = []
    for zeta in [0.25, 1.0, 2.0]:
        c = 2 * zeta * math.sqrt(k * m)
        x = classical(t, m, k, c, x0, v0, p)[0]
        ts, os_pct = None, None
        # Ts و Overshoot فقط لمدخل Step بشروط ابتدائية صفرية
        if p["input_type"] == "Step" and p["f0"] > 0 and x0 == 0 and v0 == 0:
            slow = -max(np.roots([m, c, k]).real)
            tl = np.linspace(0, 10 / slow, 100000)
            yl = classical(tl, m, k, c, 0, 0, p)[0]
            final = p["f0"] / k
            out = np.where(np.abs(yl - final) > 0.02 * final)[0]
            ts = float(tl[out[-1] + 1])
            os_pct = max(0.0, float(yl.max() / final - 1) * 100)
        name = {0.25: "Underdamped", 1.0: "Critically Damped", 2.0: "Overdamped"}[zeta]
        cases.append({"name": name, "z": zeta, "x": np.round(x[::step], 7).tolist(), "ts": ts, "os": os_pct})
    data = {"t": np.round(t[::step], 5).tolist(), "cases": cases}
    components.html(REG_PAGE.replace("__DATA__", json.dumps(data)), height=800, scrolling=True)


# ===== 9) الصفحة الرئيسية: الشريط الجانبي ثم التبويبات =====
def main():
    ss = st.session_state
    for key, spec in NUMS.items():
        ss[key] = ss.get(key, spec[3])
        ss[key + "_s"] = ss.get(key + "_s", spec[3])
    for key, value in FIELDS.items():
        ss.setdefault(key, value)
    ss.setdefault("cases", [])
    ss.setdefault("cfg", "msd")

    st.title("Mechanical Systems Simulator")
    with st.sidebar:
        cfg = st.selectbox("Configuration", list(CONFIGS), format_func=CONFIGS.get, key="cfg")
        input_type = st.selectbox("Input", INPUTS, key="input_type")
        with st.expander("Parameters", expanded=True):
            numeric_control("m")
            numeric_control("k", cfg == "md")
            numeric_control("c", cfg in ("ms", "reg"))
        with st.expander("Input settings"):
            active = {"Step": ["f0"], "Sinusoidal": ["f0", "sine_w", "sine_phase"],
                      "Ramp": ["ramp_slope"], "Pulse": ["f0", "pulse_tp"]}[input_type]
            for key in active:
                numeric_control(key)
        with st.expander("Initial conditions and solver"):
            x0 = st.number_input("x0 [m]", key="x0", format="%.3f")
            v0 = st.number_input("v0 [m/s]", key="v0", format="%.3f")
            T = st.number_input("Duration [s]", 0.5, 60.0, key="T")
            dt = st.number_input("Sampling interval [s]", 0.005, 0.2, key="dt", format="%.3f")
            rtol = st.number_input("rtol", 1e-12, 1e-2, key="rtol", format="%.1e")
            atol = st.number_input("atol", 1e-14, 1e-2, key="atol", format="%.1e")
        with st.expander("Outputs to plot", expanded=True):
            shown = [n for n in ["x", "v", "a", "Fk", "Fc", "F"]
                     if st.checkbox(n, value=n in ("x", "v"), key="show_" + n)]
        st.file_uploader("Load settings", type="json", key="upload", on_change=load_settings)

    m, k, c = ss.m, ss.k, ss.c
    regimes = cfg == "reg"
    if regimes:  # باقي التبويبات تعرض الحالة المرجعية ζ=1
        cfg, c = "msd", 2 * math.sqrt(k * m)
    me, ke, ce = _effective(cfg, m, k, c)
    p = {key: ss[key] for key in ["f0", "sine_w", "sine_phase", "ramp_slope", "pulse_tp"]}
    p.update(input_type=input_type, rtol=rtol, atol=atol)
    t = np.linspace(0, T, int(round(T / dt)) + 1)

    x, v, _ = classical(t, me, ke, ce, x0, v0, p)      # الحل التحليلي
    xn, vn = numeric(t, me, ke, ce, x0, v0, p)         # الحل العددي

    sim, model, analysis, studies, export = st.tabs(
        ["▶ Simulation", "📐 Model", "📊 Analysis", "🔁 Studies", "💾 Export"])
    with sim:
        if regimes:
            animate_regimes(t, x0, v0, me, ke, p)
            st.caption("The other tabs and the values above use the reference case ζ=1.")
        else:
            animate(t, x, v, xn, vn, cfg, me, ke, ce, x0, v0, p, shown, ss.cases)
        col1, col2 = st.columns(2)
        if col1.button("Add case to overlay"):
            ss.cases.append({"label": f"{len(ss.cases) + 1}: {cfg}, m={m:g}, k={ke:g}, c={ce:g}, {input_type}",
                             "cfg": cfg, "m": m, "k": k, "c": c, "x0": x0, "v0": v0, "params": dict(p)})
        if col2.button("Clear cases"):
            ss.cases = []
            st.rerun()

    left, right = model.columns(2)
    with left:
        fig = schematic(cfg)
        st.pyplot(fig)
        _export(fig, "diagram")
        plt.close(fig)
    with right:
        st.latex(rf"{me:.4g}\ddot x+{ce:.4g}\dot x+{ke:.4g}x=F(t)")
        st.latex(r"(ms^2+cs+k)X(s)=F(s)+(ms+c)x(0)+mv(0)")
        den = f"{me:.4g}s^2+{ce:.4g}s+{ke:.4g}"
        st.latex(rf"\frac{{X}}{{F}}=\frac{{1}}{{{den}}},\quad\frac{{V}}{{F}}=\frac{{s}}{{{den}}}")
        poles = np.roots([me, ce, ke])
        st.write("Poles of X/F:", ", ".join(f"{z:.4g}" for z in poles))
        if cfg == "ms":
            st.write(f"ωn = {math.sqrt(ke / me):.4g} rad/s. X/F and V/F: marginally stable, not BIBO stable.")
        elif cfg == "md":
            st.write(f"τ = {me / ce:.4g} s. V/F = 1/(ms+c), pole {-ce / me:.4g}: stable. "
                     "X/F has a pole at 0: marginally stable, not BIBO stable.")
        else:
            st.write(f"ωn = {math.sqrt(ke / me):.4g} rad/s, ζ = {ce / (2 * math.sqrt(ke * me)):.4g}. "
                     "X/F and V/F: asymptotically stable.")

    with analysis:
        st.subheader("Analytical vs. numerical (RK45)")
        fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        for ax, a, b, label in [(axes[0], x, xn, "x [m]"), (axes[1], v, vn, "v [m/s]")]:
            ax.plot(t, a, label="Analytical")
            ax.plot(t, b, "--", label="RK45")
            ax.set_ylabel(label)
            ax.grid(True)
            ax.legend()
        axes[1].set_xlabel("Time [s]")
        st.pyplot(fig)
        _export(fig, "comparison")
        plt.close(fig)
        st.table([{"Signal": name, "Max error": f"{np.max(np.abs(e)):.2e}",
                   "RMSE": f"{np.sqrt(np.mean(e**2)):.2e}"} for name, e in [("x", x - xn), ("v", v - vn)]])

        if input_type == "Step" and p["f0"] > 0 and x0 == 0 and v0 == 0 and cfg != "ms":
            if cfg == "md":
                st.info(f"Velocity: overshoot 0%, settling time (2%) = {math.log(50) * me / ce:.3f} s")
            else:
                slow = -max(np.roots([me, ce, ke]).real)
                tl = np.linspace(0, 10 / slow, 100000)
                yl = classical(tl, me, ke, ce, 0, 0, p)[0]
                final = p["f0"] / ke
                out = np.where(np.abs(yl - final) > 0.02 * final)[0]
                st.info(f"Displacement: overshoot {max(0, (yl.max() / final - 1) * 100):.2f}%, "
                        f"settling time (2%) = {tl[out[-1] + 1]:.3f} s")
        else:
            st.caption("Overshoot and settling time are not reported for this case.")

    render_extras(t, x0, v0, cfg, m, k, c, p, ss.cases, shown,
                  [model, analysis, analysis, studies, studies])

    with export:
        if input_type == "Step":
            force = np.full_like(t, p["f0"])
        elif input_type == "Ramp":
            force = p["ramp_slope"] * t
        elif input_type == "Pulse":
            force = np.where(t <= p["pulse_tp"], p["f0"], 0.0)
        else:
            force = p["f0"] * np.sin(p["sine_w"] * t + math.radians(p["sine_phase"]))
        df = pd.DataFrame({"time_s": t, "F_N": force, "x_m": x, "v_mps": v,
                           "a_mps2": (force - ce * v - ke * x) / me, "Fk_N": ke * x, "Fc_N": ce * v,
                           "x_rk45_m": xn, "v_rk45_mps": vn})
        excel = io.BytesIO()
        df.to_excel(excel, index=False)
        settings = {key: ss[key] for key in [*NUMS, *FIELDS]}
        settings.update(cfg=ss.cfg, input_type=input_type)
        a, b, d = st.columns(3)
        a.download_button("CSV", df.to_csv(index=False), "results.csv")
        b.download_button("Excel", excel.getvalue(), "results.xlsx")
        d.download_button("Save settings", json.dumps(settings, indent=2), "settings.json")


if __name__ == "__main__":
    main()
