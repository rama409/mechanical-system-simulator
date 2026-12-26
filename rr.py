import io
import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Mechanical Systems Simulator",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIG_NAMES = {
    "ms": "Configuration 1: Mass–Spring",
    "md": "Configuration 2: Mass–Damper",
    "msd": "Configuration 3: Parallel Mass–Spring–Damper",
}

INPUT_TYPES = ["Step", "Sinusoidal", "Ramp", "Pulse"]


def effective_params(config_key, m, k, c):
    m_eff = max(float(m), 1e-6)
    if config_key == "ms":
        return m_eff, max(float(k), 0.0), 0.0
    if config_key == "md":
        return m_eff, 0.0, max(float(c), 0.0)
    return m_eff, max(float(k), 0.0), max(float(c), 0.0)


def model_equations_text(config_key, m_e, k_e, c_e):
    if config_key == "ms":
        ode = f"m·x'' + k·x = F(t)   →   x'' + ({k_e/m_e:.4g})x = F(t)/{m_e:.4g}"
        tf = f"X(s)/F(s) = 1 / ({m_e:.4g}s² + {k_e:.4g})   [Zero IC]"
        ss = f"x=[x, v]ᵀ: A=[[0, 1], [{-k_e/m_e:.4g}, 0]], B=[[0], [{1/m_e:.4g}]]"
    elif config_key == "md":
        tau = m_e / max(c_e, 1e-12)
        ode = f"m·v' + c·v = F(t)   →   v' + (1/τ)v = F(t)/m,  τ = {tau:.4g} s"
        tf = f"V(s)/F(s) = 1 / ({m_e:.4g}s + {c_e:.4g})   [Zero IC]"
        ss = f"Augmented [x, v]ᵀ (x'=v): A=[[0, 1], [0, {-c_e/m_e:.4g}]], B=[[0], [{1/m_e:.4g}]]"
    else:
        ode = "m·x'' + c·x' + k·x = F(t)"
        tf = f"X(s)/F(s) = 1 / ({m_e:.4g}s² + {c_e:.4g}s + {k_e:.4g})   [Zero IC]"
        ss = f"x=[x, v]ᵀ: A=[[0, 1], [{-k_e/m_e:.4g}, {-c_e/m_e:.4g}]], B=[[0], [{1/m_e:.4g}]]"
    return ode, tf, ss


def input_descriptor(params, wn=None):
    kind = params["input_type"]
    f0 = float(params["f0"])
    w = float(params["sine_w"])
    phase = float(params["sine_phase"])
    slope = float(params["ramp_slope"])
    tp = float(params["pulse_tp"])

    if kind == "Step":
        return {
            "label": "Step (Constant Force)",
            "key_param": f"F0={f0:.2f} N",
            "formula": f"u(t)={f0:.2f} N",
            "plot_tag": f"Step F0={f0:.2f}N",
        }
    if kind == "Ramp":
        return {
            "label": "Ramp (Linear Load)",
            "key_param": f"Slope={slope:.2f} N/s",
            "formula": f"u(t)={slope:.2f}·t",
            "plot_tag": f"Ramp s={slope:.2f}N/s",
        }
    if kind == "Sinusoidal":
        ratio_txt = ""
        if wn is not None and wn > 1e-9:
            r = w / wn
            ratio_txt = f" (Ω/ωn={r:.2f}" + (" · Near Res." if 0.85 <= r <= 1.15 else "") + ")"
        return {
            "label": "Sinusoidal (Harmonic)",
            "key_param": f"Ω={w:.2f} rad/s, F0={f0:.2f} N",
            "formula": f"u(t)={f0:.2f}·sin({w:.2f}t+{phase:.0f}°)",
            "plot_tag": f"Sine Ω={w:.2f}rad/s{ratio_txt}",
        }
    return {
        "label": "Pulse (Transient Shock)",
        "key_param": f"F0={f0:.2f} N, Tp={tp:.2f} s",
        "formula": f"u(t)={f0:.2f} for 0≤t≤{tp:.2f}s",
        "plot_tag": f"Pulse F0={f0:.2f}N, Tp={tp:.2f}s",
    }


def force_signal(t_arr, params):
    t = np.asarray(t_arr, dtype=float)
    kind = params["input_type"]
    f0 = float(params["f0"])
    w = float(params["sine_w"])
    phase_rad = math.radians(float(params["sine_phase"]))
    slope = float(params["ramp_slope"])
    tp = max(float(params["pulse_tp"]), 0.0)

    if kind == "Step":
        return np.full_like(t, f0, dtype=float)
    if kind == "Sinusoidal":
        return f0 * np.sin(w * t + phase_rad)
    if kind == "Ramp":
        return slope * np.maximum(t, 0.0)
    if kind == "Pulse":
        return np.where((t >= 0.0) & (t <= tp), f0, 0.0)
    return np.zeros_like(t, dtype=float)


def system_metrics(config_key, m, k, c):
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    info = {
        "m": m_e, "k": k_e, "c": c_e,
        "wn": None, "zeta": None, "wd": None, "tau": None,
        "poles": [], "stability": "", "stability_short": "",
    }
    if config_key == "ms":
        if k_e > 0:
            wn = math.sqrt(k_e / m_e)
            info["wn"] = wn
            info["poles"] = [complex(0.0, wn), complex(0.0, -wn)]
            info["stability"] = "Marginally stable (undamped, c=0)"
            info["stability_short"] = "Marginally Stable"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Unstable / double integrator (k=0)"
            info["stability_short"] = "Unstable"
    elif config_key == "md":
        if c_e > 0:
            info["tau"] = m_e / c_e
            info["poles"] = [0j, complex(-c_e / m_e, 0.0)]
            info["stability"] = "v asymptotically stable (pole -c/m); x marginally stable (pole 0)"
            info["stability_short"] = "v Stable / x Marginally"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Marginally stable (c=0)"
            info["stability_short"] = "Marginally Stable"
    else:
        if k_e > 0 and c_e > 0:
            wn = math.sqrt(k_e / m_e)
            zeta = c_e / (2.0 * math.sqrt(k_e * m_e))
            info["wn"], info["zeta"] = wn, zeta
            disc = zeta * zeta - 1.0
            if zeta < 1.0 - 1e-12:
                wd = wn * math.sqrt(max(1.0 - zeta * zeta, 0.0))
                info["wd"] = wd
                info["poles"] = [complex(-zeta * wn, wd), complex(-zeta * wn, -wd)]
                info["stability"] = "Asymptotically stable (underdamped)"
                info["stability_short"] = "Underdamped"
            elif abs(zeta - 1.0) <= 1e-12:
                info["poles"] = [complex(-wn, 0.0), complex(-wn, 0.0)]
                info["stability"] = "Asymptotically stable (critically damped)"
                info["stability_short"] = "Critically Damped"
            else:
                s1 = -wn * (zeta - math.sqrt(disc))
                s2 = -wn * (zeta + math.sqrt(disc))
                info["poles"] = [complex(s1, 0.0), complex(s2, 0.0)]
                info["stability"] = "Asymptotically stable (overdamped)"
                info["stability_short"] = "Overdamped"
        elif k_e > 0 and c_e == 0:
            wn = math.sqrt(k_e / m_e)
            info["wn"] = wn
            info["poles"] = [complex(0.0, wn), complex(0.0, -wn)]
            info["stability"] = "Marginally stable (c=0)"
            info["stability_short"] = "Undamped"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Check parameters"
            info["stability_short"] = "Check Params"
    return info


def _build_augmented_generator(params, f_val_at_t0=0.0):
    kind = params["input_type"]
    f0 = float(params["f0"])
    w = float(params["sine_w"])
    phase_rad = math.radians(float(params["sine_phase"]))
    slope = float(params["ramp_slope"])
    if kind == "Step":
        return np.zeros((1, 1)), np.array([[f0]]), np.array([[1.0]])
    if kind == "Ramp":
        return np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[slope, 0.0]]), np.array([[0.0], [1.0]])
    if kind == "Sinusoidal":
        return (
            np.array([[0.0, w], [-w, 0.0]]),
            np.array([[f0, 0.0]]),
            np.array([[math.sin(phase_rad)], [math.cos(phase_rad)]]),
        )
    return np.zeros((1, 1)), np.array([[f_val_at_t0]]), np.array([[0.0]])


def analytic(t_arr, x0, v0, config_key, m, k, c, params):
    t = np.asarray(t_arr, dtype=float)
    n = len(t)
    if n == 0:
        return np.array([]), np.array([])
    x_out = np.zeros(n, dtype=float)
    v_out = np.zeros(n, dtype=float)
    x_out[0], v_out[0] = float(x0), float(v0)
    if n == 1:
        return x_out, v_out

    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    A = np.array([[0.0, 1.0], [-k_e / m_e, -c_e / m_e]], dtype=float)
    B = np.array([[0.0], [1.0 / m_e]], dtype=float)
    kind = params["input_type"]
    tp = max(float(params["pulse_tp"]), 0.0)
    f0 = float(params["f0"])

    def propagate_segment(start_idx, end_idx, xv0, kind_seg, f0_seg):
        if end_idx <= start_idx:
            return xv0
        sub_t = t[start_idx : end_idx + 1]
        dts = np.diff(sub_t)
        if kind_seg == "Pulse":
            Fz, H = np.zeros((1, 1)), np.array([[f0_seg]])
            z_cur = np.array([[1.0 if f0_seg != 0.0 else 0.0]])
        else:
            temp_p = dict(params, input_type=kind_seg, f0=f0_seg)
            Fz, H, z_cur = _build_augmented_generator(temp_p)
            if sub_t[0] > 0.0:
                z_cur = expm(Fz * sub_t[0]) @ z_cur
        nz = len(z_cur)
        aug = np.concatenate([xv0, z_cur.ravel()])
        if len(dts) > 0 and np.allclose(dts, dts[0], rtol=1e-12, atol=1e-15):
            Aa = np.block([[A, B @ H], [np.zeros((nz, 2)), Fz]])
            Phi = expm(Aa * float(dts[0]))
            for i in range(len(dts)):
                aug = Phi @ aug
                x_out[start_idx + i + 1], v_out[start_idx + i + 1] = aug[0], aug[1]
        else:
            for i, dt_i in enumerate(dts):
                Aa = np.block([[A, B @ H], [np.zeros((nz, 2)), Fz]])
                aug = expm(Aa * float(dt_i)) @ aug
                x_out[start_idx + i + 1], v_out[start_idx + i + 1] = aug[0], aug[1]
        return aug[:2].copy()

    if kind == "Pulse" and t[0] < tp < t[-1]:
        idx_split = max(0, min(int(np.searchsorted(t, tp, side="right")) - 1, n - 1))
        st_after_on = propagate_segment(0, idx_split, np.array([x_out[0], v_out[0]]), "Pulse", f0)
        if idx_split < n - 1:
            if t[idx_split] < tp:
                dt_rem = tp - t[idx_split]
                Aa_on = np.block([[A, B @ np.array([[f0]])], [np.zeros((1, 3))]])
                state_tp = (expm(Aa_on * dt_rem) @ np.concatenate([st_after_on, [1.0]]))[:2]
                dt_after = t[idx_split + 1] - tp
                Aa_off = np.block([[A, np.zeros((2, 1))], [np.zeros((1, 3))]])
                aug_next = expm(Aa_off * dt_after) @ np.concatenate([state_tp, [0.0]])
                x_out[idx_split + 1], v_out[idx_split + 1] = aug_next[0], aug_next[1]
                if idx_split + 1 < n - 1:
                    propagate_segment(idx_split + 1, n - 1, aug_next[:2], "Pulse", 0.0)
            else:
                propagate_segment(idx_split, n - 1, st_after_on, "Pulse", 0.0)
    else:
        propagate_segment(0, n - 1, np.array([x_out[0], v_out[0]]), kind, f0)
    return x_out, v_out


def numeric(t_arr, x0, v0, config_key, m, k, c, params):
    t = np.asarray(t_arr, dtype=float)
    if len(t) == 0:
        return np.array([]), np.array([])
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    rtol = max(float(params.get("rtol", 1e-8)), 1e-13)
    atol = max(float(params.get("atol", 1e-10)), 1e-15)
    kind, tp = params["input_type"], max(float(params["pulse_tp"]), 0.0)

    def rhs(t_val, y_val):
        f_val = float(force_signal(np.array([t_val]), params)[0])
        return [y_val[1], (f_val - c_e * y_val[1] - k_e * y_val[0]) / m_e]

    x_out, v_out = np.empty(len(t)), np.empty(len(t))
    x_out[0], v_out[0] = float(x0), float(v0)
    if len(t) == 1:
        return x_out, v_out

    if kind == "Pulse" and t[0] < tp < t[-1]:
        split_mask = t <= tp
        t_part1 = t[split_mask]
        t_eval1 = t_part1 if (len(t_part1) > 0 and t_part1[-1] == tp) else np.append(t_part1, tp)
        sol1 = solve_ivp(rhs, (float(t[0]), float(tp)), [float(x0), float(v0)], method="RK45", t_eval=t_eval1, rtol=rtol, atol=atol)
        n1 = len(t_part1)
        if n1 > 0:
            x_out[:n1], v_out[:n1] = sol1.y[0, :n1], sol1.y[1, :n1]
        t_part2 = t[~split_mask]
        if len(t_part2) > 0:
            sol2 = solve_ivp(rhs, (float(tp), float(t[-1])), sol1.y[:, -1], method="RK45", t_eval=np.concatenate([[tp], t_part2]), rtol=rtol, atol=atol)
            x_out[~split_mask], v_out[~split_mask] = sol2.y[0, 1:], sol2.y[1, 1:]
    else:
        sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), [float(x0), float(v0)], method="RK45", t_eval=t, rtol=rtol, atol=atol)
        x_out[:], v_out[:] = sol.y[0], sol.y[1]
    return x_out, v_out


def derived(t_arr, x_arr, v_arr, config_key, m, k, c, params):
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    f_arr = force_signal(t_arr, params)
    fk_arr = k_e * x_arr
    fc_arr = c_e * v_arr
    a_arr = (f_arr - fc_arr - fk_arr) / m_e
    return {"f": f_arr, "fk": fk_arr, "fc": fc_arr, "a": a_arr}


def _interp_crossing_time(t0, y0, t1, y1, target):
    dy = y1 - y0
    if abs(dy) < 1e-15:
        return float(t1)
    frac = max(0.0, min(1.0, (target - y0) / dy))
    return float(t0 + frac * (t1 - t0))


def step_metrics(t_arr, y_arr, config_key, output_key, m, k, c, params):
    if params["input_type"] != "Step":
        return None
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    f0 = float(params["f0"])
    if config_key == "md" and output_key == "v" and c_e > 0:
        y_final, unit = f0 / c_e, "m/s"
    elif config_key == "msd" and output_key == "x" and k_e > 0 and c_e > 0:
        y_final, unit = f0 / k_e, "m"
    else:
        return None

    y, t = np.asarray(y_arr, dtype=float), np.asarray(t_arr, dtype=float)
    if len(y) < 2:
        return None

    if abs(y_final) > 1e-12:
        peak_idx = int(np.argmax(y) if y_final > 0 else np.argmin(y))
        peak_val = float(y[peak_idx])
        os_pct = max(0.0, ((peak_val - y_final) if y_final > 0 else (y_final - peak_val)) / abs(y_final) * 100.0)
        band = 0.02 * abs(y_final)
    else:
        peak_idx, peak_val, os_pct, band = 0, float(y[0]), 0.0, 0.02

    err = np.abs(y - y_final)
    outside = np.where(err > band)[0]
    if len(outside) == 0:
        ts = float(t[0])
    elif outside[-1] < len(t) - 1:
        i = int(outside[-1])
        bound = y_final + band if y[i] > y_final else y_final - band
        ts = _interp_crossing_time(t[i], y[i], t[i + 1], y[i + 1], bound)
    else:
        ts = None

    return {
        "output_key": output_key, "unit": unit, "final_val": y_final,
        "band_half": band, "overshoot_pct": os_pct, "peak_t": float(t[peak_idx]),
        "peak_val": peak_val, "settling_time_2pct": ts,
    }


def apply_plot_annotations(ax, t, y_ana, y_num, config_key, output_key, m, k, c, params, show_err=True, show_pulse=True):
    t = np.asarray(t, dtype=float)
    y_ana = np.asarray(y_ana, dtype=float)
    y_num = np.asarray(y_num, dtype=float)

    metrics = step_metrics(t, y_ana, config_key, output_key, m, k, c, params)
    if metrics is not None:
        y_final = metrics["final_val"]
        band = metrics["band_half"]
        unit = metrics["unit"]
        ax.axhline(y_final, linestyle="--", linewidth=1.2, color="#0F2342", label=f"y_ss = {y_final:.4g} {unit}")
        ax.axhspan(y_final - band, y_final + band, alpha=0.14, color="#16A34A", label="±2% Settling Band")

        tp, yp, os_pct = metrics["peak_t"], metrics["peak_val"], metrics["overshoot_pct"]
        ax.scatter([tp], [yp], color="#DC2626", s=38, zorder=6)
        ax.annotate(
            f"Peak={yp:.4g} {unit}\nMp={os_pct:.1f}%, tp={tp:.2f}s",
            xy=(tp, yp), xytext=(10, 12), textcoords="offset points", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#EA580C", alpha=0.95, lw=0.8),
            arrowprops=dict(arrowstyle="->", lw=0.85, color="#EA580C"),
        )

        ts = metrics["settling_time_2pct"]
        if ts is not None and np.isfinite(ts):
            y_ts = float(np.interp(ts, t, y_ana))
            ax.axvline(ts, linestyle=":", linewidth=1.3, color="#2563EB", label=f"ts(2%) = {ts:.2f} s")
            ax.scatter([ts], [y_ts], color="#2563EB", s=38, zorder=6)
            ax.annotate(
                f"ts={ts:.2f}s", xy=(ts, y_ts), xytext=(8, -18), textcoords="offset points", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#2563EB", alpha=0.95, lw=0.8),
                arrowprops=dict(arrowstyle="->", lw=0.85, color="#2563EB"),
            )

    if show_pulse and params.get("input_type") == "Pulse":
        tp_pulse = float(params.get("pulse_tp", 0.0))
        ax.axvline(float(t[0]), linestyle="-.", linewidth=1.0, color="#64748B", alpha=0.8)
        ax.axvline(tp_pulse, linestyle="-.", linewidth=1.0, color="#64748B", alpha=0.8, label=f"Pulse off @ {tp_pulse:.2f}s")
        y_top = ax.get_ylim()[1]
        ax.text(tp_pulse, y_top, f" t_off={tp_pulse:.2f}s", fontsize=8, va="top", color="#334155")

    if show_err and len(y_ana) == len(y_num) and len(t) > 0:
        err = np.abs(y_ana - y_num)
        idx_max = int(np.argmax(err))
        max_err = float(err[idx_max])
        ax.scatter([t[idx_max]], [y_num[idx_max]], marker="x", s=55, color="#7C3AED", zorder=7)
        ax.annotate(
            f"max|Δ{output_key}|={max_err:.2e}\n@ t={t[idx_max]:.2f}s",
            xy=(t[idx_max], y_num[idx_max]), xytext=(-68, -28), textcoords="offset points", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="#F5F3FF", ec="#7C3AED", alpha=0.95, lw=0.8),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#7C3AED"),
        )


def plot_response_fig(t, x_ana, v_ana, x_num, v_num, config_key, output_key, m, k, c, params):
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    y_ana = x_ana if output_key == "x" else v_ana
    y_num = x_num if output_key == "x" else v_num
    ax.plot(t, y_ana, linewidth=2.0, label="Analytical (expm)")
    ax.plot(t, y_num, linestyle="--", linewidth=1.5, label="Numerical (RK45)")
    apply_plot_annotations(ax, t, y_ana, y_num, config_key, output_key, m, k, c, params)
    ax.set_xlabel("Time t [s]")
    ax.set_ylabel("Displacement x [m]" if output_key == "x" else "Velocity v [m/s]")
    ax.set_title(f"{CONFIG_NAMES[config_key]} — {params['input_type']} ({output_key})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_damping_regimes_fig(t, m, k, f0, x0, v0, t_end, dt):
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    m_e = max(float(m), 1e-6)
    k_e = max(float(k), 1e-6)
    y_ss = f0 / k_e
    ax.axhline(y_ss, linestyle="--", linewidth=1.1, color="#0F2342", label=f"y_ss = {y_ss:.4g} m")
    ax.axhspan(0.98 * y_ss, 1.02 * y_ss, alpha=0.12, color="#16A34A", label="±2% Band")

    p_step = {"input_type": "Step", "f0": f0, "sine_w": 3.0, "sine_phase": 0.0, "ramp_slope": 1.0, "pulse_tp": 2.0}
    for zeta, name in [(0.3, "Underdamped"), (1.0, "Critically Damped"), (2.5, "Overdamped")]:
        c_val = 2.0 * zeta * math.sqrt(k_e * m_e)
        x_z, _ = analytic(t, x0, v0, "msd", m_e, k_e, c_val, p_step)
        line, = ax.plot(t, x_z, linewidth=1.9, label=f"{name} (ζ={zeta:.1f}, c={c_val:.2f})")
        ax.text(t[-1], x_z[-1], f" ζ={zeta:.1f}", color=line.get_color(), fontsize=8, va="center")
        met = step_metrics(t, x_z, "msd", "x", m_e, k_e, c_val, p_step)
        if met and met["settling_time_2pct"] is not None:
            ts = met["settling_time_2pct"]
            ax.scatter([ts], [float(np.interp(ts, t, x_z))], color=line.get_color(), s=34, zorder=6)

    ax.set_xlabel("Time t [s]")
    ax.set_ylabel("Displacement x [m]")
    ax.set_title("Configuration 3: Damping Regimes with Settling Markers")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_phase_portrait_fig(x, v, x0, v0, x_eq=None, title="Phase Portrait"):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(x, v, linewidth=1.8, label="Trajectory")
    step = max(1, len(x) // 14)
    xs, vs = x[::step], v[::step]
    if len(xs) > 1:
        ax.quiver(xs[:-1], vs[:-1], np.diff(xs), np.diff(vs), angles="xy", scale_units="xy", scale=1, width=0.006, alpha=0.75, label="Time direction")
    ax.scatter([x0], [v0], marker="o", s=60, zorder=6, label=f"Start ({x0:.3g}, {v0:.3g})")
    if x_eq is not None and np.isfinite(x_eq):
        ax.scatter([x_eq], [0.0], marker="*", s=130, zorder=7, label=f"Equilibrium ({x_eq:.3g}, 0)")
    ax.set_xlabel("Displacement x [m]")
    ax.set_ylabel("Velocity v [m/s]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _sync_from_slider(slider_key, num_key):
    st.session_state[num_key] = float(st.session_state[slider_key])


def _sync_from_num(num_key, slider_key, min_v, max_v):
    val = float(min(max_v, max(min_v, float(st.session_state[num_key]))))
    st.session_state[num_key] = val
    st.session_state[slider_key] = val


def _toggle_theme_callback():
    st.session_state.theme = "dark" if st.session_state.get("theme", "light") == "light" else "light"


def _set_c_value(c_val):
    val = float(min(1000.0, max(0.1, float(c_val))))
    st.session_state["c_slider"] = val
    st.session_state["c_num"] = val


def _add_case_callback():
    cfg_val = st.session_state.get("cfg_select", "msd")
    m_val = float(st.session_state.get("m_num", 1.0))
    k_val = float(st.session_state.get("k_num", 20.0))
    c_val = float(st.session_state.get("c_num", 5.0))
    st.session_state.cases.append({
        "label": f"m={m_val:.1f}, k={k_val:.1f}, c={c_val:.1f} ({cfg_val.upper()})",
        "cfg": cfg_val, "m": m_val, "k": k_val, "c": c_val,
        "x0": float(st.session_state.get("x0_input", 0.0)),
        "v0": float(st.session_state.get("v0_input", 0.0)),
        "params": {
            "input_type": st.session_state.get("inp_select", "Step"),
            "f0": float(st.session_state.get("f0_num", 1.0)),
            "sine_w": float(st.session_state.get("sine_w_num", 3.0)),
            "sine_phase": float(st.session_state.get("sine_phase_num", 0.0)),
            "ramp_slope": float(st.session_state.get("ramp_slope_num", 1.0)),
            "pulse_tp": float(st.session_state.get("pulse_tp_num", 2.0)),
            "rtol": float(st.session_state.get("rtol_input", 1e-8)),
            "atol": float(st.session_state.get("atol_input", 1e-10)),
        },
    })


def _clear_cases_callback():
    st.session_state.cases.clear()


def _load_config_json():
    uploaded = st.session_state.get("cfg_upload_file")
    if uploaded is None:
        return
    try:
        raw = json.loads(uploaded.getvalue().decode("utf-8"))
        if not isinstance(raw, dict):
            st.session_state["load_status"] = "Invalid JSON structure."
            return
        if raw.get("theme") in ("light", "dark"):
            st.session_state.theme = raw["theme"]
        if raw.get("config") in CONFIG_NAMES:
            st.session_state.cfg_select = raw["config"]
        p = raw.get("params", {})
        if isinstance(p, dict) and p.get("input_type") in INPUT_TYPES:
            st.session_state.inp_select = p["input_type"]
        for key, lo, hi, s_k, n_k in [
            ("m", 0.1, 100.0, "m_slider", "m_num"),
            ("k", 1.0, 10000.0, "k_slider", "k_num"),
            ("c", 0.1, 1000.0, "c_slider", "c_num"),
        ]:
            if key in raw:
                v = float(min(hi, max(lo, float(raw[key]))))
                st.session_state[s_k], st.session_state[n_k] = v, v
        if isinstance(p, dict):
            for key, lo, hi, s_k, n_k in [
                ("f0", 0.0, 100.0, "f0_slider", "f0_num"),
                ("sine_w", 0.1, 50.0, "sine_w_slider", "sine_w_num"),
                ("sine_phase", -180.0, 180.0, "sine_phase_slider", "sine_phase_num"),
                ("ramp_slope", 0.0, 50.0, "ramp_slope_slider", "ramp_slope_num"),
                ("pulse_tp", 0.1, 20.0, "pulse_tp_slider", "pulse_tp_num"),
            ]:
                if key in p:
                    v = float(min(hi, max(lo, float(p[key]))))
                    st.session_state[s_k], st.session_state[n_k] = v, v
            if "rtol" in p:
                st.session_state.rtol_input = float(p["rtol"])
            if "atol" in p:
                st.session_state.atol_input = float(p["atol"])
        if "x0" in raw:
            st.session_state.x0_input = float(raw["x0"])
        if "v0" in raw:
            st.session_state.v0_input = float(raw["v0"])
        if "t_end" in raw:
            st.session_state.t_end_input = float(min(60.0, max(0.5, float(raw["t_end"]))))
        if "dt" in raw:
            st.session_state.dt_input = float(min(0.2, max(0.005, float(raw["dt"]))))
        st.session_state["load_status"] = "Config loaded."
    except Exception as exc:
        st.session_state["load_status"] = f"Error: {exc}"


def _build_excel_bytes(headers, data_rows):
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Simulation"
        ws.append(headers)
        for r in data_rows:
            ws.append([float(v) for v in r])
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "simulation_results.xlsx"
    except Exception:
        csv_txt = "\n".join([",".join(headers)] + [",".join(f"{val:.8g}" for val in r) for r in data_rows])
        return csv_txt.encode("utf-8"), "text/csv", "simulation_results_excel_fallback.csv"


def inject_theme_css(is_light):
    if is_light:
        bg, panel, text, border = "#F8FAFC", "#FFFFFF", "#0F172A", "#CBD5E1"
    else:
        bg, panel, text, border = "#0B1120", "#111827", "#F8FAFC", "#334155"
    st.markdown(
        f"<style>.stApp{{background:{bg};color:{text};}}div[data-testid=stSidebar]{{background:{panel};border-right:1px solid {border};}}</style>",
        unsafe_allow_html=True,
    )


def init_state():
    defaults = {
        "theme": "light", "cfg_select": "msd", "inp_select": "Step",
        "m_slider": 1.0, "m_num": 1.0, "k_slider": 20.0, "k_num": 20.0, "c_slider": 5.0, "c_num": 5.0,
        "f0_slider": 1.0, "f0_num": 1.0, "sine_w_slider": 3.0, "sine_w_num": 3.0,
        "sine_phase_slider": 0.0, "sine_phase_num": 0.0, "ramp_slope_slider": 1.0, "ramp_slope_num": 1.0,
        "pulse_tp_slider": 2.0, "pulse_tp_num": 2.0,
        "x0_input": 0.0, "v0_input": 0.0, "t_end_input": 10.0, "dt_input": 0.01,
        "rtol_input": 1e-8, "atol_input": 1e-10, "cases": [],
    }
    for k_d, v_d in defaults.items():
        if k_d not in st.session_state:
            st.session_state[k_d] = v_d


def main():
    init_state()
    is_light = st.session_state.theme == "light"
    inject_theme_css(is_light)

    with st.sidebar:
        st.title("⚙️ Controls")
        st.button("Toggle Theme", on_click=_toggle_theme_callback)
        cfg_key = st.selectbox("Configuration", list(CONFIG_NAMES.keys()), format_func=lambda x: CONFIG_NAMES[x], key="cfg_select")
        inp_type = st.selectbox("Input Type", INPUT_TYPES, key="inp_select")
        st.slider("Mass m [kg]", 0.1, 100.0, key="m_slider", on_change=_sync_from_slider, args=("m_slider", "m_num"))
        st.number_input("m", 0.1, 100.0, key="m_num", on_change=_sync_from_num, args=("m_num", "m_slider", 0.1, 100.0))
        st.slider("Stiffness k [N/m]", 1.0, 10000.0, key="k_slider", on_change=_sync_from_slider, args=("k_slider", "k_num"))
        st.number_input("k", 1.0, 10000.0, key="k_num", on_change=_sync_from_num, args=("k_num", "k_slider", 1.0, 10000.0))
        st.slider("Damping c [N·s/m]", 0.1, 1000.0, key="c_slider", on_change=_sync_from_slider, args=("c_slider", "c_num"))
        st.number_input("c", 0.1, 1000.0, key="c_num", on_change=_sync_from_num, args=("c_num", "c_slider", 0.1, 1000.0))
        st.slider("Force F0 [N]", 0.0, 100.0, key="f0_slider", on_change=_sync_from_slider, args=("f0_slider", "f0_num"))
        st.number_input("F0", 0.0, 100.0, key="f0_num", on_change=_sync_from_num, args=("f0_num", "f0_slider", 0.0, 100.0))
        st.slider("Pulse Tp [s]", 0.1, 20.0, key="pulse_tp_slider", on_change=_sync_from_slider, args=("pulse_tp_slider", "pulse_tp_num"))
        st.number_input("Tp", 0.1, 20.0, key="pulse_tp_num", on_change=_sync_from_num, args=("pulse_tp_num", "pulse_tp_slider", 0.1, 20.0))
        st.number_input("x0 [m]", key="x0_input")
        st.number_input("v0 [m/s]", key="v0_input")
        st.number_input("t_end [s]", 0.5, 60.0, key="t_end_input")
        st.number_input("dt [s]", 0.005, 0.2, key="dt_input")
        st.file_uploader("Load JSON Config", type=["json"], key="cfg_upload_file", on_change=_load_config_json)
        st.button("Add Case", on_click=_add_case_callback)
        st.button("Clear Cases", on_click=_clear_cases_callback)

    m_val = float(st.session_state.m_num)
    k_val = float(st.session_state.k_num)
    c_val = float(st.session_state.c_num)
    params = {
        "input_type": inp_type,
        "f0": float(st.session_state.f0_num),
        "sine_w": float(st.session_state.sine_w_num),
        "sine_phase": float(st.session_state.sine_phase_num),
        "ramp_slope": float(st.session_state.ramp_slope_num),
        "pulse_tp": float(st.session_state.pulse_tp_num),
        "rtol": float(st.session_state.rtol_input),
        "atol": float(st.session_state.atol_input),
    }
    x0 = float(st.session_state.x0_input)
    v0 = float(st.session_state.v0_input)
    t_end = float(st.session_state.t_end_input)
    dt = float(st.session_state.dt_input)

    t = np.arange(0.0, t_end + 1e-12, dt)
    x_ana, v_ana = analytic(t, x0, v0, cfg_key, m_val, k_val, c_val, params)
    x_num, v_num = numeric(t, x0, v0, cfg_key, m_val, k_val, c_val, params)
    drv = derived(t, x_ana, v_ana, cfg_key, m_val, k_val, c_val, params)
    info = system_metrics(cfg_key, m_val, k_val, c_val)
    ode_txt, tf_txt, ss_txt = model_equations_text(cfg_key, info["m"], info["k"], info["c"])

    st.title("Dynamic Modeling & Simulation of Mass–Spring–Damper Systems")
    st.caption(f"Stability: {info['stability']} | {ode_txt}")

    tab1, tab2, tab3, tab4 = st.tabs(["Responses & Markers", "Damping Regimes", "Phase Portrait", "Data & Export"])

    with tab1:
        st.pyplot(plot_response_fig(t, x_ana, v_ana, x_num, v_num, cfg_key, "x", m_val, k_val, c_val, params))
        st.pyplot(plot_response_fig(t, x_ana, v_ana, x_num, v_num, cfg_key, "v", m_val, k_val, c_val, params))
        fig_f, ax_f = plt.subplots(figsize=(8.8, 2.8))
        ax_f.plot(t, drv["f"], label="F(t)")
        ax_f.plot(t, drv["fk"], "--", label="Fk = k·x")
        ax_f.plot(t, drv["fc"], ":", label="Fc = c·v")
        if inp_type == "Pulse":
            ax_f.axvline(params["pulse_tp"], linestyle="-.", color="#64748B", label=f"t_off={params['pulse_tp']:.2f}s")
        ax_f.grid(True, alpha=0.3)
        ax_f.legend(loc="best", fontsize=8)
        fig_f.tight_layout()
        st.pyplot(fig_f)

    with tab2:
        st.pyplot(plot_damping_regimes_fig(t, m_val, k_val, params["f0"], x0, v0, t_end, dt))

    with tab3:
        x_eq = (params["f0"] / info["k"]) if (cfg_key == "msd" and info["k"] > 0 and inp_type == "Step") else None
        st.pyplot(plot_phase_portrait_fig(x_ana, v_ana, x0, v0, x_eq=x_eq))

    with tab4:
        headers = ["t", "F", "x_ana", "v_ana", "x_num", "v_num", "abs_err_x", "abs_err_v"]
        rows = np.column_stack([t, drv["f"], x_ana, v_ana, x_num, v_num, np.abs(x_ana - x_num), np.abs(v_ana - v_num)])
        csv_bytes = ("\n".join([",".join(headers)] + [",".join(f"{val:.8g}" for val in r) for r in rows])).encode("utf-8")
        st.download_button("Download CSV", data=csv_bytes, file_name="simulation_results.csv", mime="text/csv")
        xlsx_bytes, xlsx_mime, xlsx_name = _build_excel_bytes(headers, rows)
        st.download_button("Download Excel", data=xlsx_bytes, file_name=xlsx_name, mime=xlsx_mime)
        cfg_json = json.dumps({"theme": st.session_state.theme, "config": cfg_key, "x0": x0, "v0": v0, "t_end": t_end, "dt": dt, "m": m_val, "k": k_val, "c": c_val, "params": params}, indent=2)
        st.download_button("Download Config JSON", data=cfg_json, file_name="config.json", mime="application/json")


if __name__ == "__main__":
    main()

