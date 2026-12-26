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


def _sanitize_list(arr):
    arr_clean = np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return [float(v) for v in arr_clean]


def effective_params(config_key, m, k, c):
    m_eff = max(float(m), 1e-6)
    if config_key == "ms":
        return m_eff, max(float(k), 0.0), 0.0
    if config_key == "md":
        return m_eff, 0.0, max(float(c), 0.0)
    return m_eff, max(float(k), 0.0), max(float(c), 0.0)


def model_equations_text(config_key, m_e, k_e, c_e):
    if config_key == "ms":
        ode = f"m·x'' + k·x = F(t) → x'' + ({k_e/m_e:.4g})x = F(t)/{m_e:.4g}"
        tf_x = f"X(s)/F(s) = 1 / ({m_e:.4g}s² + {k_e:.4g}) [Zero IC]"
        tf_v = f"V(s)/F(s) = s / ({m_e:.4g}s² + {k_e:.4g}) [Zero IC]"
        laplace = f"(m·s² + k)X(s) = F(s) + m·s·x(0) + m·v(0)"
        ss = f"states=[x, v]ᵀ, input=F, outputs=[x, v]: A=[[0, 1], [{-k_e/m_e:.4g}, 0]], B=[[0], [{1/m_e:.4g}]]"
    elif config_key == "md":
        tau = m_e / max(c_e, 1e-12)
        ode = f"m·v' + c·v = F(t) → v' + (1/τ)v = F(t)/m, τ = {tau:.4g} s"
        tf_x = f"X(s)/F(s) = 1 / (s·({m_e:.4g}s + {c_e:.4g})) [Zero IC]"
        tf_v = f"V(s)/F(s) = 1 / ({m_e:.4g}s + {c_e:.4g}) [Zero IC]"
        laplace = f"(m·s + c)V(s) = F(s) + m·v(0),  X(s) = (V(s) + x(0))/s"
        ss = f"states=[x, v]ᵀ, input=F, outputs=[x, v]: A=[[0, 1], [0, {-c_e/m_e:.4g}]], B=[[0], [{1/m_e:.4g}]]"
    else:
        ode = f"m·x'' + c·x' + k·x = F(t)"
        tf_x = f"X(s)/F(s) = 1 / ({m_e:.4g}s² + {c_e:.4g}s + {k_e:.4g}) [Zero IC]"
        tf_v = f"V(s)/F(s) = s / ({m_e:.4g}s² + {c_e:.4g}s + {k_e:.4g}) [Zero IC]"
        laplace = f"(m·s² + c·s + k)X(s) = F(s) + (m·s + c)x(0) + m·v(0)"
        ss = f"states=[x, v]ᵀ, input=F, outputs=[x, v]: A=[[0, 1], [{-k_e/m_e:.4g}, {-c_e/m_e:.4g}]], B=[[0], [{1/m_e:.4g}]]"
    return ode, tf_x, tf_v, laplace, ss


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


def mass_range_analysis(config_key, m, k, c):
    m_val = float(m)
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    if m_val < 2.0:
        band, note = "Low Mass (<2 kg)", "Faster acceleration for same force; lower inertia."
    elif m_val <= 8.0:
        band, note = "Medium Mass (2–8 kg)", "Balanced inertia and transient response."
    else:
        band, note = "High Mass (>8 kg)", "Higher inertia; slower acceleration and shock resistance."

    extra = ""
    if config_key in ("ms", "msd") and k_e > 0:
        wn = math.sqrt(k_e / m_e)
        extra = f" ωn={wn:.3f} rad/s."
        if config_key == "msd" and c_e > 0:
            zeta = c_e / (2.0 * math.sqrt(k_e * m_e))
            extra += f" ζ={zeta:.3f}."
    elif config_key == "md" and c_e > 0:
        extra = f" τ={m_e / c_e:.3f} s."
    return {"band": band, "summary": note + extra, "plot_tag": f"{band}: {note}"}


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
            info["stability_short"] = "Undamped"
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


@st.cache_data(show_spinner=False)
def analytic_cached(t_tuple, x0, v0, config_key, m, k, c, params_json):
    t = np.asarray(t_tuple, dtype=float)
    params = json.loads(params_json)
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

    if kind == "Pulse" and 0.0 < tp < t[-1]:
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


@st.cache_data(show_spinner=False)
def numeric_cached(t_tuple, x0, v0, config_key, m, k, c, params_json):
    t = np.asarray(t_tuple, dtype=float)
    params = json.loads(params_json)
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
    settled = True
    if len(outside) == 0:
        ts = float(t[0])
    elif outside[-1] < len(t) - 1:
        i = int(outside[-1])
        bound = y_final + band if y[i] > y_final else y_final - band
        ts = _interp_crossing_time(t[i], y[i], t[i + 1], y[i + 1], bound)
    else:
        ts = None
        settled = False

    return {
        "output_key": output_key, "unit": unit, "final_val": y_final,
        "band_half": band, "overshoot_pct": os_pct, "peak_t": float(t[peak_idx]),
        "peak_val": peak_val, "settling_time_2pct": ts, "settled": settled,
    }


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
        return buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "simulation_results.xlsx", False
    except Exception:
        csv_txt = "\n".join([",".join(headers)] + [",".join(f"{val:.8g}" for val in r) for row in data_rows])
        return csv_txt.encode("utf-8"), "text/csv", "simulation_results_excel_fallback.csv", True


def inject_theme_css(is_light):
    if is_light:
        bg, panel, fg, border, accent = "#ffffff", "#f8fafc", "#0f172a", "#cbd5e1", "#2563eb"
    else:
        bg, panel, fg, border, accent = "#0f172a", "#1e293b", "#f8fafc", "#334155", "#3b82f6"
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {fg}; }}
        section[data-testid="stSidebar"] {{ background-color: {panel}; border-right: 1px solid {border}; }}
        .stButton > button {{ background-color: {accent}; color: #ffffff; border: none; border-radius: 6px; font-weight: 600; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_interactive_stage(payload, is_light):
    data_json = json.dumps(payload, allow_nan=False)
    theme_mode = "light" if is_light else "dark"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js"></script>
      <style>
        * {{ box-sizing: border-box; font-family: "Segoe UI", Arial, sans-serif; }}
        body {{
          margin: 0; padding: 6px;
          background: {"#ffffff" if is_light else "#0f172a"};
          color: {"#0f172a" if is_light else "#f8fafc"};
        }}
        .toolbar {{
          display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
          padding: 8px 10px; border-radius: 8px;
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
          margin-bottom: 8px;
        }}
        button {{
          background: {"#2563eb" if is_light else "#3b82f6"};
          color: #ffffff; border: none; border-radius: 6px;
          padding: 6px 11px; font-weight: 600; cursor: pointer; font-size: 12.5px;
        }}
        button.secondary {{
          background: {"#e2e8f0" if is_light else "#334155"};
          color: {"#0f172a" if is_light else "#f8fafc"};
        }}
        .readout {{ margin-left: auto; font-family: Consolas, monospace; font-size: 12px; font-weight: 600; }}
        .grid-top {{ display: grid; grid-template-columns: 1.05fr 1.95fr; gap: 10px; margin-bottom: 10px; }}
        .grid-plots {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
        .panel {{
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
          border-radius: 8px; padding: 8px;
        }}
        .panel-header {{ display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 700; margin-bottom: 4px; }}
        .zoom-btn {{ padding: 2px 8px; font-size: 11px; }}
        canvas {{ width: 100%; display: block; border-radius: 6px; background: {"#ffffff" if is_light else "#131c2e"}; cursor: crosshair; }}
        .regime-footer {{
          margin-top: 6px; padding: 5px 8px; border-radius: 6px;
          font-family: Consolas, monospace; font-size: 11.5px; font-weight: 700;
          background: {"#eff6ff" if is_light else "#1e293b"};
          border: 1px solid {"#bfdbfe" if is_light else "#334155"};
          color: {"#1e3a8a" if is_light else "#93c5fd"};
        }}
        .checks {{
          display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; margin-bottom: 8px;
          padding: 6px 10px; border-radius: 8px;
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
        }}
        .checks label {{ display: inline-flex; align-items: center; gap: 4px; cursor: pointer; font-weight: 600; }}
        #liveDetails {{
          font-family: Consolas, monospace; font-size: 11.8px; line-height: 1.6;
          padding: 6px; word-wrap: break-word; overflow-wrap: anywhere;
        }}
      </style>
    </head>
    <body>
      <div class="toolbar">
        <button id="btnRun">▶ Run</button>
        <button id="btnPause" class="secondary">⏸ Pause</button>
        <button id="btnReset" class="secondary">⟲ Reset</button>
        <button id="btnSavePng" class="secondary">💾 PNG</button>
        <button id="btnSavePdf" class="secondary">📄 PDF</button>
        <span style="font-size:12px;font-weight:600;">Speed:</span>
        <select id="speedSel">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
        <input id="timeSlider" type="range" min="0" max="100" value="0" style="flex:1;min-width:120px;" />
        <div id="readout" class="readout">t = 0.00 s | x = 0.0000 m</div>
      </div>

      <div class="checks">
        <label><input type="checkbox" id="chkX" checked /> x [m]</label>
        <label><input type="checkbox" id="chkV" /> v [m/s]</label>
        <label><input type="checkbox" id="chkA" /> a [m/s²]</label>
        <label><input type="checkbox" id="chkFk" /> Fk [N]</label>
        <label><input type="checkbox" id="chkFc" /> Fc [N]</label>
        <label><input type="checkbox" id="chkF" /> F [N]</label>
        <label><input type="checkbox" id="chkRk" checked /> RK45</label>
        <label><input type="checkbox" id="chkZiZs" /> ZI/ZS</label>
        <label><input type="checkbox" id="chkStepBand" checked /> Band/OS</label>
        <label><input type="checkbox" id="chkAnnot" checked /> Labels</label>
        <label><input type="checkbox" id="chkCases" checked /> Cases</label>
      </div>

      <div class="grid-top" id="topGrid">
        <div class="panel" id="schemPanel">
          <div class="panel-header">
            <span>Physical Schematic (Visual Scale)</span>
            <button class="zoom-btn secondary" id="btnZoomSchem">🔍 Enlarge</button>
          </div>
          <canvas id="schemCanvas" height="215"></canvas>
        </div>
        <div class="panel" id="infoPanel">
          <div class="panel-header"><span>Live Inspector & Metrics</span></div>
          <div id="liveDetails"></div>
        </div>
      </div>

      <div class="grid-plots" id="plotsGrid">
        <div class="panel" id="timePanel">
          <div class="panel-header">
            <span>Time Response</span>
            <button class="zoom-btn secondary" id="btnZoomTime">🔍 Enlarge</button>
          </div>
          <canvas id="timeCanvas" height="295"></canvas>
          <div id="regimeFooter" class="regime-footer"></div>
        </div>
        <div class="panel" id="phasePanel">
          <div class="panel-header">
            <span>Phase Portrait (x vs. v)</span>
            <button class="zoom-btn secondary" id="btnZoomPhase">🔍 Enlarge</button>
          </div>
          <canvas id="phaseCanvas" height="295"></canvas>
          <div id="phaseFooter" class="regime-footer"></div>
        </div>
      </div>

      <script>
        const SIM = {data_json};
        const isLight = "{theme_mode}" === "light";
        const COL = {{
          fg: isLight ? "#0f172a" : "#f8fafc",
          muted: isLight ? "#64748b" : "#94a3b8",
          grid: isLight ? "#e2e8f0" : "#26344d",
          line: isLight ? "#1d4ed8" : "#60a5fa",
          rk: isLight ? "#dc2626" : "#f87171",
          zi: isLight ? "#059669" : "#34d399",
          zs: isLight ? "#7c3aed" : "#c084fc",
          vel: isLight ? "#0284c7" : "#38bdf8",
          acc: isLight ? "#d97706" : "#fbbf24",
          fk: isLight ? "#0d9488" : "#2dd4bf",
          fc: isLight ? "#db2777" : "#f472b6",
          force: isLight ? "#dc2626" : "#f87171",
          bandFill: isLight ? "rgba(21,128,61,0.14)" : "rgba(74,222,128,0.15)",
          massFill: isLight ? "#dbeafe" : "#1e3a5f",
          canvasBg: isLight ? "#ffffff" : "#131c2e",
          tagBg: isLight ? "rgba(255,255,255,0.95)" : "rgba(15,23,42,0.94)"
        }};
        const CASE_COLORS = ["#f59e0b", "#10b981", "#ec4899", "#8b5cf6", "#06b6d4"];
        const N = SIM.t.length;
        let idx = 0, playing = false, hasRun = false, lastFrameTime = null, simClock = SIM.t[0] || 0;

        const btnRun = document.getElementById("btnRun"), btnPause = document.getElementById("btnPause");
        const btnReset = document.getElementById("btnReset"), btnSavePng = document.getElementById("btnSavePng");
        const btnSavePdf = document.getElementById("btnSavePdf"), speedSel = document.getElementById("speedSel");
        const timeSlider = document.getElementById("timeSlider"), readout = document.getElementById("readout");
        const liveDetails = document.getElementById("liveDetails");
        const regimeFooter = document.getElementById("regimeFooter");
        const phaseFooter = document.getElementById("phaseFooter");
        const schemCanvas = document.getElementById("schemCanvas"), timeCanvas = document.getElementById("timeCanvas"), phaseCanvas = document.getElementById("phaseCanvas");
        timeSlider.max = Math.max(0, N - 1);

        function interpAtTime(tArr, yArr, tTarget) {{
          if (!tArr || !tArr.length) return 0;
          if (tTarget <= tArr[0]) return yArr[0];
          if (tTarget >= tArr[tArr.length - 1]) return yArr[yArr.length - 1];
          let lo = 0, hi = tArr.length - 1;
          while (hi - lo > 1) {{
            const mid = (lo + hi) >> 1;
            if (tArr[mid] <= tTarget) lo = mid; else hi = mid;
          }}
          const dt = tArr[hi] - tArr[lo];
          if (Math.abs(dt) < 1e-12) return yArr[lo];
          return yArr[lo] + ((tTarget - tArr[lo]) / dt) * (yArr[hi] - yArr[lo]);
        }}

        function setupHiDPI(canvas, logicalHeight) {{
          const dpr = window.devicePixelRatio || 1;
          const w = Math.max(240, Math.floor(canvas.getBoundingClientRect().width));
          canvas.width = Math.floor(w * dpr); canvas.height = Math.floor(logicalHeight * dpr);
          const ctx = canvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          return {{ ctx, w, h: logicalHeight }};
        }}

        function drawSpring(ctx, x0, x1, y, coils, amp) {{
          const span = Math.max(12, x1 - x0), lead = span * 0.12, step = (span * 0.76) / (coils * 2);
          ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 + lead, y);
          for (let i = 0; i < coils * 2; i++) ctx.lineTo(x0 + lead + (i + 0.5) * step, y + (i % 2 === 0 ? -amp : amp));
          ctx.lineTo(x1 - lead, y); ctx.lineTo(x1, y); ctx.stroke();
        }}

        function drawDamper(ctx, x0, x1, y) {{
          const span = Math.max(24, x1 - x0), c0 = x0 + span * 0.15, c1 = x0 + span * 0.65;
          const px = Math.max(c0 + 6, Math.min(c1 - 4, x1 - span * 0.15));
          ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(c0, y); ctx.moveTo(c0, y - 8); ctx.lineTo(c1, y - 8);
          ctx.moveTo(c0, y + 8); ctx.lineTo(c1, y + 8); ctx.moveTo(c0, y - 8); ctx.lineTo(c0, y + 8); ctx.stroke();
          ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(px, y - 6); ctx.lineTo(px, y + 6); ctx.stroke();
          ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(px, y); ctx.lineTo(x1, y); ctx.stroke();
        }}

        function drawArrowCallout(ctx, rect, x, y, dx, dy, text, color) {{
          ctx.save();
          ctx.font = "bold 9.5px Consolas";
          const lines = String(text).split("\\n");
          const padX = 5, lineH = 12;
          const boxW = Math.max(...lines.map(l => ctx.measureText(l).width)) + padX * 2;
          const boxH = lines.length * lineH + 4;
          let bx = x + dx, by = y + dy;
          if (bx + boxW > rect.right - 4) bx = Math.max(rect.left + 4, x - dx - boxW);
          if (bx < rect.left + 4) bx = rect.left + 4;
          if (by < rect.top + 4) by = rect.top + 4;
          if (by + boxH > rect.bottom - 4) by = Math.max(rect.top + 4, rect.bottom - boxH - 4);
          const startX = bx + (bx + boxW < x ? boxW : (bx > x ? 0 : boxW * 0.5));
          const startY = by + (by + boxH < y ? boxH : (by > y ? 0 : boxH * 0.5));
          ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.moveTo(startX, startY); ctx.lineTo(x, y); ctx.stroke();
          const ang = Math.atan2(y - startY, x - startX), hl = 7;
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x - hl * Math.cos(ang - 0.45), y - hl * Math.sin(ang - 0.45));
          ctx.lineTo(x - hl * Math.cos(ang + 0.45), y - hl * Math.sin(ang + 0.45));
          ctx.closePath(); ctx.fill();
          ctx.fillStyle = COL.tagBg; ctx.fillRect(bx, by, boxW, boxH);
          ctx.strokeStyle = color; ctx.lineWidth = 1.1; ctx.strokeRect(bx, by, boxW, boxH);
          ctx.fillStyle = COL.fg;
          lines.forEach((ln, i) => ctx.fillText(ln, bx + padX, by + 10 + i * lineH));
          ctx.restore();
        }}

        function renderSchematic() {{
          const h = document.getElementById("schemPanel").dataset.large === "1" ? 320 : 215;
          const {{ ctx, w, h: ch }} = setupHiDPI(schemCanvas, h);
          ctx.fillStyle = COL.canvasBg; ctx.fillRect(0, 0, w, ch);
          const xVal = SIM.x[idx] || 0, fVal = SIM.f[idx] || 0;
          const wallX = 44, topY = 24, botY = ch - 30, midY = (topY + botY) * 0.5;
          ctx.strokeStyle = COL.fg; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(wallX, topY); ctx.lineTo(wallX, botY); ctx.stroke();
          ctx.lineWidth = 1.4;
          for (let hy = topY; hy <= botY; hy += 12) {{ ctx.beginPath(); ctx.moveTo(wallX - 10, hy + 6); ctx.lineTo(wallX, hy); ctx.stroke(); }}
          const eqX = Math.min(w * 0.45, wallX + 190);
          ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = COL.muted; ctx.beginPath(); ctx.moveTo(eqX, topY - 4); ctx.lineTo(eqX, botY + 4); ctx.stroke(); ctx.restore();
          const dispPx = Math.max(-65, Math.min(65, xVal * 320));
          const massW = 48, massH = 50, mCx = eqX + dispPx, mLeft = mCx - massW * 0.5, mRight = mCx + massW * 0.5;
          ctx.strokeStyle = COL.fg; ctx.lineWidth = 2; ctx.fillStyle = COL.fg; ctx.font = "bold 11px Segoe UI";
          if (SIM.config === "ms") {{ drawSpring(ctx, wallX, mLeft, midY, 6, 8); ctx.fillText("k", (wallX + mLeft) * 0.5 - 3, midY - 14); }}
          else if (SIM.config === "md") {{ drawDamper(ctx, wallX, mLeft, midY); ctx.fillText("c", (wallX + mLeft) * 0.5 - 3, midY - 14); }}
          else {{ drawSpring(ctx, wallX, mLeft, midY - 17, 5, 6); drawDamper(ctx, wallX, mLeft, midY + 17); ctx.fillText("k", (wallX + mLeft) * 0.5 - 3, midY - 26); ctx.fillText("c", (wallX + mLeft) * 0.5 - 3, midY + 32); }}
          ctx.fillStyle = COL.massFill; ctx.fillRect(mLeft, midY - massH * 0.5, massW, massH); ctx.strokeRect(mLeft, midY - massH * 0.5, massW, massH);
          ctx.fillStyle = COL.fg; ctx.font = "bold 13px Segoe UI"; ctx.fillText("m", mCx - 5, midY + 5);
          if (Math.abs(fVal) > 1e-6) {{
            const sgn = fVal >= 0 ? 1 : -1, len = Math.max(18, Math.min(54, Math.abs(fVal) * 32));
            const ax0 = sgn > 0 ? mRight : mLeft, ax1 = ax0 + sgn * len;
            ctx.strokeStyle = COL.force; ctx.fillStyle = COL.force; ctx.lineWidth = 2.5;
            ctx.beginPath(); ctx.moveTo(ax0, midY); ctx.lineTo(ax1, midY); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(ax1, midY); ctx.lineTo(ax1 - sgn * 8, midY - 5); ctx.lineTo(ax1 - sgn * 8, midY + 5); ctx.closePath(); ctx.fill();
            ctx.font = "bold 11px Segoe UI"; ctx.fillText("F(t)", (ax0 + ax1) * 0.5 - 10, midY - 10);
          }}
          ctx.fillStyle = COL.muted; ctx.font = "bold 11px Segoe UI";
          ctx.fillText(`${{SIM.stability_short}} · ${{SIM.mass_band}} (clamped ±65px)`, wallX, ch - 6);
        }}

        function drawLegend(ctx, items, x, y) {{
          let cx = x;
          ctx.font = "bold 10.5px Segoe UI";
          for (const it of items) {{
            ctx.fillStyle = it.color; ctx.fillRect(cx, y - 7, 12, 3.5);
            ctx.fillStyle = COL.fg; ctx.fillText(it.label, cx + 16, y);
            cx += ctx.measureText(it.label).width + 28;
          }}
        }}

        function getPlotRect(w, h) {{ return {{ left: 58, right: w - 16, top: 38, bottom: h - 34 }}; }}

        function drawCurve(ctx, xs, ys, xMin, xMax, yMin, yMax, rect, color, lw, dash, markersOnly) {{
          const pw = rect.right - rect.left, ph = rect.bottom - rect.top;
          const xSpan = Math.max(1e-12, xMax - xMin), ySpan = Math.max(1e-12, yMax - yMin);
          const toPx = (vx) => rect.left + ((vx - xMin) / xSpan) * pw;
          const toPy = (vy) => rect.bottom - ((vy - yMin) / ySpan) * ph;
          ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
          if (dash && dash.length) ctx.setLineDash(dash);
          if (!markersOnly) {{
            ctx.beginPath();
            for (let i = 0; i < xs.length; i++) {{
              const px = toPx(xs[i]), py = toPy(ys[i]);
              if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            }}
            ctx.stroke();
          }} else {{
            const stride = Math.max(1, Math.floor(N / 75));
            for (let i = 0; i < xs.length; i += stride) {{
              ctx.beginPath(); ctx.arc(toPx(xs[i]), toPy(ys[i]), 2.8, 0, Math.PI * 2); ctx.fill();
            }}
          }}
          ctx.restore();
        }}

        function renderTimePlot() {{
          const h = document.getElementById("timePanel").dataset.large === "1" ? 440 : 295;
          const {{ ctx, w, h: ch }} = setupHiDPI(timeCanvas, h);
          ctx.fillStyle = COL.canvasBg; ctx.fillRect(0, 0, w, ch);
          const rect = getPlotRect(w, ch);
          const tMin = SIM.t[0] || 0, tMax = Math.max(tMin + 1e-9, SIM.t[N - 1] || 0), tCur = SIM.t[idx] || 0;

          const showX = document.getElementById("chkX").checked, showV = document.getElementById("chkV").checked;
          const showA = document.getElementById("chkA").checked, showFk = document.getElementById("chkFk").checked;
          const showFc = document.getElementById("chkFc").checked, showF = document.getElementById("chkF").checked;
          const showRk = document.getElementById("chkRk").checked, showZiZs = document.getElementById("chkZiZs").checked;
          const showStepBand = document.getElementById("chkStepBand").checked;
          const showAnnot = document.getElementById("chkAnnot").checked;
          const showCases = document.getElementById("chkCases").checked;

          const stepOutKey = SIM.step_output_key || null;
          const outputMatchesPlot = (stepOutKey === "x" && showX) || (stepOutKey === "v" && showV);
          const hasDispStepBand = showStepBand && outputMatchesPlot && SIM.step_final !== null && SIM.step_final !== undefined;

          let allVals = [];
          if (showX) allVals = allVals.concat(SIM.x);
          if (showV) allVals = allVals.concat(SIM.v);
          if (showA) allVals = allVals.concat(SIM.a);
          if (showFk) allVals = allVals.concat(SIM.fk);
          if (showFc) allVals = allVals.concat(SIM.fc);
          if (showF) allVals = allVals.concat(SIM.f);
          if (showRk && showX) allVals = allVals.concat(SIM.x_rk);
          if (showZiZs) allVals = allVals.concat(SIM.x_zi, SIM.x_zs);
          if (hasDispStepBand) allVals.push(SIM.step_final, SIM.step_peak_val);
          if (showCases && SIM.cases) for (const cItem of SIM.cases) allVals = allVals.concat(cItem.x);
          if (!allVals.length) allVals = [0, 1];

          let yMin = Math.min(...allVals), yMax = Math.max(...allVals);
          if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || Math.abs(yMax - yMin) < 1e-9) {{ yMin = -0.1; yMax = 0.1; }}
          const pad = 0.16 * (yMax - yMin); yMin -= pad; yMax += pad;

          const toPy = (vy) => rect.bottom - ((vy - yMin) / Math.max(1e-12, yMax - yMin)) * (rect.bottom - rect.top);
          const toPx = (vx) => rect.left + ((vx - tMin) / (tMax - tMin)) * (rect.right - rect.left);

          ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
          for (let g = 0; g <= 5; g++) {{
            const gy = rect.top + (g / 5) * (rect.bottom - rect.top);
            ctx.beginPath(); ctx.moveTo(rect.left, gy); ctx.lineTo(rect.right, gy); ctx.stroke();
            ctx.fillStyle = COL.muted; ctx.font = "10px Consolas";
            ctx.fillText((yMax - (g / 5) * (yMax - yMin)).toFixed(2), 6, gy + 3);
          }}
          for (let gx = 0; gx <= 5; gx++) {{
            const px = rect.left + (gx / 5) * (rect.right - rect.left);
            ctx.beginPath(); ctx.moveTo(px, rect.top); ctx.lineTo(px, rect.bottom); ctx.stroke();
            ctx.fillStyle = COL.muted; ctx.font = "10px Consolas";
            ctx.fillText((tMin + (gx / 5) * (tMax - tMin)).toFixed(1) + "s", px - 10, rect.bottom + 14);
          }}

          if (hasDispStepBand) {{
            const yf = SIM.step_final, hb = SIM.step_band_half || 0;
            const yTop = Math.max(rect.top, Math.min(rect.bottom, toPy(yf + hb))), yBot = Math.max(rect.top, Math.min(rect.bottom, toPy(yf - hb)));
            ctx.fillStyle = COL.bandFill; ctx.fillRect(rect.left, Math.min(yTop, yBot), rect.right - rect.left, Math.abs(yBot - yTop) || 3);
            ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = COL.fg; ctx.lineWidth = 1.2;
            const pyFinal = toPy(yf);
            ctx.beginPath(); ctx.moveTo(rect.left, pyFinal); ctx.lineTo(rect.right, pyFinal); ctx.stroke(); ctx.restore();
          }}

          if (showAnnot && SIM.input_type === "Pulse") {{
            const tp = SIM.pulse_tp || 0;
            ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = COL.muted; ctx.lineWidth = 1.1;
            const px0 = toPx(tMin), pxOff = toPx(tp);
            ctx.beginPath(); ctx.moveTo(px0, rect.top); ctx.lineTo(px0, rect.bottom); ctx.stroke();
            if (pxOff >= rect.left && pxOff <= rect.right) {{
              ctx.beginPath(); ctx.moveTo(pxOff, rect.top); ctx.lineTo(pxOff, rect.bottom); ctx.stroke();
              ctx.fillStyle = COL.fg; ctx.font = "bold 9.5px Consolas";
              ctx.fillText(`t_off=${{tp.toFixed(2)}}s (Free Decay →)`, pxOff + 4, rect.top + 12);
            }}
            ctx.restore();
          }}

          ctx.strokeStyle = COL.fg; ctx.strokeRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top);
          const end = Math.min(N, idx + 1), tSub = SIM.t.slice(0, end);
          const legend = [];
          if (showX) {{ drawCurve(ctx, tSub, SIM.x.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.line, 2.2, [], false); legend.push({{ label: "x", color: COL.line }}); }}
          if (showV) {{ drawCurve(ctx, tSub, SIM.v.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.vel, 1.6, [5, 4], false); legend.push({{ label: "v", color: COL.vel }}); }}
          if (showA) {{ drawCurve(ctx, tSub, SIM.a.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.acc, 1.5, [6, 3, 2, 3], false); legend.push({{ label: "a", color: COL.acc }}); }}
          if (showFk) {{ drawCurve(ctx, tSub, SIM.fk.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.fk, 1.5, [], false); legend.push({{ label: "Fk", color: COL.fk }}); }}
          if (showFc) {{ drawCurve(ctx, tSub, SIM.fc.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.fc, 1.5, [], false); legend.push({{ label: "Fc", color: COL.fc }}); }}
          if (showF) {{ drawCurve(ctx, tSub, SIM.f.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.force, 1.5, [2, 3], false); legend.push({{ label: "F", color: COL.force }}); }}
          if (showRk && showX) {{ drawCurve(ctx, tSub, SIM.x_rk.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.rk, 1.5, [], true); legend.push({{ label: "RK45", color: COL.rk }}); }}
          if (showZiZs) {{
            drawCurve(ctx, tSub, SIM.x_zi.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.zi, 1.6, [5, 3], false);
            drawCurve(ctx, tSub, SIM.x_zs.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.zs, 1.6, [6, 3, 2, 3], false);
            legend.push({{ label: "ZI", color: COL.zi }}, {{ label: "ZS", color: COL.zs }});
          }}
          if (showCases && SIM.cases) {{
            SIM.cases.forEach((cItem, cIdx) => {{
              const cc = CASE_COLORS[cIdx % CASE_COLORS.length];
              drawCurve(ctx, tSub, cItem.x.slice(0, end), tMin, tMax, yMin, yMax, rect, cc, 1.6, [5, 3], false);
            }});
          }}
          drawLegend(ctx, legend, rect.left + 4, rect.top - 10);

          if (showAnnot && hasRun) {{
            if (SIM.input_type === "Step" && outputMatchesPlot && SIM.step_final !== null && SIM.step_final !== undefined) {{
              const unit = SIM.step_unit || "m";
              if (SIM.step_peak_t !== null && SIM.step_peak_t !== undefined && tCur >= SIM.step_peak_t && SIM.step_os_pct > 0.05) {{
                const pxP = toPx(SIM.step_peak_t), pyP = toPy(SIM.step_peak_val);
                ctx.fillStyle = "#dc2626"; ctx.beginPath(); ctx.arc(pxP, pyP, 4, 0, Math.PI * 2); ctx.fill();
                drawArrowCallout(ctx, rect, pxP, pyP, 18, -32, `Peak=${{SIM.step_peak_val.toFixed(3)}}${{unit}}\\nOS=${{SIM.step_os_pct.toFixed(1)}}%`, "#ea580c");
              }}
              if (SIM.settling_time !== null && SIM.settling_time !== undefined && tCur >= SIM.settling_time) {{
                const pxTs = toPx(SIM.settling_time);
                const seriesTs = stepOutKey === "v" ? SIM.v : SIM.x;
                const yTs = interpAtTime(SIM.t, seriesTs, SIM.settling_time);
                const pyTs = toPy(yTs);
                ctx.fillStyle = "#2563eb"; ctx.beginPath(); ctx.arc(pxTs, pyTs, 4.5, 0, Math.PI * 2); ctx.fill();
                drawArrowCallout(
                  ctx, rect, pxTs, pyTs, 22, 26,
                  `Settling Time\\nTs=${{SIM.settling_time.toFixed(2)}}s | ${{stepOutKey}}=${{yTs.toFixed(4)}}${{unit}}`,
                  "#2563eb"
                );
              }}
            }}
            if (SIM.input_type === "Ramp" && showX) {{
              ctx.save(); ctx.fillStyle = COL.fg; ctx.font = "bold 9.5px Consolas";
              ctx.fillText(`Ramp Tracking · ${{SIM.input_key_param}}`, rect.left + 8, rect.top + 14);
              ctx.restore();
            }}
            if (SIM.input_type === "Sinusoidal") {{
              ctx.save(); ctx.fillStyle = COL.fg; ctx.font = "bold 9.5px Consolas";
              ctx.fillText(`${{SIM.input_plot_tag}}`, rect.left + 8, rect.top + 14);
              ctx.restore();
            }}
            if (showRk && showX && SIM.max_dx_idx !== undefined && SIM.max_dx_idx >= 0 && SIM.max_dx_idx < N && tCur >= SIM.t[SIM.max_dx_idx]) {{
              const mi = SIM.max_dx_idx, pxE = toPx(SIM.t[mi]), pyE = toPy(SIM.x_rk[mi]);
              ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 1.6;
              ctx.beginPath(); ctx.moveTo(pxE - 4, pyE - 4); ctx.lineTo(pxE + 4, pyE + 4); ctx.moveTo(pxE + 4, pyE - 4); ctx.lineTo(pxE - 4, pyE + 4); ctx.stroke();
              drawArrowCallout(ctx, rect, pxE, pyE, -96, 20, `max|Δx|=${{SIM.max_dx}}`, "#7c3aed");
            }}
          }}

          const curPx = toPx(tCur);
          ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = COL.fg; ctx.beginPath(); ctx.moveTo(curPx, rect.top); ctx.lineTo(curPx, rect.bottom); ctx.stroke(); ctx.restore();
          if (showX) {{ ctx.fillStyle = COL.line; ctx.beginPath(); ctx.arc(curPx, toPy(SIM.x[idx]), 4.5, 0, Math.PI * 2); ctx.fill(); }}
        }}

        function renderPhasePlot() {{
          const h = document.getElementById("phasePanel").dataset.large === "1" ? 440 : 295;
          const {{ ctx, w, h: ch }} = setupHiDPI(phaseCanvas, h);
          ctx.fillStyle = COL.canvasBg; ctx.fillRect(0, 0, w, ch);
          const rect = getPlotRect(w, ch);
          const showCases = document.getElementById("chkCases").checked;
          const showAnnot = document.getElementById("chkAnnot").checked;
          let allX = SIM.x.slice(), allV = SIM.v.slice();
          if (showCases && SIM.cases) for (const cItem of SIM.cases) {{ allX = allX.concat(cItem.x); allV = allV.concat(cItem.v || []); }}
          let xMin = Math.min(...allX), xMax = Math.max(...allX), vMin = Math.min(...allV), vMax = Math.max(...allV);
          if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || Math.abs(xMax - xMin) < 1e-9) {{ xMin = -0.05; xMax = 0.05; }}
          if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || Math.abs(vMax - vMin) < 1e-9) {{ vMin = -0.1; vMax = 0.1; }}
          const xp = 0.12 * (xMax - xMin), vp = 0.12 * (vMax - vMin);
          xMin -= xp; xMax += xp; vMin -= vp; vMax += vp;

          ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
          for (let g = 0; g <= 5; g++) {{
            const gy = rect.top + (g / 5) * (rect.bottom - rect.top);
            ctx.beginPath(); ctx.moveTo(rect.left, gy); ctx.lineTo(rect.right, gy); ctx.stroke();
            ctx.fillStyle = COL.muted; ctx.font = "10px Consolas";
            ctx.fillText((vMax - (g / 5) * (vMax - vMin)).toFixed(2), 6, gy + 3);
          }}
          for (let gx = 0; gx <= 5; gx++) {{
            const px = rect.left + (gx / 5) * (rect.right - rect.left);
            ctx.beginPath(); ctx.moveTo(px, rect.top); ctx.lineTo(px, rect.bottom); ctx.stroke();
            ctx.fillStyle = COL.muted; ctx.font = "10px Consolas";
            ctx.fillText((xMin + (gx / 5) * (xMax - xMin)).toFixed(3), px - 14, rect.bottom + 14);
          }}
          ctx.strokeStyle = COL.fg; ctx.strokeRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top);
          const end = Math.min(N, idx + 1);
          if (showCases && SIM.cases) {{
            SIM.cases.forEach((cItem, cIdx) => {{
              if (cItem.v && cItem.v.length === cItem.x.length) {{
                drawCurve(ctx, cItem.x.slice(0, end), cItem.v.slice(0, end), xMin, xMax, vMin, vMax, rect, CASE_COLORS[cIdx % CASE_COLORS.length], 1.5, [5, 3], false);
              }}
            }});
          }}
          drawCurve(ctx, SIM.x.slice(0, end), SIM.v.slice(0, end), xMin, xMax, vMin, vMax, rect, COL.line, 2.2, [], false);
          drawLegend(ctx, [{{ label: "Trajectory", color: COL.line }}], rect.left + 4, rect.top - 10);

          const toPx = (vx) => rect.left + ((vx - xMin) / Math.max(1e-12, xMax - xMin)) * (rect.right - rect.left);
          const toPy = (vy) => rect.bottom - ((vy - vMin) / Math.max(1e-12, vMax - vMin)) * (rect.bottom - rect.top);

          const step = Math.max(1, Math.floor(end / 12));
          ctx.strokeStyle = COL.line; ctx.fillStyle = COL.line;
          for (let i = step; i < end; i += step) {{
            const x0p = toPx(SIM.x[i - step]), y0p = toPy(SIM.v[i - step]);
            const x1p = toPx(SIM.x[i]), y1p = toPy(SIM.v[i]);
            const ang = Math.atan2(y1p - y0p, x1p - x0p), hl = 7;
            ctx.beginPath();
            ctx.moveTo(x1p, y1p);
            ctx.lineTo(x1p - hl * Math.cos(ang - 0.45), y1p - hl * Math.sin(ang - 0.45));
            ctx.lineTo(x1p - hl * Math.cos(ang + 0.45), y1p - hl * Math.sin(ang + 0.45));
            ctx.closePath(); ctx.fill();
          }}

          const pxStart = toPx(SIM.x[0]), pyStart = toPy(SIM.v[0]);
          ctx.fillStyle = "#16a34a"; ctx.beginPath(); ctx.arc(pxStart, pyStart, 5, 0, Math.PI * 2); ctx.fill();
          if (showAnnot) drawArrowCallout(ctx, rect, pxStart, pyStart, 10, -24, `Start (${{SIM.x[0].toFixed(2)}},${{SIM.v[0].toFixed(2)}})`, "#16a34a");

          if (SIM.x_eq !== null && SIM.x_eq !== undefined) {{
            const pxEq = toPx(SIM.x_eq), pyEq = toPy(0);
            ctx.fillStyle = "#d97706"; ctx.beginPath(); ctx.arc(pxEq, pyEq, 5.5, 0, Math.PI * 2); ctx.fill();
            if (showAnnot) drawArrowCallout(ctx, rect, pxEq, pyEq, -80, 18, `Eq (${{SIM.x_eq.toFixed(3)}},0)`, "#d97706");
          }}
          ctx.fillStyle = COL.rk; ctx.beginPath(); ctx.arc(toPx(SIM.x[idx]), toPy(SIM.v[idx]), 5.5, 0, Math.PI * 2); ctx.fill();
        }}

        function updateUI() {{
          timeSlider.value = idx;
          const tVal = SIM.t[idx] || 0, xVal = SIM.x[idx] || 0, vVal = SIM.v[idx] || 0, aVal = SIM.a[idx] || 0;
          const fVal = SIM.f[idx] || 0, fkVal = SIM.fk[idx] || 0, fcVal = SIM.fc[idx] || 0, dxCur = SIM.dx_abs[idx] || 0;
          readout.textContent = `t=${{tVal.toFixed(2)}}s | x=${{xVal.toFixed(4)}}m | ${{SIM.stability_short}}`;
          liveDetails.innerHTML = `
            <div><b>Model:</b> ${{SIM.config_name}} (${{SIM.stability}})</div>
            <div><b>Input:</b> ${{SIM.input_label}} · ${{SIM.input_key_param}} · <code>${{SIM.input_formula}}</code></div>
            <div><b>Mass:</b> ${{SIM.mass_band}} — ${{SIM.mass_summary}}</div>
            <div><b>Poles:</b> [${{SIM.poles}}] · <b>Char:</b> ${{SIM.char_params}}</div>
            <div><b>expm vs RK45:</b> Max|Δx|=${{SIM.max_dx}}m, RMSE(x)=${{SIM.rmse_x}}m, Max|Δv|=${{SIM.max_dv}}m/s, RMSE(v)=${{SIM.rmse_v}}m/s, |Δx(t)|=${{dxCur.toExponential(2)}}m</div>
            ${{SIM.step_metrics_html}}
            <hr style="border:none;border-top:1px solid ${{COL.grid}};margin:6px 0;" />
            <div><b>t=${{tVal.toFixed(2)}}s:</b> x=${{xVal.toFixed(4)}}m, v=${{vVal.toFixed(4)}}m/s, a=${{aVal.toFixed(3)}}m/s² | F=${{fVal.toFixed(2)}}N, Fk=${{fkVal.toFixed(2)}}N, Fc=${{fcVal.toFixed(2)}}N</div>
          `;
          regimeFooter.textContent = `Regime: ${{SIM.stability_short}} | ${{SIM.char_params}}`;
          phaseFooter.textContent = SIM.x_eq !== null && SIM.x_eq !== undefined
            ? `Equilibrium: (${{SIM.x_eq.toFixed(3)}} m, 0 m/s) | t=${{tVal.toFixed(2)}}s`
            : `State: (x=${{xVal.toFixed(3)}} m, v=${{vVal.toFixed(3)}} m/s) | t=${{tVal.toFixed(2)}}s`;
          renderSchematic(); renderTimePlot(); renderPhasePlot();
        }}

        function makeCompositeCanvas() {{
          const gap = 14, headerH = 38, w = Math.max(timeCanvas.width, phaseCanvas.width), h = headerH + timeCanvas.height + phaseCanvas.height + gap;
          const out = document.createElement("canvas"); out.width = w; out.height = h;
          const octx = out.getContext("2d"); octx.fillStyle = COL.canvasBg; octx.fillRect(0, 0, w, h);
          octx.fillStyle = COL.fg; octx.font = "bold 13px Segoe UI";
          octx.fillText(`${{SIM.config_name}} | ${{SIM.input_plot_tag}} | ${{SIM.stability_short}}`, 12, 24);
          octx.drawImage(timeCanvas, 0, headerH); octx.drawImage(phaseCanvas, 0, headerH + timeCanvas.height + gap);
          return out;
        }}

        btnSavePng.addEventListener("click", () => {{
          const out = makeCompositeCanvas();
          const a = document.createElement("a"); a.download = `mechanical_plots_${{SIM.config}}.png`; a.href = out.toDataURL("image/png"); a.click();
        }});

        btnSavePdf.addEventListener("click", () => {{
          const out = makeCompositeCanvas();
          if (window.jspdf && window.jspdf.jsPDF) {{
            const {{ jsPDF }} = window.jspdf;
            const pdf = new jsPDF({{ orientation: "landscape", unit: "pt", format: "a4" }});
            const pw = pdf.internal.pageSize.getWidth() - 24, ph = pdf.internal.pageSize.getHeight() - 24;
            const ratio = Math.min(pw / out.width, ph / out.height);
            pdf.addImage(out.toDataURL("image/png"), "PNG", 12, 12, out.width * ratio, out.height * ratio);
            pdf.save(`mechanical_plots_${{SIM.config}}.pdf`);
          }} else {{
            const a = document.createElement("a"); a.download = `mechanical_plots_${{SIM.config}}.png`; a.href = out.toDataURL("image/png"); a.click();
          }}
        }});

        function stepLoop(now) {{
          if (!playing) return;
          if (lastFrameTime === null) lastFrameTime = now;
          simClock += ((now - lastFrameTime) / 1000.0) * (parseFloat(speedSel.value) || 1.0);
          lastFrameTime = now;
          while (idx < N - 1 && SIM.t[idx + 1] <= simClock) idx++;
          if (idx >= N - 1) {{ idx = N - 1; playing = false; lastFrameTime = null; }}
          updateUI();
          if (playing) requestAnimationFrame(stepLoop);
        }}

        btnRun.addEventListener("click", () => {{
          hasRun = true; idx = idx >= N - 1 ? 0 : idx; simClock = SIM.t[idx] || 0; playing = true; lastFrameTime = null;
          requestAnimationFrame(stepLoop);
        }});
        btnPause.addEventListener("click", () => {{ playing = false; lastFrameTime = null; }});
        btnReset.addEventListener("click", () => {{ playing = false; hasRun = false; lastFrameTime = null; idx = 0; simClock = SIM.t[0] || 0; updateUI(); }});
        timeSlider.addEventListener("input", (e) => {{ playing = false; idx = Math.max(0, Math.min(N - 1, parseInt(e.target.value, 10) || 0)); simClock = SIM.t[idx] || 0; updateUI(); }});

        ["chkX","chkV","chkA","chkFk","chkFc","chkF","chkRk","chkZiZs","chkStepBand","chkAnnot","chkCases"].forEach((id) =>
          document.getElementById(id).addEventListener("change", () => {{ updateUI(); }})
        );

        function toggleZoom(panelId, btnId, gridId) {{
          const panel = document.getElementById(panelId), btn = document.getElementById(btnId), isLarge = panel.dataset.large === "1";
          panel.dataset.large = isLarge ? "0" : "1"; btn.textContent = isLarge ? "🔍 Enlarge" : "↙ Normal";
          document.getElementById(gridId).style.gridTemplateColumns = isLarge ? (gridId === "topGrid" ? "1.05fr 1.95fr" : "1fr 1fr") : "1fr";
          updateUI();
        }}
        document.getElementById("btnZoomSchem").addEventListener("click", () => toggleZoom("schemPanel", "btnZoomSchem", "topGrid"));
        document.getElementById("btnZoomTime").addEventListener("click", () => toggleZoom("timePanel", "btnZoomTime", "plotsGrid"));
        document.getElementById("btnZoomPhase").addEventListener("click", () => toggleZoom("phasePanel", "btnZoomPhase", "plotsGrid"));
        window.addEventListener("resize", updateUI);
        updateUI();
      </script>
    </body>
    </html>
    """
    return html


def _init_sync_defaults():
    defaults = {
        "m_slider": 1.0, "m_num": 1.0,
        "k_slider": 20.0, "k_num": 20.0,
        "c_slider": 5.0, "c_num": 5.0,
        "f0_slider": 1.0, "f0_num": 1.0,
        "sine_w_slider": 3.0, "sine_w_num": 3.0,
        "sine_phase_slider": 0.0, "sine_phase_num": 0.0,
        "ramp_slope_slider": 1.0, "ramp_slope_num": 1.0,
        "pulse_tp_slider": 2.0, "pulse_tp_num": 2.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_sweeps_section(t_arr, x0, v0, m, k, c, params):
    with st.expander("📊 HW2 3.f — Config 3 Regimes & Parameter Sweeps (m, k, c)", expanded=False):
        t_tuple = tuple(float(v) for v in t_arr)
        params_json = json.dumps(params)
        m_safe = max(float(m), 0.1)
        k_safe = max(float(k), 1.0)

        tab1, tab2, tab3, tab4 = st.tabs(["Damping Regimes", "Sweep m", "Sweep k", "Sweep c"])

        with tab1:
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            for label, zeta in [("Underdamped (ζ=0.25)", 0.25), ("Critically Damped (ζ=1.0)", 1.0), ("Overdamped (ζ=2.0)", 2.0)]:
                c_val = 2.0 * zeta * math.sqrt(k_safe * m_safe)
                x_s, _ = analytic_cached(t_tuple, x0, v0, "msd", m_safe, k_safe, c_val, params_json)
                ax.plot(t_arr, x_s, label=label, linewidth=1.8)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("x(t) [m]"); ax.grid(True, alpha=0.3); ax.legend()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab2:
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            for m_val in [max(0.1, m_safe * 0.5), m_safe, min(100.0, m_safe * 2.0)]:
                x_s, _ = analytic_cached(t_tuple, x0, v0, "msd", m_val, k_safe, c, params_json)
                ax.plot(t_arr, x_s, label=f"m={m_val:.2f} kg", linewidth=1.8)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("x(t) [m]"); ax.grid(True, alpha=0.3); ax.legend()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab3:
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            for k_val in [max(1.0, k_safe * 0.5), k_safe, min(10000.0, k_safe * 2.0)]:
                x_s, _ = analytic_cached(t_tuple, x0, v0, "msd", m_safe, k_val, c, params_json)
                ax.plot(t_arr, x_s, label=f"k={k_val:.1f} N/m", linewidth=1.8)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("x(t) [m]"); ax.grid(True, alpha=0.3); ax.legend()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with tab4:
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            c_safe = max(float(c), 0.1)
            for c_val in [max(0.1, c_safe * 0.5), c_safe, min(1000.0, c_safe * 2.0)]:
                x_s, _ = analytic_cached(t_tuple, x0, v0, "msd", m_safe, k_safe, c_val, params_json)
                ax.plot(t_arr, x_s, label=f"c={c_val:.2f} N·s/m", linewidth=1.8)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("x(t) [m]"); ax.grid(True, alpha=0.3); ax.legend()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


def main():
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    if "cases" not in st.session_state:
        st.session_state.cases = []
    _init_sync_defaults()

    is_light = st.session_state.theme == "light"
    inject_theme_css(is_light)

    head_l, head_r = st.columns([5.2, 1.3])
    with head_l:
        st.title("Mechanical Systems Simulator")
        st.caption("Analytical (expm) vs. RK45 · Homework 2 Compliant")
    with head_r:
        st.write("")
        st.button("🌙 Dark" if is_light else "☀️ Light", use_container_width=True, key="theme_btn", on_click=_toggle_theme_callback)

    with st.sidebar:
        st.header("⚙️ Settings")
        cfg = st.selectbox("Configuration", list(CONFIG_NAMES.keys()), format_func=lambda k: CONFIG_NAMES[k], index=2, key="cfg_select")
        inp_type = st.selectbox("Input Type", INPUT_TYPES, index=0, key="inp_select")

        st.divider()
        st.subheader("Parameters (HW2 Range)")
        st.slider("Mass m [kg]", 0.1, 100.0, step=0.1, key="m_slider", on_change=_sync_from_slider, args=("m_slider", "m_num"))
        st.number_input("m value", min_value=0.1, max_value=100.0, step=0.1, key="m_num", on_change=_sync_from_num, args=("m_num", "m_slider", 0.1, 100.0))

        st.slider("Stiffness k [N/m]", 1.0, 10000.0, step=1.0, disabled=(cfg == "md"), key="k_slider", on_change=_sync_from_slider, args=("k_slider", "k_num"))
        st.number_input("k value", min_value=1.0, max_value=10000.0, step=1.0, disabled=(cfg == "md"), key="k_num", on_change=_sync_from_num, args=("k_num", "k_slider", 1.0, 10000.0))

        st.slider("Damping c [N·s/m]", 0.1, 1000.0, step=0.1, disabled=(cfg == "ms"), key="c_slider", on_change=_sync_from_slider, args=("c_slider", "c_num"))
        st.number_input("c value", min_value=0.1, max_value=1000.0, step=0.1, disabled=(cfg == "ms"), key="c_num", on_change=_sync_from_num, args=("c_num", "c_slider", 0.1, 1000.0))

        m, k, c = float(st.session_state["m_num"]), float(st.session_state["k_num"]), float(st.session_state["c_num"])
        p1, p2 = st.columns(2)
        p1.button("c=0.1 (Min)", use_container_width=True, key="p_und", on_click=_set_c_value, args=(0.1,))
        p2.button("ζ≈0.3", use_container_width=True, key="p_under", on_click=_set_c_value, args=(0.6 * math.sqrt(max(k, 1.0) * max(m, 1e-6)),))
        p3, p4 = st.columns(2)
        p3.button("ζ=1.0", use_container_width=True, key="p_crit", on_click=_set_c_value, args=(2.0 * math.sqrt(max(k, 1.0) * max(m, 1e-6)),))
        p4.button("ζ=2.5", use_container_width=True, key="p_over", on_click=_set_c_value, args=(5.0 * math.sqrt(max(k, 1.0) * max(m, 1e-6)),))

        st.divider()
        st.subheader("Input Controls")
        st.slider("F0 [N]", 0.0, 100.0, step=0.5, key="f0_slider", on_change=_sync_from_slider, args=("f0_slider", "f0_num"))
        st.number_input("F0 val", min_value=0.0, max_value=100.0, step=0.5, key="f0_num", on_change=_sync_from_num, args=("f0_num", "f0_slider", 0.0, 100.0))
        st.slider("Ω [rad/s]", 0.1, 50.0, step=0.1, key="sine_w_slider", on_change=_sync_from_slider, args=("sine_w_slider", "sine_w_num"))
        st.number_input("Ω val", min_value=0.1, max_value=50.0, step=0.1, key="sine_w_num", on_change=_sync_from_num, args=("sine_w_num", "sine_w_slider", 0.1, 50.0))
        st.slider("Phase [deg]", -180.0, 180.0, step=5.0, key="sine_phase_slider", on_change=_sync_from_slider, args=("sine_phase_slider", "sine_phase_num"))
        st.number_input("Phase val", min_value=-180.0, max_value=180.0, step=5.0, key="sine_phase_num", on_change=_sync_from_num, args=("sine_phase_num", "sine_phase_slider", -180.0, 180.0))
        st.slider("Slope [N/s]", 0.0, 50.0, step=0.5, key="ramp_slope_slider", on_change=_sync_from_slider, args=("ramp_slope_slider", "ramp_slope_num"))
        st.number_input("Slope val", min_value=0.0, max_value=50.0, step=0.5, key="ramp_slope_num", on_change=_sync_from_num, args=("ramp_slope_num", "ramp_slope_slider", 0.0, 50.0))
        st.slider("Pulse Tp [s]", 0.1, 20.0, step=0.1, key="pulse_tp_slider", on_change=_sync_from_slider, args=("pulse_tp_slider", "pulse_tp_num"))
        st.number_input("Tp val", min_value=0.1, max_value=20.0, step=0.1, key="pulse_tp_num", on_change=_sync_from_num, args=("pulse_tp_num", "pulse_tp_slider", 0.1, 20.0))

        st.divider()
        st.subheader("Initial & Solver")
        x0 = st.number_input("x0 [m]", value=0.0, step=0.01, format="%.3f", key="x0_input")
        v0 = st.number_input("v0 [m/s]", value=0.0, step=0.05, format="%.3f", key="v0_input")
        t_end = st.number_input("Duration T [s]", min_value=0.5, max_value=60.0, value=10.0, step=0.5, key="t_end_input")
        dt = st.number_input("dt [s]", min_value=0.005, max_value=0.2, value=0.01, step=0.005, format="%.3f", key="dt_input")
        rtol = st.number_input("rtol", value=1e-8, format="%.1e", key="rtol_input")
        atol = st.number_input("atol", value=1e-10, format="%.1e", key="atol_input")

        st.divider()
        st.file_uploader("Load Config JSON", type=["json"], key="cfg_upload_file", on_change=_load_config_json)
        if "load_status" in st.session_state:
            st.caption(st.session_state["load_status"])

        cc1, cc2 = st.columns(2)
        cc1.button("+ Case", use_container_width=True, key="add_case_btn", on_click=_add_case_callback)
        cc2.button("Clear", use_container_width=True, key="clear_cases_btn", on_click=_clear_cases_callback)

    params = {
        "input_type": inp_type,
        "f0": float(st.session_state["f0_num"]),
        "sine_w": float(st.session_state["sine_w_num"]),
        "sine_phase": float(st.session_state["sine_phase_num"]),
        "ramp_slope": float(st.session_state["ramp_slope_num"]),
        "pulse_tp": float(st.session_state["pulse_tp_num"]),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    params_json = json.dumps(params)

    m_e, k_e, c_e = effective_params(cfg, m, k, c)
    ode_txt, tf_x_txt, tf_v_txt, laplace_txt, ss_txt = model_equations_text(cfg, m_e, k_e, c_e)
    meta = system_metrics(cfg, m, k, c)
    inp_desc = input_descriptor(params, wn=meta["wn"])
    mass_info = mass_range_analysis(cfg, m, k, c)

    with st.expander("📐 Governing Model, Laplace, State-Space & Input/Mass Notes", expanded=False):
        st.markdown(f"**ODE:** `{ode_txt}`")
        st.markdown(f"**Laplace (with IC):** `{laplace_txt}`")
        st.markdown(f"**Transfer Functions (Zero IC):** `{tf_x_txt}` · `{tf_v_txt}`")
        st.markdown(f"**State-Space:** `{ss_txt}`")
        st.markdown(f"**Input:** {inp_desc['label']} (`{inp_desc['formula']}`) · **Mass:** {mass_info['band']} — {mass_info['summary']}")

    n_pts = max(2, int(math.floor(t_end / dt)) + 1)
    t_arr = np.linspace(0.0, dt * (n_pts - 1), n_pts)
    t_tuple = tuple(float(v) for v in t_arr)

    x_ana, v_ana = analytic_cached(t_tuple, x0, v0, cfg, m, k, c, params_json)
    x_rk, v_rk = numeric_cached(t_tuple, x0, v0, cfg, m, k, c, params_json)
    der_ana = derived(t_arr, x_ana, v_ana, cfg, m, k, c, params)
    zi_params_json = json.dumps(dict(params, f0=0.0, ramp_slope=0.0))
    x_zi, _ = analytic_cached(t_tuple, x0, v0, cfg, m, k, c, zi_params_json)
    x_zs, _ = analytic_cached(t_tuple, 0.0, 0.0, cfg, m, k, c, params_json)

    dx_abs = np.abs(x_ana - x_rk)
    dv_abs = np.abs(v_ana - v_rk)
    rmse_x = float(np.sqrt(np.mean((x_ana - x_rk) ** 2)))
    rmse_v = float(np.sqrt(np.mean((v_ana - v_rk) ** 2)))
    max_dx_idx = int(np.argmax(dx_abs)) if len(dx_abs) > 0 else -1

    cases_payload = []
    for cs in st.session_state.cases:
        cx, cv = analytic_cached(t_tuple, cs["x0"], cs["v0"], cs["cfg"], cs["m"], cs["k"], cs["c"], json.dumps(cs["params"]))
        cases_payload.append({"label": cs["label"], "x": _sanitize_list(cx), "v": _sanitize_list(cv)})

    poles_txt = ", ".join(f"{p.real:+.3f}{p.imag:+.3f}j" if abs(p.imag) > 1e-9 else f"{p.real:+.3f}" for p in meta["poles"])
    extra_txt = []
    if meta["wn"] is not None:
        extra_txt.append(f"ωn={meta['wn']:.3f} rad/s")
    if meta["zeta"] is not None:
        extra_txt.append(f"ζ={meta['zeta']:.3f}")
    if meta["wd"] is not None:
        extra_txt.append(f"ωd={meta['wd']:.3f} rad/s")
    if meta["tau"] is not None:
        extra_txt.append(f"τ={meta['tau']:.3f} s")

    sm = step_metrics(t_arr, x_ana, cfg, "x", m, k, c, params) if cfg == "msd" else (
        step_metrics(t_arr, v_ana, cfg, "v", m, k, c, params) if cfg == "md" else None
    )
    sm_html, ts_val, step_settled, step_out_key = "", None, True, None
    step_final, step_band_half, step_os_pct, step_peak_t, step_peak_val, step_unit = None, None, 0.0, None, None, "m"
    if sm is not None:
        ts_val, step_settled, step_out_key = sm["settling_time_2pct"], sm["settled"], sm["output_key"]
        step_final, step_band_half = sm["final_val"], sm["band_half"]
        step_os_pct, step_peak_t, step_peak_val, step_unit = sm["overshoot_pct"], sm["peak_t"], sm["peak_val"], sm["unit"]
        ts_str = f"{ts_val:.2f} s (interp)" if ts_val is not None else "N/A (not settled)"
        sm_html = f"<div><b>Step ({sm['output_key']}):</b> Final={sm['final_val']:.4f} {sm['unit']} · OS={sm['overshoot_pct']:.1f}% · Ts(2%)={ts_str}</div>"

    x_eq = (params["f0"] / k_e) if (cfg == "msd" and k_e > 0 and inp_type == "Step") else None

    payload = {
        "config": cfg, "config_name": CONFIG_NAMES[cfg],
        "input_type": inp_type, "pulse_tp": float(params["pulse_tp"]),
        "dt": float(dt),
        "input_label": inp_desc["label"], "input_key_param": inp_desc["key_param"],
        "input_formula": inp_desc["formula"], "input_plot_tag": inp_desc["plot_tag"],
        "mass_band": mass_info["band"], "mass_summary": mass_info["summary"], "mass_plot_tag": mass_info["plot_tag"],
        "poles": poles_txt, "stability": meta["stability"], "stability_short": meta["stability_short"],
        "settling_time": ts_val, "step_settled": step_settled, "step_output_key": step_out_key,
        "step_final": step_final, "step_band_half": step_band_half,
        "step_os_pct": step_os_pct, "step_peak_t": step_peak_t, "step_peak_val": step_peak_val, "step_unit": step_unit,
        "x_eq": x_eq,
        "char_params": " | ".join(extra_txt) if extra_txt else "—",
        "max_dx": f"{float(np.max(dx_abs)):.2e}", "max_dx_idx": max_dx_idx,
        "max_dv": f"{float(np.max(dv_abs)):.2e}",
        "rmse_x": f"{rmse_x:.2e}", "rmse_v": f"{rmse_v:.2e}",
        "step_metrics_html": sm_html,
        "t": _sanitize_list(np.round(t_arr, 6)),
        "x": _sanitize_list(x_ana), "v": _sanitize_list(v_ana), "a": _sanitize_list(der_ana["a"]),
        "fk": _sanitize_list(der_ana["fk"]), "fc": _sanitize_list(der_ana["fc"]), "f": _sanitize_list(der_ana["f"]),
        "x_rk": _sanitize_list(x_rk), "x_zi": _sanitize_list(x_zi), "x_zs": _sanitize_list(x_zs),
        "dx_abs": _sanitize_list(dx_abs), "cases": cases_payload,
    }

    components.html(build_interactive_stage(payload, is_light), height=920, scrolling=True)

    _render_sweeps_section(t_arr, x0, v0, m, k, c, params)

    headers = ["time_s", "force_N", "x_analytic_m", "v_analytic_mps", "a_analytic_mps2", "fk_N", "fc_N", "x_zi_m", "x_zs_m", "x_rk45_m", "v_rk45_mps", "abs_dx_m"]
    data_rows = np.column_stack([t_arr, der_ana["f"], x_ana, v_ana, der_ana["a"], der_ana["fk"], der_ana["fc"], x_zi, x_zs, x_rk, v_rk, dx_abs])
    csv_bytes = ("\n".join([",".join(headers)] + [",".join(f"{val:.8g}" for val in row) for row in data_rows])).encode("utf-8")
    excel_bytes, excel_mime, excel_name, is_fallback = _build_excel_bytes(headers, data_rows)
    cfg_json_bytes = json.dumps(
        {"theme": st.session_state.theme, "config": cfg, "m": m, "k": k, "c": c, "params": params, "x0": x0, "v0": v0, "t_end": t_end, "dt": dt},
        indent=2,
    ).encode("utf-8")

    if is_fallback:
        st.caption("ملاحظة: `openpyxl` غير مثبت؛ زر Excel يصدّر ملف CSV بديل.")

    e1, e2, e3 = st.columns(3)
    e1.download_button("⬇️ CSV", data=csv_bytes, file_name="simulation_results.csv", mime="text/csv", use_container_width=True, key="dl_csv_btn")
    e2.download_button("⬇️ Excel", data=excel_bytes, file_name=excel_name, mime=excel_mime, use_container_width=True, key="dl_xlsx_btn")
    e3.download_button("⬇️ Config JSON", data=cfg_json_bytes, file_name="sim_config.json", mime="application/json", use_container_width=True, key="dl_json_btn")


if __name__ == "__main__":
    main()
