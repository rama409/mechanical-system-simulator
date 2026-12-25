import json
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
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


def input_descriptor(params, wn=None):
    kind = params["input_type"]
    f0 = float(params["f0"])
    w = float(params["sine_w"])
    phase = float(params["sine_phase"])
    slope = float(params["ramp_slope"])
    tp = float(params["pulse_tp"])

    if kind == "Step":
        return {
            "label": "Step (Constant Force / Sudden Load)",
            "key_param": f"A = F0 = {f0:.2f} N",
            "formula": f"u(t) = {f0:.2f} N (t >= 0)",
            "effect": "Tests steady-state error, overshoot, and settling speed.",
            "plot_tag": f"Step: Constant Force F0={f0:.2f} N",
            "ratio_txt": "",
        }
    if kind == "Ramp":
        return {
            "label": "Ramp (Progressive Linear Load)",
            "key_param": f"Slope k = {slope:.2f} N/s",
            "formula": f"u(t) = {slope:.2f}·t N",
            "effect": "Tests tracking ability under continuously growing load.",
            "plot_tag": f"Ramp: Linear Load, Slope k={slope:.2f} N/s",
            "ratio_txt": "",
        }
    if kind == "Sinusoidal":
        freq_hz = w / (2.0 * math.pi)
        ratio_txt = ""
        if wn is not None and wn > 1e-9:
            r = w / wn
            if 0.85 <= r <= 1.15:
                ratio_txt = f" | Near Resonance (Ω/ωn={r:.2f})"
            else:
                ratio_txt = f" | Ω/ωn={r:.2f}"
        return {
            "label": "Sinusoidal (Periodic / Harmonic Force)",
            "key_param": f"Freq Ω={w:.2f} rad/s ({freq_hz:.2f} Hz), F0={f0:.2f} N",
            "formula": f"u(t) = {f0:.2f}·sin({w:.2f}t + {phase:.0f}°)",
            "effect": "Evaluates frequency response, attenuation, and resonance proximity.",
            "plot_tag": f"Sinusoidal: Ω={w:.2f} rad/s ({freq_hz:.2f} Hz), F0={f0:.2f} N{ratio_txt}",
            "ratio_txt": ratio_txt,
        }
    return {
        "label": "Pulse (Transient Shock / Impact)",
        "key_param": f"F0={f0:.2f} N, Width Tp={tp:.2f} s",
        "formula": f"u(t) = {f0:.2f} N for 0<=t<={tp:.2f}s, else 0",
        "effect": "Evaluates shock absorption and post-impact decay.",
        "plot_tag": f"Pulse: Shock F0={f0:.2f} N, Tp={tp:.2f} s",
        "ratio_txt": "",
    }


def mass_range_analysis(config_key, m, k, c, params):
    m_val = float(m)
    m_e, k_e, c_e = effective_params(config_key, m, k, c)

    if m_val < 2.0:
        band = "Low Mass Range (<2 kg)"
        inertia_note = "Low inertia: fast acceleration & quick transient response."
    elif m_val <= 8.0:
        band = "Medium Mass Range (2–8 kg)"
        inertia_note = "Balanced inertia: moderate response speed & stability margin."
    else:
        band = "High Mass Range (>8 kg)"
        inertia_note = "High inertia: sluggish response, slower settling, stronger resistance to shock."

    effects = [inertia_note]
    if config_key in ("ms", "msd") and k_e > 0:
        wn = math.sqrt(k_e / m_e)
        effects.append(f"ωn=√(k/m)={wn:.2f} rad/s (higher m lowers ωn).")
        if params["input_type"] == "Sinusoidal":
            ratio = float(params["sine_w"]) / wn
            if 0.85 <= ratio <= 1.15:
                effects.append("Closer to resonance band (Ω ≈ ωn).")
            elif ratio < 0.85:
                effects.append("Below resonance (Ω < ωn); stiffness-dominated.")
            else:
                effects.append("Above resonance (Ω > ωn); inertia-dominated.")
    if config_key == "msd" and k_e > 0 and c_e > 0:
        zeta = c_e / (2.0 * math.sqrt(k_e * m_e))
        effects.append(f"ζ={zeta:.2f} (higher m reduces ζ → more overshoot/oscillation at fixed k, c).")
    elif config_key == "md" and c_e > 0:
        tau = m_e / c_e
        effects.append(f"τ=m/c={tau:.2f} s (higher m lengthens velocity decay).")

    return {
        "band": band,
        "summary": " ".join(effects),
        "plot_tag": f"Mass m={m_val:.1f} kg [{band}] — " + " ".join(effects[:2]),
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
        "m": m_e,
        "k": k_e,
        "c": c_e,
        "wn": None,
        "zeta": None,
        "wd": None,
        "tau": None,
        "poles": [],
        "stability": "",
        "stability_short": "",
    }

    if config_key == "ms":
        if k_e > 0:
            wn = math.sqrt(k_e / m_e)
            info["wn"] = wn
            info["poles"] = [complex(0.0, wn), complex(0.0, -wn)]
            info["stability"] = "Marginally stable (undamped oscillation)"
            info["stability_short"] = "Marginally Stable"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Unstable / integrator (k=0)"
            info["stability_short"] = "Unstable"
    elif config_key == "md":
        if c_e > 0:
            tau = m_e / c_e
            info["tau"] = tau
            info["poles"] = [0j, complex(-c_e / m_e, 0.0)]
            info["stability"] = "v asymptotically stable; x marginally stable"
            info["stability_short"] = "Marginally Stable (x) / Stable (v)"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Marginally stable (c=0)"
            info["stability_short"] = "Marginally Stable"
    else:
        if k_e > 0 and c_e > 0:
            wn = math.sqrt(k_e / m_e)
            zeta = c_e / (2.0 * math.sqrt(k_e * m_e))
            info["wn"] = wn
            info["zeta"] = zeta
            disc = zeta * zeta - 1.0
            if zeta < 1.0 - 1e-12:
                wd = wn * math.sqrt(max(1.0 - zeta * zeta, 0.0))
                info["wd"] = wd
                info["poles"] = [complex(-zeta * wn, wd), complex(-zeta * wn, -wd)]
                info["stability"] = "Asymptotically stable (underdamped)"
                info["stability_short"] = "Stable (Underdamped)"
            elif abs(zeta - 1.0) <= 1e-12:
                info["poles"] = [complex(-wn, 0.0), complex(-wn, 0.0)]
                info["stability"] = "Asymptotically stable (critically damped)"
                info["stability_short"] = "Stable (Critically Damped)"
            else:
                s1 = -wn * (zeta - math.sqrt(disc))
                s2 = -wn * (zeta + math.sqrt(disc))
                info["poles"] = [complex(s1, 0.0), complex(s2, 0.0)]
                info["stability"] = "Asymptotically stable (overdamped)"
                info["stability_short"] = "Stable (Overdamped)"
        elif k_e > 0 and c_e == 0:
            wn = math.sqrt(k_e / m_e)
            info["wn"] = wn
            info["poles"] = [complex(0.0, wn), complex(0.0, -wn)]
            info["stability"] = "Marginally stable (c=0)"
            info["stability_short"] = "Marginally Stable"
        else:
            info["poles"] = [0j, 0j]
            info["stability"] = "Check parameters"
            info["stability_short"] = "Unstable / Check Params"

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
        return (
            np.array([[0.0, 1.0], [0.0, 0.0]]),
            np.array([[slope, 0.0]]),
            np.array([[0.0], [1.0]]),
        )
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
    x_out[0] = float(x0)
    v_out[0] = float(v0)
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
            Fz = np.zeros((1, 1))
            H = np.array([[f0_seg]])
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
            for i, _ in enumerate(dts):
                aug = Phi @ aug
                x_out[start_idx + i + 1] = aug[0]
                v_out[start_idx + i + 1] = aug[1]
        else:
            for i, dt_i in enumerate(dts):
                Aa = np.block([[A, B @ H], [np.zeros((nz, 2)), Fz]])
                aug = expm(Aa * float(dt_i)) @ aug
                x_out[start_idx + i + 1] = aug[0]
                v_out[start_idx + i + 1] = aug[1]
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
                x_out[idx_split + 1] = aug_next[0]
                v_out[idx_split + 1] = aug_next[1]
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
    kind = params["input_type"]
    tp = max(float(params["pulse_tp"]), 0.0)

    def rhs(t_val, y_val):
        f_val = float(force_signal(np.array([t_val]), params)[0])
        return [y_val[1], (f_val - c_e * y_val[1] - k_e * y_val[0]) / m_e]

    x_out = np.empty(len(t), dtype=float)
    v_out = np.empty(len(t), dtype=float)
    x_out[0] = float(x0)
    v_out[0] = float(v0)
    if len(t) == 1:
        return x_out, v_out

    if kind == "Pulse" and t[0] < tp < t[-1]:
        split_mask = t <= tp
        t_part1 = t[split_mask]
        t_eval1 = t_part1 if (len(t_part1) > 0 and t_part1[-1] == tp) else np.append(t_part1, tp)
        sol1 = solve_ivp(
            rhs,
            (float(t[0]), float(tp)),
            [float(x0), float(v0)],
            method="RK45",
            t_eval=t_eval1,
            rtol=rtol,
            atol=atol,
        )
        n1 = len(t_part1)
        if n1 > 0:
            x_out[:n1] = sol1.y[0, :n1]
            v_out[:n1] = sol1.y[1, :n1]
        t_part2 = t[~split_mask]
        if len(t_part2) > 0:
            sol2 = solve_ivp(
                rhs,
                (float(tp), float(t[-1])),
                sol1.y[:, -1],
                method="RK45",
                t_eval=np.concatenate([[tp], t_part2]),
                rtol=rtol,
                atol=atol,
            )
            x_out[~split_mask] = sol2.y[0, 1:]
            v_out[~split_mask] = sol2.y[1, 1:]
    else:
        sol = solve_ivp(
            rhs,
            (float(t[0]), float(t[-1])),
            [float(x0), float(v0)],
            method="RK45",
            t_eval=t,
            rtol=rtol,
            atol=atol,
        )
        x_out[:] = sol.y[0]
        v_out[:] = sol.y[1]

    return x_out, v_out


def derived(t_arr, x_arr, v_arr, config_key, m, k, c, params):
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    f_arr = force_signal(t_arr, params)
    fk_arr = k_e * x_arr
    fc_arr = c_e * v_arr
    a_arr = (f_arr - fc_arr - fk_arr) / m_e
    return {"f": f_arr, "fk": fk_arr, "fc": fc_arr, "a": a_arr}


def step_metrics(t_arr, y_arr, config_key, output_key, m, k, c, params):
    if params["input_type"] != "Step":
        return None
    m_e, k_e, c_e = effective_params(config_key, m, k, c)
    f0 = float(params["f0"])

    if config_key == "md" and output_key == "v" and c_e > 0:
        y_final = f0 / c_e
        unit = "m/s"
    elif config_key == "msd" and output_key == "x" and k_e > 0 and c_e > 0:
        y_final = f0 / k_e
        unit = "m"
    else:
        return None

    y = np.asarray(y_arr, dtype=float)
    t = np.asarray(t_arr, dtype=float)
    if len(y) < 2:
        return None

    if abs(y_final) > 1e-12:
        if y_final > 0:
            peak_idx = int(np.argmax(y))
            peak_val = float(y[peak_idx])
            os_pct = max(0.0, (peak_val - y_final) / abs(y_final) * 100.0)
        else:
            peak_idx = int(np.argmin(y))
            peak_val = float(y[peak_idx])
            os_pct = max(0.0, (y_final - peak_val) / abs(y_final) * 100.0)
        band = 0.02 * abs(y_final)
    else:
        peak_idx = 0
        peak_val = float(y[0])
        os_pct = 0.0
        band = 0.02

    outside = np.where(np.abs(y - y_final) > band)[0]
    if len(outside) == 0:
        ts = float(t[0])
    elif outside[-1] < len(t) - 1:
        ts = float(t[outside[-1] + 1])
    else:
        ts = None

    return {
        "output_key": output_key,
        "unit": unit,
        "final_val": y_final,
        "band_half": band,
        "overshoot_pct": os_pct,
        "peak_t": float(t[peak_idx]),
        "peak_val": peak_val,
        "settling_time_2pct": ts,
    }


def _toggle_theme_callback():
    st.session_state.theme = "dark" if st.session_state.get("theme", "light") == "light" else "light"


def _set_c_value(c_val):
    st.session_state["c_slider"] = float(min(100.0, max(0.0, float(c_val))))


def _add_case_callback():
    cfg_val = st.session_state.get("cfg_select", "msd")
    m_val = float(st.session_state.get("m_slider", 1.0))
    k_val = float(st.session_state.get("k_slider", 20.0))
    c_val = float(st.session_state.get("c_slider", 5.0))
    x0_val = float(st.session_state.get("x0_input", 0.0))
    v0_val = float(st.session_state.get("v0_input", 0.0))
    st.session_state.cases.append(
        {
            "label": f"m={m_val:.1f}, k={k_val:.1f}, c={c_val:.1f} ({cfg_val.upper()})",
            "cfg": cfg_val,
            "m": m_val,
            "k": k_val,
            "c": c_val,
            "x0": x0_val,
            "v0": v0_val,
            "params": {
                "input_type": st.session_state.get("inp_select", "Step"),
                "f0": float(st.session_state.get("f0_slider", 1.0)),
                "sine_w": float(st.session_state.get("sine_w_slider", 3.0)),
                "sine_phase": float(st.session_state.get("sine_phase_slider", 0.0)),
                "ramp_slope": float(st.session_state.get("ramp_slope_slider", 1.0)),
                "pulse_tp": float(st.session_state.get("pulse_tp_slider", 2.0)),
                "rtol": float(st.session_state.get("rtol_input", 1e-8)),
                "atol": float(st.session_state.get("atol_input", 1e-10)),
            },
        }
    )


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
        if "m" in raw:
            st.session_state.m_slider = float(min(20.0, max(0.1, float(raw["m"]))))
        if "k" in raw:
            st.session_state.k_slider = float(min(200.0, max(0.0, float(raw["k"]))))
        if "c" in raw:
            st.session_state.c_slider = float(min(100.0, max(0.0, float(raw["c"]))))
        if isinstance(p, dict):
            if "f0" in p:
                st.session_state.f0_slider = float(min(20.0, max(0.0, float(p["f0"]))))
            if "sine_w" in p:
                st.session_state.sine_w_slider = float(min(20.0, max(0.1, float(p["sine_w"]))))
            if "sine_phase" in p:
                st.session_state.sine_phase_slider = float(min(180.0, max(-180.0, float(p["sine_phase"]))))
            if "ramp_slope" in p:
                st.session_state.ramp_slope_slider = float(min(10.0, max(0.0, float(p["ramp_slope"]))))
            if "pulse_tp" in p:
                st.session_state.pulse_tp_slider = float(min(10.0, max(0.1, float(p["pulse_tp"]))))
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
        st.session_state["load_status"] = "Configuration loaded successfully."
    except Exception as exc:
        st.session_state["load_status"] = f"Error loading JSON: {exc}"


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
    data_json = json.dumps(payload)
    theme_mode = "light" if is_light else "dark"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        * {{ box-sizing: border-box; font-family: "Segoe UI", Arial, sans-serif; }}
        body {{
          margin: 0;
          padding: 6px;
          background: {"#ffffff" if is_light else "#0f172a"};
          color: {"#0f172a" if is_light else "#f8fafc"};
        }}
        .toolbar {{
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 8px;
          padding: 8px 10px;
          border-radius: 8px;
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
          margin-bottom: 8px;
        }}
        button {{
          background: {"#2563eb" if is_light else "#3b82f6"};
          color: #ffffff;
          border: none;
          border-radius: 6px;
          padding: 6px 12px;
          font-weight: 600;
          cursor: pointer;
          font-size: 13px;
        }}
        button.secondary {{
          background: {"#e2e8f0" if is_light else "#334155"};
          color: {"#0f172a" if is_light else "#f8fafc"};
        }}
        select, input[type=range] {{
          cursor: pointer;
        }}
        .readout {{
          margin-left: auto;
          font-family: Consolas, monospace;
          font-size: 12px;
          font-weight: 600;
        }}
        .grid-top {{
          display: grid;
          grid-template-columns: 1.05fr 1.95fr;
          gap: 10px;
          margin-bottom: 10px;
        }}
        .grid-plots {{
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 10px;
        }}
        .panel {{
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
          border-radius: 8px;
          padding: 8px;
          position: relative;
        }}
        .panel-header {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 12px;
          font-weight: 700;
          margin-bottom: 4px;
        }}
        .zoom-btn {{
          padding: 2px 8px;
          font-size: 11px;
        }}
        canvas {{
          width: 100%;
          display: block;
          border-radius: 6px;
          background: {"#ffffff" if is_light else "#131c2e"};
          cursor: crosshair;
        }}
        .checks {{
          display: flex;
          flex-wrap: wrap;
          gap: 10px;
          font-size: 12px;
          margin-bottom: 8px;
          padding: 6px 10px;
          border-radius: 8px;
          background: {"#f8fafc" if is_light else "#1e293b"};
          border: 1px solid {"#cbd5e1" if is_light else "#334155"};
        }}
        .checks label {{
          display: inline-flex;
          align-items: center;
          gap: 4px;
          cursor: pointer;
          font-weight: 600;
        }}
        .tooltip-box {{
          position: fixed;
          pointer-events: none;
          background: rgba(15, 23, 42, 0.92);
          color: #f8fafc;
          border: 1px solid #475569;
          border-radius: 6px;
          padding: 6px 9px;
          font-family: Consolas, monospace;
          font-size: 11px;
          display: none;
          z-index: 999;
        }}
      </style>
    </head>
    <body>
      <div id="tip" class="tooltip-box"></div>

      <div class="toolbar">
        <button id="btnRun">▶ Run</button>
        <button id="btnPause" class="secondary">⏸ Pause</button>
        <button id="btnReset" class="secondary">⟲ Reset</button>
        <button id="btnSavePng" class="secondary">💾 Save Plots PNG</button>
        <span style="font-size:12px;font-weight:600;">Speed:</span>
        <select id="speedSel">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
        <input id="timeSlider" type="range" min="0" max="100" value="0" style="flex:1;min-width:140px;" />
        <div id="readout" class="readout">t = 0.00 s | x = 0.0000 m</div>
      </div>

      <div class="checks">
        <label><input type="checkbox" id="chkX" checked /> Disp x [m]</label>
        <label><input type="checkbox" id="chkV" /> Vel v [m/s]</label>
        <label><input type="checkbox" id="chkA" /> Accel a [m/s²]</label>
        <label><input type="checkbox" id="chkFk" /> Spring Fk [N]</label>
        <label><input type="checkbox" id="chkFc" /> Damper Fc [N]</label>
        <label><input type="checkbox" id="chkF" /> Force F [N]</label>
        <label><input type="checkbox" id="chkRk" checked /> RK45 (x)</label>
        <label><input type="checkbox" id="chkZiZs" /> ZI / ZS</label>
        <label><input type="checkbox" id="chkStepBand" checked /> Step Band & OS</label>
        <label><input type="checkbox" id="chkCases" checked /> Saved Cases</label>
      </div>

      <div class="grid-top" id="topGrid">
        <div class="panel" id="schemPanel">
          <div class="panel-header">
            <span>Physical Schematic</span>
            <button class="zoom-btn secondary" id="btnZoomSchem">🔍 Enlarge</button>
          </div>
          <canvas id="schemCanvas" height="215"></canvas>
        </div>

        <div class="panel" id="infoPanel">
          <div class="panel-header">
            <span>Live Inspector & System Metrics</span>
          </div>
          <div id="liveDetails" style="font-family:Consolas,monospace;font-size:12px;line-height:1.65;padding:6px;"></div>
        </div>
      </div>

      <div class="grid-plots" id="plotsGrid">
        <div class="panel" id="timePanel">
          <div class="panel-header">
            <span>Time Response (Click / Hover curve to jump or inspect)</span>
            <button class="zoom-btn secondary" id="btnZoomTime">🔍 Enlarge</button>
          </div>
          <canvas id="timeCanvas" height="295"></canvas>
        </div>

        <div class="panel" id="phasePanel">
          <div class="panel-header">
            <span>Phase Portrait: x vs. v</span>
            <button class="zoom-btn secondary" id="btnZoomPhase">🔍 Enlarge</button>
          </div>
          <canvas id="phaseCanvas" height="295"></canvas>
        </div>
      </div>

      <script>
        const SIM = {data_json};
        const THEME = "{theme_mode}";
        const isLight = THEME === "light";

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
          settle: isLight ? "#15803d" : "#4ade80",
          bandFill: isLight ? "rgba(21, 128, 61, 0.14)" : "rgba(74, 222, 128, 0.15)",
          massFill: isLight ? "#dbeafe" : "#1e3a5f",
          canvasBg: isLight ? "#ffffff" : "#131c2e"
        }};

        const CASE_COLORS = ["#f59e0b", "#10b981", "#ec4899", "#8b5cf6", "#06b6d4"];
        const N = SIM.t.length;
        let idx = 0;
        let playing = false;
        let lastFrameTime = null;
        let simClock = SIM.t[0] || 0;

        const btnRun = document.getElementById("btnRun");
        const btnPause = document.getElementById("btnPause");
        const btnReset = document.getElementById("btnReset");
        const btnSavePng = document.getElementById("btnSavePng");
        const speedSel = document.getElementById("speedSel");
        const timeSlider = document.getElementById("timeSlider");
        const readout = document.getElementById("readout");
        const liveDetails = document.getElementById("liveDetails");
        const tip = document.getElementById("tip");

        const schemCanvas = document.getElementById("schemCanvas");
        const timeCanvas = document.getElementById("timeCanvas");
        const phaseCanvas = document.getElementById("phaseCanvas");

        timeSlider.max = Math.max(0, N - 1);

        function setupHiDPI(canvas, logicalHeight) {{
          const dpr = window.devicePixelRatio || 1;
          const rect = canvas.getBoundingClientRect();
          const w = Math.max(240, Math.floor(rect.width));
          canvas.width = Math.floor(w * dpr);
          canvas.height = Math.floor(logicalHeight * dpr);
          const ctx = canvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          return {{ ctx, w, h: logicalHeight }};
        }}

        function drawSpring(ctx, x0, x1, y, coils, amp) {{
          const span = Math.max(12, x1 - x0);
          const lead = span * 0.12;
          const inner = span * 0.76;
          const step = inner / (coils * 2);
          ctx.beginPath();
          ctx.moveTo(x0, y);
          ctx.lineTo(x0 + lead, y);
          for (let i = 0; i < coils * 2; i++) {{
            const px = x0 + lead + (i + 0.5) * step;
            const py = y + (i % 2 === 0 ? -amp : amp);
            ctx.lineTo(px, py);
          }}
          ctx.lineTo(x1 - lead, y);
          ctx.lineTo(x1, y);
          ctx.stroke();
        }}

        function drawDamper(ctx, x0, x1, y) {{
          const span = Math.max(24, x1 - x0);
          const c0 = x0 + span * 0.15;
          const c1 = x0 + span * 0.65;
          const px = Math.max(c0 + 6, Math.min(c1 - 4, x1 - span * 0.15));
          ctx.beginPath();
          ctx.moveTo(x0, y);
          ctx.lineTo(c0, y);
          ctx.moveTo(c0, y - 8);
          ctx.lineTo(c1, y - 8);
          ctx.moveTo(c0, y + 8);
          ctx.lineTo(c1, y + 8);
          ctx.moveTo(c0, y - 8);
          ctx.lineTo(c0, y + 8);
          ctx.stroke();

          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(px, y - 6);
          ctx.lineTo(px, y + 6);
          ctx.stroke();

          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(px, y);
          ctx.lineTo(x1, y);
          ctx.stroke();
        }}

        function renderSchematic() {{
          const h = document.getElementById("schemPanel").dataset.large === "1" ? 330 : 215;
          const {{ ctx, w, h: ch }} = setupHiDPI(schemCanvas, h);
          ctx.fillStyle = COL.canvasBg;
          ctx.fillRect(0, 0, w, ch);

          const xVal = SIM.x[idx] || 0;
          const fVal = SIM.f[idx] || 0;

          const wallX = 44;
          const topY = 24;
          const botY = ch - 30;
          const midY = (topY + botY) * 0.5;

          ctx.strokeStyle = COL.fg;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(wallX, topY);
          ctx.lineTo(wallX, botY);
          ctx.stroke();

          ctx.lineWidth = 1.4;
          for (let hy = topY; hy <= botY; hy += 12) {{
            ctx.beginPath();
            ctx.moveTo(wallX - 10, hy + 6);
            ctx.lineTo(wallX, hy);
            ctx.stroke();
          }}

          const eqX = Math.min(w * 0.45, wallX + 190);
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = COL.muted;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(eqX, topY - 4);
          ctx.lineTo(eqX, botY + 4);
          ctx.stroke();
          ctx.restore();

          ctx.fillStyle = COL.muted;
          ctx.font = "11px Segoe UI";
          ctx.fillText("x = 0", eqX + 5, topY + 10);

          const maxDispPx = Math.max(25, Math.min(75, (w - eqX - 95) * 0.65));
          const dispPx = Math.max(-maxDispPx, Math.min(maxDispPx, xVal * 320));

          const massW = 48;
          const massH = 50;
          const mCx = eqX + dispPx;
          const mLeft = mCx - massW * 0.5;
          const mRight = mCx + massW * 0.5;

          ctx.strokeStyle = COL.fg;
          ctx.lineWidth = 2;
          ctx.fillStyle = COL.fg;
          ctx.font = "bold 11px Segoe UI";

          if (SIM.config === "ms") {{
            drawSpring(ctx, wallX, mLeft, midY, 6, 8);
            ctx.fillText("k", (wallX + mLeft) * 0.5 - 3, midY - 14);
          }} else if (SIM.config === "md") {{
            drawDamper(ctx, wallX, mLeft, midY);
            ctx.fillText("c", (wallX + mLeft) * 0.5 - 3, midY - 14);
          }} else {{
            drawSpring(ctx, wallX, mLeft, midY - 17, 5, 6);
            ctx.fillText("k", (wallX + mLeft) * 0.5 - 3, midY - 26);
            drawDamper(ctx, wallX, mLeft, midY + 17);
            ctx.fillText("c", (wallX + mLeft) * 0.5 - 3, midY + 32);
          }}

          ctx.fillStyle = COL.massFill;
          ctx.strokeStyle = COL.fg;
          ctx.lineWidth = 2;
          ctx.fillRect(mLeft, midY - massH * 0.5, massW, massH);
          ctx.strokeRect(mLeft, midY - massH * 0.5, massW, massH);

          ctx.fillStyle = COL.fg;
          ctx.font = "bold 13px Segoe UI";
          ctx.fillText("m", mCx - 5, midY + 5);

          const arrY = botY - 8;
          ctx.strokeStyle = COL.fg;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(mCx - 16, arrY);
          ctx.lineTo(mCx + 18, arrY);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(mCx + 18, arrY);
          ctx.lineTo(mCx + 12, arrY - 4);
          ctx.lineTo(mCx + 12, arrY + 4);
          ctx.closePath();
          ctx.fill();
          ctx.font = "10.5px Segoe UI";
          ctx.fillText("x(t), v(t)", mCx - 18, arrY + 13);

          if (Math.abs(fVal) > 1e-6) {{
            const sgn = fVal >= 0 ? 1 : -1;
            const len = Math.max(18, Math.min(54, Math.abs(fVal) * 32));
            const ax0 = sgn > 0 ? mRight : mLeft;
            const ax1 = ax0 + sgn * len;
            ctx.strokeStyle = COL.force;
            ctx.fillStyle = COL.force;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(ax0, midY);
            ctx.lineTo(ax1, midY);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(ax1, midY);
            ctx.lineTo(ax1 - sgn * 8, midY - 5);
            ctx.lineTo(ax1 - sgn * 8, midY + 5);
            ctx.closePath();
            ctx.fill();

            ctx.font = "bold 11px Segoe UI";
            ctx.fillText("F(t)", (ax0 + ax1) * 0.5 - 10, midY - 10);
          }}

          ctx.fillStyle = COL.muted;
          ctx.font = "bold 11px Segoe UI";
          ctx.fillText("Status: " + SIM.stability_short, wallX, ch - 6);
        }}

        function getPlotRect(w, h) {{
          return {{ left: 56, right: w - 18, top: 44, bottom: h - 36 }};
        }}

        function drawCurve(ctx, xs, ys, xMin, xMax, yMin, yMax, rect, color, lw, dash, markersOnly) {{
          const pw = rect.right - rect.left;
          const ph = rect.bottom - rect.top;
          const xSpan = Math.max(1e-12, xMax - xMin);
          const ySpan = Math.max(1e-12, yMax - yMin);
          const toPx = (vx) => rect.left + ((vx - xMin) / xSpan) * pw;
          const toPy = (vy) => rect.bottom - ((vy - yMin) / ySpan) * ph;

          ctx.save();
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          ctx.lineWidth = lw;
          if (dash && dash.length) ctx.setLineDash(dash);

          if (!markersOnly) {{
            ctx.beginPath();
            let started = false;
            for (let i = 0; i < xs.length; i++) {{
              const px = toPx(xs[i]);
              const py = toPy(ys[i]);
              if (!started) {{ ctx.moveTo(px, py); started = true; }}
              else {{ ctx.lineTo(px, py); }}
            }}
            ctx.stroke();
          }} else {{
            const stride = Math.max(1, Math.floor(N / 75));
            for (let i = 0; i < xs.length; i += stride) {{
              ctx.beginPath();
              ctx.arc(toPx(xs[i]), toPy(ys[i]), 3, 0, Math.PI * 2);
              ctx.fill();
            }}
          }}
          ctx.restore();
        }}

        let lastTimeMeta = null;
        let lastPhaseMeta = null;

        function renderTimePlot() {{
          const h = document.getElementById("timePanel").dataset.large === "1" ? 450 : 295;
          const {{ ctx, w, h: ch }} = setupHiDPI(timeCanvas, h);
          ctx.fillStyle = COL.canvasBg;
          ctx.fillRect(0, 0, w, ch);

          const rect = getPlotRect(w, ch);
          const tMin = SIM.t[0] || 0;
          const tMax = Math.max(tMin + 1e-9, SIM.t[N - 1] || 0);
          const tCur = SIM.t[idx] || 0;

          const showX = document.getElementById("chkX").checked;
          const showV = document.getElementById("chkV").checked;
          const showA = document.getElementById("chkA").checked;
          const showFk = document.getElementById("chkFk").checked;
          const showFc = document.getElementById("chkFc").checked;
          const showF = document.getElementById("chkF").checked;
          const showRk = document.getElementById("chkRk").checked;
          const showZiZs = document.getElementById("chkZiZs").checked;
          const showStepBand = document.getElementById("chkStepBand").checked;
          const showCases = document.getElementById("chkCases").checked;

          const hasDispStepBand = (
            showStepBand &&
            SIM.config === "msd" &&
            SIM.step_final !== null &&
            SIM.step_final !== undefined
          );

          let allVals = [];
          if (showX) allVals = allVals.concat(SIM.x);
          if (showV) allVals = allVals.concat(SIM.v);
          if (showA) allVals = allVals.concat(SIM.a);
          if (showFk) allVals = allVals.concat(SIM.fk);
          if (showFc) allVals = allVals.concat(SIM.fc);
          if (showF) allVals = allVals.concat(SIM.f);
          if (showRk && showX) allVals = allVals.concat(SIM.x_rk);
          if (showZiZs) allVals = allVals.concat(SIM.x_zi, SIM.x_zs);
          if (hasDispStepBand) {{
            allVals.push(SIM.step_final, SIM.step_peak_val);
          }}
          if (showCases && SIM.cases) {{
            for (const cItem of SIM.cases) allVals = allVals.concat(cItem.x);
          }}
          if (allVals.length === 0) allVals = [0, 1];

          let yMin = Math.min(...allVals);
          let yMax = Math.max(...allVals);
          if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || Math.abs(yMax - yMin) < 1e-9) {{
            yMin = -0.1; yMax = 0.1;
          }}
          const pad = 0.14 * (yMax - yMin);
          yMin -= pad; yMax += pad;

          const ySpan = Math.max(1e-12, yMax - yMin);
          const toPy = (vy) => rect.bottom - ((vy - yMin) / ySpan) * (rect.bottom - rect.top);
          const toPx = (vx) => rect.left + ((vx - tMin) / (tMax - tMin)) * (rect.right - rect.left);

          ctx.strokeStyle = COL.grid;
          ctx.lineWidth = 1;
          for (let g = 0; g <= 5; g++) {{
            const gy = rect.top + (g / 5) * (rect.bottom - rect.top);
            ctx.beginPath(); ctx.moveTo(rect.left, gy); ctx.lineTo(rect.right, gy); ctx.stroke();
            const val = yMax - (g / 5) * (yMax - yMin);
            ctx.fillStyle = COL.muted;
            ctx.font = "10px Consolas";
            ctx.fillText(val.toFixed(2), 6, gy + 3);
          }}
          for (let gx = 0; gx <= 5; gx++) {{
            const px = rect.left + (gx / 5) * (rect.right - rect.left);
            ctx.beginPath(); ctx.moveTo(px, rect.top); ctx.lineTo(px, rect.bottom); ctx.stroke();
            const tv = tMin + (gx / 5) * (tMax - tMin);
            ctx.fillStyle = COL.muted;
            ctx.font = "10px Consolas";
            ctx.fillText(tv.toFixed(1) + "s", px - 10, rect.bottom + 15);
          }}

          if (hasDispStepBand) {{
            const yf = SIM.step_final;
            const hb = SIM.step_band_half || 0;
            const yTopBand = Math.max(rect.top, Math.min(rect.bottom, toPy(yf + hb)));
            const yBotBand = Math.max(rect.top, Math.min(rect.bottom, toPy(yf - hb)));
            const yFinPx = Math.max(rect.top, Math.min(rect.bottom, toPy(yf)));

            ctx.fillStyle = COL.bandFill;
            ctx.fillRect(rect.left, Math.min(yTopBand, yBotBand), rect.right - rect.left, Math.abs(yBotBand - yTopBand) || 3);

            ctx.save();
            ctx.setLineDash([2, 3]);
            ctx.strokeStyle = COL.settle;
            ctx.lineWidth = 1.3;
            ctx.beginPath(); ctx.moveTo(rect.left, yFinPx); ctx.lineTo(rect.right, yFinPx); ctx.stroke();
            ctx.restore();
          }}

          ctx.strokeStyle = COL.fg;
          ctx.strokeRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top);

          const end = Math.min(N, idx + 1);
          const tSub = SIM.t.slice(0, end);

          if (showX) drawCurve(ctx, tSub, SIM.x.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.line, 2.2, [], false);
          if (showV) drawCurve(ctx, tSub, SIM.v.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.vel, 1.6, [5, 4], false);
          if (showA) drawCurve(ctx, tSub, SIM.a.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.acc, 1.5, [6, 3, 2, 3], false);
          if (showFk) drawCurve(ctx, tSub, SIM.fk.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.fk, 1.5, [], false);
          if (showFc) drawCurve(ctx, tSub, SIM.fc.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.fc, 1.5, [], false);
          if (showF) drawCurve(ctx, tSub, SIM.f.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.force, 1.5, [2, 3], false);
          if (showRk && showX) drawCurve(ctx, tSub, SIM.x_rk.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.rk, 1.5, [], true);
          if (showZiZs) {{
            drawCurve(ctx, tSub, SIM.x_zi.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.zi, 1.6, [5, 3], false);
            drawCurve(ctx, tSub, SIM.x_zs.slice(0, end), tMin, tMax, yMin, yMax, rect, COL.zs, 1.6, [6, 3, 2, 3], false);
          }}
          if (showCases && SIM.cases) {{
            SIM.cases.forEach((cItem, cIdx) => {{
              const cc = CASE_COLORS[cIdx % CASE_COLORS.length];
              drawCurve(ctx, tSub, cItem.x.slice(0, end), tMin, tMax, yMin, yMax, rect, cc, 1.6, [5, 3], false);
            }});
          }}

          if (hasDispStepBand && SIM.step_os_pct > 0.05 && SIM.step_peak_t !== null && SIM.step_peak_t !== undefined && tCur >= SIM.step_peak_t) {{
            const pkX = toPx(SIM.step_peak_t);
            const pkY = toPy(SIM.step_peak_val);
            ctx.fillStyle = COL.rk;
            ctx.beginPath();
            ctx.moveTo(pkX, pkY - 6);
            ctx.lineTo(pkX - 5, pkY + 4);
            ctx.lineTo(pkX + 5, pkY + 4);
            ctx.closePath();
            ctx.fill();
          }}

          const ts = hasDispStepBand ? SIM.settling_time : null;
          const reachedSettle = ts !== null && ts !== undefined && tCur >= ts;
          if (reachedSettle) {{
            const sPx = toPx(ts);
            ctx.save();
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = COL.settle;
            ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.moveTo(sPx, rect.top); ctx.lineTo(sPx, rect.bottom); ctx.stroke();
            ctx.restore();

            ctx.fillStyle = COL.settle;
            ctx.font = "bold 11px Segoe UI";
            const labelX = Math.min(rect.right - 150, Math.max(rect.left + 6, sPx + 4));
            ctx.fillText("Settling (2%) @ t=" + ts.toFixed(2) + "s", labelX, rect.top + 14);
          }}

          ctx.fillStyle = COL.fg;
          ctx.font = "bold 10.5px Segoe UI";
          const statusMsg = reachedSettle
            ? "Settling reached • " + SIM.stability_short
            : SIM.stability_short;
          ctx.fillText(statusMsg + " | " + SIM.input_plot_tag, rect.left + 6, rect.top - 22);
          ctx.fillStyle = COL.muted;
          ctx.font = "10px Segoe UI";
          ctx.fillText(SIM.mass_plot_tag, rect.left + 6, rect.top - 8);

          const curPx = toPx(tCur);
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = COL.fg;
          ctx.beginPath(); ctx.moveTo(curPx, rect.top); ctx.lineTo(curPx, rect.bottom); ctx.stroke();
          ctx.restore();

          if (showX) {{
            const curPy = toPy(SIM.x[idx]);
            ctx.fillStyle = reachedSettle ? COL.settle : COL.line;
            ctx.beginPath(); ctx.arc(curPx, curPy, 4.5, 0, Math.PI * 2); ctx.fill();
          }}

          lastTimeMeta = {{ rect, tMin, tMax, yMin, yMax }};
        }}

        function renderPhasePlot() {{
          const h = document.getElementById("phasePanel").dataset.large === "1" ? 450 : 295;
          const {{ ctx, w, h: ch }} = setupHiDPI(phaseCanvas, h);
          ctx.fillStyle = COL.canvasBg;
          ctx.fillRect(0, 0, w, ch);

          const rect = getPlotRect(w, ch);
          const showCases = document.getElementById("chkCases").checked;

          let allX = SIM.x.slice();
          let allV = SIM.v.slice();
          if (showCases && SIM.cases) {{
            for (const cItem of SIM.cases) {{
              allX = allX.concat(cItem.x);
              allV = allV.concat(cItem.v || []);
            }}
          }}
          const hasEqPoint = (SIM.config === "msd" && SIM.step_final !== null && SIM.step_final !== undefined);
          if (hasEqPoint) {{
            allX.push(SIM.step_final);
            allV.push(0);
          }}

          let xMin = Math.min(...allX);
          let xMax = Math.max(...allX);
          let vMin = Math.min(...allV);
          let vMax = Math.max(...allV);
          if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || Math.abs(xMax - xMin) < 1e-9) {{
            xMin = -0.05; xMax = 0.05;
          }}
          if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || Math.abs(vMax - vMin) < 1e-9) {{
            vMin = -0.1; vMax = 0.1;
          }}
          const xp = 0.12 * (xMax - xMin);
          const vp = 0.12 * (vMax - vMin);
          xMin -= xp; xMax += xp; vMin -= vp; vMax += vp;

          ctx.strokeStyle = COL.grid;
          ctx.lineWidth = 1;
          for (let g = 0; g <= 5; g++) {{
            const gy = rect.top + (g / 5) * (rect.bottom - rect.top);
            ctx.beginPath(); ctx.moveTo(rect.left, gy); ctx.lineTo(rect.right, gy); ctx.stroke();
            const vv = vMax - (g / 5) * (vMax - vMin);
            ctx.fillStyle = COL.muted;
            ctx.font = "10px Consolas";
            ctx.fillText(vv.toFixed(2), 6, gy + 3);
          }}
          for (let gx = 0; gx <= 5; gx++) {{
            const px = rect.left + (gx / 5) * (rect.right - rect.left);
            ctx.beginPath(); ctx.moveTo(px, rect.top); ctx.lineTo(px, rect.bottom); ctx.stroke();
            const xv = xMin + (gx / 5) * (xMax - xMin);
            ctx.fillStyle = COL.muted;
            ctx.font = "10px Consolas";
            ctx.fillText(xv.toFixed(3), px - 14, rect.bottom + 15);
          }}

          ctx.strokeStyle = COL.fg;
          ctx.strokeRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top);

          ctx.fillStyle = COL.fg;
          ctx.font = "bold 10.5px Segoe UI";
          ctx.fillText(SIM.stability_short + " • " + SIM.input_label, rect.left + 6, rect.top - 22);
          ctx.fillStyle = COL.muted;
          ctx.font = "10px Segoe UI";
          ctx.fillText(SIM.mass_band + " | " + SIM.char_params, rect.left + 6, rect.top - 8);

          const end = Math.min(N, idx + 1);
          if (showCases && SIM.cases) {{
            SIM.cases.forEach((cItem, cIdx) => {{
              if (cItem.v && cItem.v.length === cItem.x.length) {{
                const cc = CASE_COLORS[cIdx % CASE_COLORS.length];
                drawCurve(ctx, cItem.x.slice(0, end), cItem.v.slice(0, end), xMin, xMax, vMin, vMax, rect, cc, 1.5, [5, 3], false);
              }}
            }});
          }}

          drawCurve(ctx, SIM.x.slice(0, end), SIM.v.slice(0, end), xMin, xMax, vMin, vMax, rect, COL.line, 2.2, [], false);

          const toPx = (vx) => rect.left + ((vx - xMin) / Math.max(1e-12, xMax - xMin)) * (rect.right - rect.left);
          const toPy = (vy) => rect.bottom - ((vy - vMin) / Math.max(1e-12, vMax - vMin)) * (rect.bottom - rect.top);

          if (hasEqPoint) {{
            const eqPx = toPx(SIM.step_final);
            const eqPy = toPy(0);
            ctx.strokeStyle = COL.rk;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(eqPx - 5, eqPy - 5); ctx.lineTo(eqPx + 5, eqPy + 5);
            ctx.moveTo(eqPx + 5, eqPy - 5); ctx.lineTo(eqPx - 5, eqPy + 5);
            ctx.stroke();
          }}

          ctx.fillStyle = "#16a34a";
          ctx.beginPath(); ctx.arc(toPx(SIM.x[0]), toPy(SIM.v[0]), 5, 0, Math.PI * 2); ctx.fill();

          ctx.fillStyle = COL.rk;
          ctx.beginPath(); ctx.arc(toPx(SIM.x[idx]), toPy(SIM.v[idx]), 5.5, 0, Math.PI * 2); ctx.fill();

          lastPhaseMeta = {{ rect, xMin, xMax, vMin, vMax }};
        }}

        function updateUI() {{
          timeSlider.value = idx;
          const tVal = SIM.t[idx] || 0;
          const xVal = SIM.x[idx] || 0;
          const vVal = SIM.v[idx] || 0;
          const aVal = SIM.a[idx] || 0;
          const fVal = SIM.f[idx] || 0;
          const fkVal = SIM.fk[idx] || 0;
          const fcVal = SIM.fc[idx] || 0;
          const dxCur = SIM.dx_abs[idx] || 0;

          const ts = (SIM.config === "msd") ? SIM.settling_time : null;
          const settleBadge = (ts !== null && ts !== undefined && tVal >= ts)
            ? ` | Settling (2%) @ ${{ts.toFixed(2)}}s`
            : "";

          readout.textContent = `t = ${{tVal.toFixed(2)}} s | x = ${{xVal.toFixed(4)}} m | ${{SIM.stability_short}}${{settleBadge}}`;
          liveDetails.innerHTML = `
            <div><b>Model:</b> ${{SIM.config_name}}</div>
            <div><b>Input Meaning:</b> ${{SIM.input_label}} • <b>Key Param:</b> ${{SIM.input_key_param}} • <code>${{SIM.input_formula}}</code></div>
            <div><b>Mass Range Effect:</b> <b>${{SIM.mass_band}}</b> — ${{SIM.mass_summary}}</div>
            <div><b>Poles:</b> [${{SIM.poles}}] • <b>Stability:</b> ${{SIM.stability}}</div>
            <div><b>Characteristic:</b> ${{SIM.char_params}}</div>
            <div><b>Analytical vs RK45:</b> Max |Δx| = ${{SIM.max_dx}} m, Max |Δv| = ${{SIM.max_dv}} m/s | |Δx(t)| = ${{dxCur.toExponential(2)}} m</div>
            ${{SIM.step_metrics_html}}
            <hr style="border:none;border-top:1px solid ${{COL.grid}};margin:6px 0;" />
            <div><b>At t = ${{tVal.toFixed(2)}} s:</b> x = ${{xVal.toFixed(4)}} m, v = ${{vVal.toFixed(4)}} m/s, a = ${{aVal.toFixed(3)}} m/s²</div>
            <div><b>Forces & Decomposition:</b> F(t) = ${{fVal.toFixed(3)}} N, Fk = ${{fkVal.toFixed(3)}} N, Fc = ${{fcVal.toFixed(3)}} N | x_ZI = ${{(SIM.x_zi[idx]||0).toFixed(4)}} m, x_ZS = ${{(SIM.x_zs[idx]||0).toFixed(4)}} m</div>
          `;

          renderSchematic();
          renderTimePlot();
          renderPhasePlot();
        }}

        function stepLoop(now) {{
          if (!playing) return;
          if (lastFrameTime === null) lastFrameTime = now;
          const dtReal = (now - lastFrameTime) / 1000.0;
          lastFrameTime = now;

          const spd = parseFloat(speedSel.value) || 1.0;
          simClock += dtReal * spd;

          while (idx < N - 1 && SIM.t[idx + 1] <= simClock) {{
            idx++;
          }}

          if (idx >= N - 1) {{
            idx = N - 1;
            playing = false;
            lastFrameTime = null;
          }}

          updateUI();
          if (playing) requestAnimationFrame(stepLoop);
        }}

        btnRun.addEventListener("click", () => {{
          if (idx >= N - 1) {{ idx = 0; simClock = SIM.t[0] || 0; }}
          else {{ simClock = SIM.t[idx] || 0; }}
          playing = true;
          lastFrameTime = null;
          requestAnimationFrame(stepLoop);
        }});

        btnPause.addEventListener("click", () => {{
          playing = false;
          lastFrameTime = null;
        }});

        btnReset.addEventListener("click", () => {{
          playing = false;
          lastFrameTime = null;
          idx = 0;
          simClock = SIM.t[0] || 0;
          updateUI();
        }});

        btnSavePng.addEventListener("click", () => {{
          const gap = 14;
          const headerH = 44;
          const w = Math.max(timeCanvas.width, phaseCanvas.width);
          const h = headerH + timeCanvas.height + phaseCanvas.height + gap;

          const out = document.createElement("canvas");
          out.width = w;
          out.height = h;
          const octx = out.getContext("2d");

          octx.fillStyle = COL.canvasBg;
          octx.fillRect(0, 0, w, h);

          octx.fillStyle = COL.fg;
          octx.font = "bold 14px Segoe UI";
          octx.fillText(`${{SIM.config_name}} | ${{SIM.stability_short}} | ${{SIM.input_plot_tag}}`, 12, 18);
          octx.fillStyle = COL.muted;
          octx.font = "12px Segoe UI";
          octx.fillText(`${{SIM.mass_plot_tag}}`, 12, 36);

          octx.drawImage(timeCanvas, 0, headerH);
          octx.drawImage(phaseCanvas, 0, headerH + timeCanvas.height + gap);

          const link = document.createElement("a");
          link.download = `mechanical_plots_${{SIM.config || "sim"}}.png`;
          link.href = out.toDataURL("image/png");
          link.click();
        }});

        timeSlider.addEventListener("input", (e) => {{
          playing = false;
          lastFrameTime = null;
          idx = Math.max(0, Math.min(N - 1, parseInt(e.target.value, 10) || 0));
          simClock = SIM.t[idx] || 0;
          updateUI();
        }});

        ["chkX", "chkV", "chkA", "chkFk", "chkFc", "chkF", "chkRk", "chkZiZs", "chkStepBand", "chkCases"].forEach((id) => {{
          document.getElementById(id).addEventListener("change", () => {{
            renderTimePlot();
            renderPhasePlot();
          }});
        }});

        timeCanvas.addEventListener("click", (e) => {{
          if (!lastTimeMeta) return;
          const rect = timeCanvas.getBoundingClientRect();
          const px = e.clientX - rect.left;
          const {{ rect: pr, tMin, tMax }} = lastTimeMeta;
          if (px >= pr.left && px <= pr.right) {{
            const tClicked = tMin + ((px - pr.left) / Math.max(1, pr.right - pr.left)) * (tMax - tMin);
            let best = 0;
            let bestDist = Math.abs((SIM.t[0] || 0) - tClicked);
            for (let i = 1; i < N; i++) {{
              const d = Math.abs(SIM.t[i] - tClicked);
              if (d < bestDist) {{ bestDist = d; best = i; }}
            }}
            playing = false;
            idx = best;
            simClock = SIM.t[idx] || 0;
            updateUI();
          }}
        }});

        timeCanvas.addEventListener("mousemove", (e) => {{
          if (!lastTimeMeta) return;
          const rect = timeCanvas.getBoundingClientRect();
          const px = e.clientX - rect.left;
          const {{ rect: pr, tMin, tMax }} = lastTimeMeta;
          if (px >= pr.left && px <= pr.right) {{
            const tHover = tMin + ((px - pr.left) / Math.max(1, pr.right - pr.left)) * (tMax - tMin);
            let iNear = Math.round(((tHover - tMin) / Math.max(1e-12, tMax - tMin)) * (N - 1));
            iNear = Math.max(0, Math.min(N - 1, iNear));
            tip.style.display = "block";
            tip.style.left = (e.clientX + 12) + "px";
            tip.style.top = (e.clientY + 12) + "px";
            tip.innerHTML = `t = ${{SIM.t[iNear].toFixed(3)}} s<br>x = ${{SIM.x[iNear].toFixed(4)}} m<br>v = ${{SIM.v[iNear].toFixed(4)}} m/s<br>F = ${{SIM.f[iNear].toFixed(3)}} N`;
          }} else {{
            tip.style.display = "none";
          }}
        }});
        timeCanvas.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});

        phaseCanvas.addEventListener("mousemove", (e) => {{
          if (!lastPhaseMeta) return;
          const rect = phaseCanvas.getBoundingClientRect();
          const px = e.clientX - rect.left;
          const py = e.clientY - rect.top;
          const {{ rect: pr, xMin, xMax, vMin, vMax }} = lastPhaseMeta;
          const xH = xMin + ((px - pr.left) / Math.max(1, pr.right - pr.left)) * (xMax - xMin);
          const vH = vMax - ((py - pr.top) / Math.max(1, pr.bottom - pr.top)) * (vMax - vMin);
          let best = 0, bestD = Infinity;
          for (let i = 0; i < N; i++) {{
            const d = (SIM.x[i] - xH) ** 2 + (SIM.v[i] - vH) ** 2;
            if (d < bestD) {{ bestD = d; best = i; }}
          }}
          tip.style.display = "block";
          tip.style.left = (e.clientX + 12) + "px";
          tip.style.top = (e.clientY + 12) + "px";
          tip.innerHTML = `Point @ t = ${{SIM.t[best].toFixed(2)}} s<br>x = ${{SIM.x[best].toFixed(4)}} m<br>v = ${{SIM.v[best].toFixed(4)}} m/s`;
        }});
        phaseCanvas.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});

        schemCanvas.addEventListener("mousemove", (e) => {{
          tip.style.display = "block";
          tip.style.left = (e.clientX + 12) + "px";
          tip.style.top = (e.clientY + 12) + "px";
          tip.innerHTML = `${{SIM.config_name}}<br>${{SIM.stability_short}}<br>x(t) = ${{(SIM.x[idx]||0).toFixed(4)}} m<br>v(t) = ${{(SIM.v[idx]||0).toFixed(4)}} m/s<br>F(t) = ${{(SIM.f[idx]||0).toFixed(3)}} N`;
        }});
        schemCanvas.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});

        function toggleZoom(panelId, btnId, otherGridId) {{
          const panel = document.getElementById(panelId);
          const btn = document.getElementById(btnId);
          const isLarge = panel.dataset.large === "1";
          panel.dataset.large = isLarge ? "0" : "1";
          btn.textContent = isLarge ? "🔍 Enlarge" : "↙ Normal";
          if (otherGridId === "topGrid") {{
            document.getElementById("topGrid").style.gridTemplateColumns = isLarge ? "1.05fr 1.95fr" : "1fr";
          }} else {{
            document.getElementById("plotsGrid").style.gridTemplateColumns = isLarge ? "1fr 1fr" : "1fr";
          }}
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


def main():
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    if "cases" not in st.session_state:
        st.session_state.cases = []
    if "c_slider" not in st.session_state:
        st.session_state.c_slider = 5.0

    is_light = st.session_state.theme == "light"
    inject_theme_css(is_light)

    head_l, head_r = st.columns([5.2, 1.3])
    with head_l:
        st.title("Mechanical Systems Simulator")
        st.caption("Interactive Real-Time Motion & Plots • Analytical (expm) vs. RK45")
    with head_r:
        st.write("")
        st.button(
            "🌙 Dark Theme" if is_light else "☀️ Light Theme",
            use_container_width=True,
            key="theme_btn",
            on_click=_toggle_theme_callback,
        )

    with st.sidebar:
        st.header("⚙️ Settings")

        cfg = st.selectbox(
            "Configuration",
            options=list(CONFIG_NAMES.keys()),
            format_func=lambda k: CONFIG_NAMES[k],
            index=2,
            key="cfg_select",
        )
        inp_type = st.selectbox("Input Type", options=INPUT_TYPES, index=0, key="inp_select")

        st.divider()
        st.subheader("System Parameters")
        m = st.slider("Mass m [kg]", 0.1, 20.0, 1.0, 0.1, key="m_slider")
        k = st.slider("Stiffness k [N/m]", 0.0, 200.0, 20.0, 0.5, disabled=(cfg == "md"), key="k_slider")
        c = st.slider("Damping c [N·s/m]", 0.0, 100.0, 5.0, 0.1, disabled=(cfg == "ms"), key="c_slider")

        st.caption("Damping Regimes (MSD)")
        p1, p2 = st.columns(2)
        p1.button(
            "Undamped (ζ=0)",
            use_container_width=True,
            key="preset_undamped",
            on_click=_set_c_value,
            args=(0.0,),
        )
        p2.button(
            "Underdamped (ζ=0.3)",
            use_container_width=True,
            key="preset_underdamped",
            on_click=_set_c_value,
            args=(0.6 * math.sqrt(max(k, 0.0) * max(m, 1e-6)),),
        )

        p3, p4 = st.columns(2)
        p3.button(
            "Critical (ζ=1)",
            use_container_width=True,
            key="preset_critical",
            on_click=_set_c_value,
            args=(2.0 * math.sqrt(max(k, 0.0) * max(m, 1e-6)),),
        )
        p4.button(
            "Overdamped (ζ=2.5)",
            use_container_width=True,
            key="preset_overdamped",
            on_click=_set_c_value,
            args=(5.0 * math.sqrt(max(k, 0.0) * max(m, 1e-6)),),
        )

        st.divider()
        st.subheader("Input Settings")
        f0 = st.slider("Amplitude F0 [N]", 0.0, 20.0, 1.0, 0.1, key="f0_slider")
        sine_w = st.slider("Sine Freq Ω [rad/s]", 0.1, 20.0, 3.0, 0.1, key="sine_w_slider")
        sine_phase = st.slider("Sine Phase [deg]", -180.0, 180.0, 0.0, 5.0, key="sine_phase_slider")
        ramp_slope = st.slider("Ramp Slope [N/s]", 0.0, 10.0, 1.0, 0.1, key="ramp_slope_slider")
        pulse_tp = st.slider("Pulse Width Tp [s]", 0.1, 10.0, 2.0, 0.1, key="pulse_tp_slider")

        st.divider()
        st.subheader("Initial Conditions & Solver")
        x0 = st.number_input("Initial x0 [m]", value=0.0, step=0.01, format="%.3f", key="x0_input")
        v0 = st.number_input("Initial v0 [m/s]", value=0.0, step=0.05, format="%.3f", key="v0_input")
        t_end = st.number_input("Duration T [s]", min_value=0.5, max_value=60.0, value=10.0, step=0.5, key="t_end_input")
        dt = st.number_input("Step dt [s]", min_value=0.005, max_value=0.2, value=0.01, step=0.005, format="%.3f", key="dt_input")
        rtol = st.number_input("RK45 rtol", value=1e-8, format="%.1e", key="rtol_input")
        atol = st.number_input("RK45 atol", value=1e-10, format="%.1e", key="atol_input")

        st.divider()
        st.subheader("Load / Save Config")
        st.file_uploader("Load Config JSON", type=["json"], key="cfg_upload_file", on_change=_load_config_json)
        if "load_status" in st.session_state:
            st.caption(st.session_state["load_status"])

        st.divider()
        st.subheader("Compare Cases")
        cc1, cc2 = st.columns(2)
        cc1.button("+ Add Case", use_container_width=True, key="add_case_btn", on_click=_add_case_callback)
        cc2.button("Clear Cases", use_container_width=True, key="clear_cases_btn", on_click=_clear_cases_callback)

        if st.session_state.cases:
            st.caption(f"Saved cases ({len(st.session_state.cases)}):")
            for idx_c, item_c in enumerate(st.session_state.cases, start=1):
                st.text(f"{idx_c}. {item_c['label']}")

    params = {
        "input_type": inp_type,
        "f0": float(f0),
        "sine_w": float(sine_w),
        "sine_phase": float(sine_phase),
        "ramp_slope": float(ramp_slope),
        "pulse_tp": float(pulse_tp),
        "rtol": float(rtol),
        "atol": float(atol),
    }

    n_pts = max(2, int(math.floor(t_end / dt)) + 1)
    t_arr = np.linspace(0.0, dt * (n_pts - 1), n_pts)
    x_ana, v_ana = analytic(t_arr, x0, v0, cfg, m, k, c, params)
    x_rk, v_rk = numeric(t_arr, x0, v0, cfg, m, k, c, params)
    der_ana = derived(t_arr, x_ana, v_ana, cfg, m, k, c, params)
    x_zi, _ = analytic(t_arr, x0, v0, cfg, m, k, c, dict(params, f0=0.0, ramp_slope=0.0))
    x_zs, _ = analytic(t_arr, 0.0, 0.0, cfg, m, k, c, params)
    dx_abs = np.abs(x_ana - x_rk)
    meta = system_metrics(cfg, m, k, c)

    inp_desc = input_descriptor(params, wn=meta["wn"])
    mass_info = mass_range_analysis(cfg, m, k, c, params)

    st.info(
        f"**Input:** {inp_desc['label']} • {inp_desc['key_param']} • `{inp_desc['formula']}`  \n"
        f"**Mass Range ({mass_info['band']}):** {mass_info['summary']}"
    )

    cases_payload = []
    for cs in st.session_state.cases:
        cx, cv = analytic(t_arr, cs["x0"], cs["v0"], cs["cfg"], cs["m"], cs["k"], cs["c"], cs["params"])
        cases_payload.append(
            {
                "label": cs["label"],
                "x": [float(v) for v in cx],
                "v": [float(v) for v in cv],
            }
        )

    poles_txt = ", ".join(
        f"{p.real:+.3f}{p.imag:+.3f}j" if abs(p.imag) > 1e-9 else f"{p.real:+.3f}" for p in meta["poles"]
    )
    extra_txt = []
    if meta["wn"] is not None:
        extra_txt.append(f"ωn = {meta['wn']:.3f} rad/s")
    if meta["zeta"] is not None:
        extra_txt.append(f"ζ = {meta['zeta']:.3f}")
    if meta["wd"] is not None:
        extra_txt.append(f"ωd = {meta['wd']:.3f} rad/s")
    if meta["tau"] is not None:
        extra_txt.append(f"τ = {meta['tau']:.3f} s")

    sm = step_metrics(t_arr, x_ana, cfg, "x", m, k, c, params) if cfg == "msd" else (
        step_metrics(t_arr, v_ana, cfg, "v", m, k, c, params) if cfg == "md" else None
    )
    sm_html = ""
    ts_val = None
    step_final = None
    step_band_half = None
    step_os_pct = 0.0
    step_peak_t = None
    step_peak_val = None

    if sm is not None:
        ts_val = sm["settling_time_2pct"]
        step_final = sm["final_val"]
        step_band_half = sm["band_half"]
        step_os_pct = sm["overshoot_pct"]
        step_peak_t = sm["peak_t"]
        step_peak_val = sm["peak_val"]
        ts_str = f"{ts_val:.2f} s" if ts_val is not None else "N/A"
        lbl_out = "x" if sm["output_key"] == "x" else "v"
        sm_html = (
            f"<div><b>Step Metrics ({lbl_out}):</b> Final = {sm['final_val']:.4f} {sm['unit']} | "
            f"Overshoot = {sm['overshoot_pct']:.1f}% | Settling (2%) = {ts_str}</div>"
        )
    elif inp_type == "Step" and cfg == "md":
        sm_html = "<div><b>Step Metrics (x):</b> Not defined for displacement x (grows unbounded)</div>"
    elif inp_type == "Step" and cfg == "ms" and k > 0:
        sm_html = "<div><b>Step Metrics (x):</b> Undamped oscillation (does not settle to a steady value)</div>"

    payload = {
        "config": cfg,
        "config_name": CONFIG_NAMES[cfg],
        "input_label": inp_desc["label"],
        "input_key_param": inp_desc["key_param"],
        "input_formula": inp_desc["formula"],
        "input_plot_tag": inp_desc["plot_tag"],
        "mass_band": mass_info["band"],
        "mass_summary": mass_info["summary"],
        "mass_plot_tag": mass_info["plot_tag"],
        "poles": poles_txt,
        "stability": meta["stability"],
        "stability_short": meta["stability_short"],
        "settling_time": ts_val,
        "step_final": step_final,
        "step_band_half": step_band_half,
        "step_os_pct": step_os_pct,
        "step_peak_t": step_peak_t,
        "step_peak_val": step_peak_val,
        "char_params": " | ".join(extra_txt) if extra_txt else "—",
        "max_dx": f"{float(np.max(dx_abs)):.2e}",
        "max_dv": f"{float(np.max(np.abs(v_ana - v_rk))):.2e}",
        "step_metrics_html": sm_html,
        "t": [round(float(v), 6) for v in t_arr],
        "x": [float(v) for v in x_ana],
        "v": [float(v) for v in v_ana],
        "a": [float(v) for v in der_ana["a"]],
        "fk": [float(v) for v in der_ana["fk"]],
        "fc": [float(v) for v in der_ana["fc"]],
        "f": [float(v) for v in der_ana["f"]],
        "x_rk": [float(v) for v in x_rk],
        "x_zi": [float(v) for v in x_zi],
        "x_zs": [float(v) for v in x_zs],
        "dx_abs": [float(v) for v in dx_abs],
        "cases": cases_payload,
    }

    components.html(build_interactive_stage(payload, is_light), height=810, scrolling=True)

    csv_data = np.column_stack(
        [
            t_arr,
            der_ana["f"],
            x_ana,
            v_ana,
            der_ana["a"],
            der_ana["fk"],
            der_ana["fc"],
            x_zi,
            x_zs,
            x_rk,
            v_rk,
            dx_abs,
        ]
    )
    header = "time_s,force_N,x_analytic_m,v_analytic_mps,a_analytic_mps2,fk_N,fc_N,x_zi_m,x_zs_m,x_rk45_m,v_rk45_mps,abs_dx_m"
    csv_bytes = ("\n".join([header] + [",".join(f"{val:.8g}" for val in row) for row in csv_data])).encode("utf-8")

    cfg_json_bytes = json.dumps(
        {
            "theme": st.session_state.theme,
            "config": cfg,
            "m": m,
            "k": k,
            "c": c,
            "params": params,
            "x0": x0,
            "v0": v0,
            "t_end": t_end,
            "dt": dt,
        },
        indent=2,
    ).encode("utf-8")

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download CSV Data",
        data=csv_bytes,
        file_name="simulation_results.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_csv_btn",
    )
    d2.download_button(
        "⬇️ Download Config JSON",
        data=cfg_json_bytes,
        file_name="sim_config.json",
        mime="application/json",
        use_container_width=True,
        key="dl_json_btn",
    )


if __name__ == "__main__":
    main()
