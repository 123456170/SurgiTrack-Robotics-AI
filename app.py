"""
SurgiTrack Robotics AI — Simulated Shared-Autonomy Safety Demo
================================================================
This is an illustrative, fully SYNTHETIC simulation of a shared-autonomy
safety-fusion concept for teleoperated surgical robotics. It does not
process any real video, sensor, or robot data, does not implement an
actual UKF / segmentation / kinematics pipeline, and is not validated,
certified, or intended for any clinical, pre-clinical, or hardware use.
It exists purely to visualize the *design philosophy*: the surgeon
always drives; the system only scales velocity and simulates haptic
warnings as instruments approach a critical-structure zone.
"""

import time
import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection

# ----------------------------------------------------------------------
# Page config + theme
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="SurgiTrack Robotics AI — Simulated Safety Console",
    page_icon="🩺",
    layout="wide",
)

BG = "#0B0F14"
PANEL = "#111826"
GRID = "#1D2733"
TEXT = "#DCE6F0"
MUTED = "#7186A0"
TEAL = "#2DD9C3"
TEAL_DIM = "#175A52"
AMBER = "#F5A623"
RED = "#FF5C5C"
VIOLET = "#8B7FE8"
TISSUE = "#3A4A5A"

CSS = f"""
<style>
.stApp {{
    background-color: {BG};
    color: {TEXT};
}}
[data-testid="stSidebar"] {{
    background-color: {PANEL};
    border-right: 1px solid {GRID};
}}
h1, h2, h3, h4 {{
    color: {TEXT} !important;
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    letter-spacing: 0.01em;
}}
.st-key-brand h1 {{
    font-size: 1.35rem;
    margin-bottom: 0;
}}
.eyebrow {{
    color: {TEAL};
    font-family: "IBM Plex Mono", "Courier New", monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.15rem;
}}
.sim-badge {{
    display: inline-block;
    background: rgba(245, 166, 35, 0.12);
    border: 1px solid {AMBER};
    color: {AMBER};
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    padding: 2px 8px;
    border-radius: 3px;
    margin-left: 8px;
}}
.metric-card {{
    background: {PANEL};
    border: 1px solid {GRID};
    border-radius: 6px;
    padding: 10px 14px;
}}
.metric-label {{
    color: {MUTED};
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}}
.metric-value {{
    font-family: "IBM Plex Mono", monospace;
    font-size: 1.55rem;
    color: {TEXT};
}}
.log-line {{
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.78rem;
    padding: 3px 0;
    border-bottom: 1px solid {GRID};
    color: {TEXT};
}}
.log-time {{
    color: {MUTED};
    margin-right: 8px;
}}
.log-crit {{ color: {RED}; }}
.log-warn {{ color: {AMBER}; }}
.log-ok {{ color: {TEAL}; }}
hr {{ border-color: {GRID}; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Simulation state
# ----------------------------------------------------------------------

@dataclass
class Instrument:
    name: str
    color: str
    pos: np.ndarray
    trail: deque = field(default_factory=lambda: deque(maxlen=60))
    t_phase: float = 0.0
    manual: bool = False


def new_instrument(name, color, start, manual=False):
    return Instrument(name=name, color=color, pos=np.array(start, dtype=float), manual=manual)


def init_state():
    st.session_state.tick = 0
    st.session_state.t0 = time.time()
    st.session_state.critical_zone = {"center": np.array([6.4, 2.0]), "radius": 1.05}
    st.session_state.instruments = [
        new_instrument("Instrument A", TEAL, [1.5, 3.2]),
        new_instrument("Instrument B", VIOLET, [2.0, 0.8], manual=True),
    ]
    # deformable tissue mesh: a ring of points around a base ellipse
    n_pts = 28
    ang = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    base = np.stack([4.6 + 2.6 * np.cos(ang), 2.0 + 1.3 * np.sin(ang)], axis=1)
    st.session_state.tissue_base = base
    st.session_state.tissue_pts = base.copy()
    st.session_state.tissue_vel = np.zeros_like(base)
    st.session_state.risk = 0.0
    st.session_state.risk_history = deque(maxlen=120)
    st.session_state.vel_scale = 1.0
    st.session_state.haptic_active = False
    st.session_state.log = deque(maxlen=200)
    st.session_state.last_state = "nominal"
    st.session_state.ukf_latency_ms = 8.0


if "tick" not in st.session_state:
    init_state()

# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="eyebrow">Console Controls</div>', unsafe_allow_html=True)
    st.markdown("### Manual Steering")
    st.caption("Steer Instrument B toward the critical zone to trigger the safety-fusion response live.")
    steer_x = st.slider("Instrument B — X position", 0.0, 10.0, 2.0, 0.05)
    steer_y = st.slider("Instrument B — Y position", 0.0, 4.5, 0.8, 0.05)

    st.divider()
    st.markdown("### Simulation")
    running = st.toggle("Run simulation", value=True)
    speed = st.select_slider("Speed", options=["Slow", "Normal", "Fast"], value="Normal")
    if st.button("Reset session", use_container_width=True):
        init_state()
        st.rerun()

    st.divider()
    st.markdown('<div class="eyebrow">Scope Notice</div>', unsafe_allow_html=True)
    st.caption(
        "All data on this screen is synthetically generated for illustration. "
        "No real video, sensor, or robot telemetry is used. Not a validated "
        "or certified medical device."
    )

SPEED_MAP = {"Slow": 0.35, "Normal": 0.7, "Fast": 1.2}
dt = SPEED_MAP[speed] * 0.12

# ----------------------------------------------------------------------
# Simulation step
# ----------------------------------------------------------------------

def step_simulation():
    st.session_state.tick += 1
    tick = st.session_state.tick
    instruments = st.session_state.instruments
    zone = st.session_state.critical_zone

    for inst in instruments:
        if inst.manual:
            target = np.array([steer_x, steer_y])
            inst.pos = inst.pos + (target - inst.pos) * 0.35
        else:
            inst.t_phase += dt * 0.9
            cx, cy = 3.2, 2.1
            inst.pos = np.array([
                cx + 2.1 * math.sin(inst.t_phase * 0.8) + 0.6 * math.sin(inst.t_phase * 2.3),
                cy + 1.1 * math.cos(inst.t_phase * 0.6) + 0.3 * math.cos(inst.t_phase * 1.7),
            ])
        inst.trail.append(inst.pos.copy())

    # --- tissue deformation: each mesh point relaxes toward base, but is
    # pushed away by nearby instrument tips (simple spring/repulsion model)
    base = st.session_state.tissue_base
    pts = st.session_state.tissue_pts
    vel = st.session_state.tissue_vel
    spring_k = 0.12
    damping = 0.72
    for inst in instruments:
        d = pts - inst.pos
        dist = np.linalg.norm(d, axis=1) + 1e-6
        influence = np.clip(1.4 - dist, 0, None)
        push = (d / dist[:, None]) * (influence[:, None] ** 2) * 0.9
        vel += push
    vel += (base - pts) * spring_k
    vel *= damping
    pts = pts + vel
    st.session_state.tissue_pts = pts
    st.session_state.tissue_vel = vel
    deform_mag = np.linalg.norm(pts - base, axis=1)

    # --- risk score: based on nearest instrument distance to critical zone
    dists = [np.linalg.norm(inst.pos - zone["center"]) for inst in instruments]
    min_dist = min(dists)
    closest_idx = int(np.argmin(dists))
    margin = min_dist - zone["radius"]
    if margin <= 0:
        risk = 1.0
    else:
        risk = float(np.clip(1.0 - margin / 2.2, 0.0, 1.0))
    # smooth risk a bit
    st.session_state.risk = 0.6 * st.session_state.risk + 0.4 * risk
    st.session_state.risk_history.append(st.session_state.risk)

    # --- velocity scaling + haptic signal (never moves the instrument itself)
    r = st.session_state.risk
    if r < 0.35:
        vel_scale = 1.0
        state = "nominal"
    elif r < 0.7:
        vel_scale = float(np.interp(r, [0.35, 0.7], [1.0, 0.45]))
        state = "caution"
    else:
        vel_scale = float(np.interp(r, [0.7, 1.0], [0.45, 0.12]))
        state = "critical"
    st.session_state.vel_scale = vel_scale
    st.session_state.haptic_active = r >= 0.55
    st.session_state.ukf_latency_ms = 6.5 + random.uniform(-1.2, 3.5) + (2.0 if state != "nominal" else 0)

    # --- event log on state transitions / threshold crossings
    prev = st.session_state.last_state
    if state != prev:
        elapsed = time.time() - st.session_state.t0
        ts = f"{int(elapsed // 60):02d}:{elapsed % 60:05.2f}"
        inst_name = instruments[closest_idx].name
        if state == "critical":
            msg = f"RISK THRESHOLD CROSSED — {inst_name} entered scaling envelope near critical zone (risk={r:.2f}, vel_scale={vel_scale:.2f})"
            level = "crit"
        elif state == "caution":
            if prev == "critical":
                msg = f"{inst_name} retreating from critical zone — risk de-escalating (risk={r:.2f})"
                level = "warn"
            else:
                msg = f"{inst_name} entering caution margin (risk={r:.2f}, vel_scale={vel_scale:.2f})"
                level = "warn"
        else:
            msg = f"{inst_name} clear of caution margin — full-speed teleoperation restored"
            level = "ok"
        st.session_state.log.appendleft((ts, level, msg))
        st.session_state.last_state = state

    return deform_mag


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------

def render_field(deform_mag):
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # subtle grid
    for gx in np.arange(0, 10.5, 0.5):
        ax.axvline(gx, color=GRID, lw=0.4, zorder=0)
    for gy in np.arange(0, 4.5, 0.5):
        ax.axhline(gy, color=GRID, lw=0.4, zorder=0)

    # tissue mesh, colored by local deformation (heatmap)
    pts = st.session_state.tissue_pts
    n = len(pts)
    closed = np.vstack([pts, pts[0]])
    dmag = np.concatenate([deform_mag, deform_mag[:1]])
    norm_d = np.clip(dmag / 0.9, 0, 1)
    segs = np.stack([closed[:-1], closed[1:]], axis=1)
    cmap = plt.get_cmap("inferno")
    colors = cmap(0.15 + 0.75 * ((norm_d[:-1] + norm_d[1:]) / 2))
    lc = LineCollection(segs, colors=colors, linewidths=3.2, zorder=3)
    ax.add_collection(lc)
    ax.fill(closed[:, 0], closed[:, 1], color=TISSUE, alpha=0.28, zorder=1)

    # critical structure zone
    zone = st.session_state.critical_zone
    risk = st.session_state.risk
    zone_color = RED if risk >= 0.7 else (AMBER if risk >= 0.35 else "#5A6B7D")
    circ = mpatches.Circle(zone["center"], zone["radius"], fill=False,
                            edgecolor=zone_color, linewidth=2.2, linestyle=(0, (5, 3)), zorder=4)
    ax.add_patch(circ)
    pulse_r = zone["radius"] * (1.0 + 0.15 * risk)
    circ2 = mpatches.Circle(zone["center"], pulse_r, fill=(risk >= 0.7),
                             facecolor=RED, alpha=0.15 if risk >= 0.7 else 0,
                             edgecolor="none", zorder=3)
    ax.add_patch(circ2)
    ax.text(zone["center"][0], zone["center"][1] + zone["radius"] + 0.22, "CRITICAL STRUCTURE\n(simulated vessel zone)",
            color=zone_color, fontsize=6.5, ha="center", family="monospace", zorder=5)

    # instruments + trails
    for inst in st.session_state.instruments:
        trail = np.array(inst.trail)
        if len(trail) > 1:
            alphas = np.linspace(0.05, 0.85, len(trail))
            for i in range(len(trail) - 1):
                ax.plot(trail[i:i+2, 0], trail[i:i+2, 1], color=inst.color,
                        alpha=float(alphas[i]), lw=1.6, zorder=5)
        ax.scatter(*inst.pos, s=90, color=inst.color, zorder=6, edgecolor=BG, linewidth=1.2)
        ax.scatter(*inst.pos, s=260, color=inst.color, zorder=5, alpha=0.18)
        ax.text(inst.pos[0] + 0.18, inst.pos[1] + 0.18, inst.name, color=inst.color,
                fontsize=7, family="monospace", zorder=6)

    plt.tight_layout(pad=0.4)
    return fig


def render_risk_gauge():
    r = st.session_state.risk
    fig, ax = plt.subplots(figsize=(3.6, 2.0), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.15, 1.15)
    ax.axis("off")

    theta = np.linspace(math.pi, 0, 100)
    for i in range(len(theta) - 1):
        frac = i / (len(theta) - 1)
        color = TEAL if frac < 0.35 else (AMBER if frac < 0.7 else RED)
        ax.plot([math.cos(theta[i]), math.cos(theta[i+1])],
                [math.sin(theta[i]), math.sin(theta[i+1])],
                color=color, lw=9, solid_capstyle="round", alpha=0.85)

    needle_theta = math.pi * (1 - r)
    ax.plot([0, 0.92 * math.cos(needle_theta)], [0, 0.92 * math.sin(needle_theta)],
            color=TEXT, lw=2.4, zorder=5)
    ax.scatter([0], [0], s=40, color=TEXT, zorder=6)
    ax.text(0, -0.05, f"RISK  {r:0.2f}", color=TEXT, fontsize=11, ha="center",
            family="monospace", zorder=6)
    plt.tight_layout(pad=0.2)
    return fig


def render_risk_history():
    hist = list(st.session_state.risk_history)
    fig, ax = plt.subplots(figsize=(3.6, 1.3), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.set_ylim(0, 1.05)
    if hist:
        x = np.arange(len(hist))
        ax.plot(x, hist, color=TEAL, lw=1.6)
        ax.fill_between(x, hist, 0, color=TEAL, alpha=0.12)
    ax.axhline(0.35, color=AMBER, lw=0.8, linestyle="--", alpha=0.6)
    ax.axhline(0.7, color=RED, lw=0.8, linestyle="--", alpha=0.6)
    ax.set_xticks([])
    ax.set_yticks([0, 0.35, 0.7, 1.0])
    ax.tick_params(colors=MUTED, labelsize=6)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    plt.tight_layout(pad=0.3)
    return fig


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
head_l, head_r = st.columns([3, 1])
with head_l:
    st.markdown('<div class="eyebrow">Shared-Autonomy Safety Console</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="st-key-brand"><h1>SurgiTrack Robotics AI'
        '<span class="sim-badge">SIMULATED DEMO — SYNTHETIC DATA</span></h1></div>',
        unsafe_allow_html=True,
    )
    st.caption("The surgeon remains in full teleoperative control at all times. This console only scales velocity and simulates haptic warnings as instruments near a critical structure — it never moves an instrument autonomously.")

# ----------------------------------------------------------------------
# Step + render loop
# ----------------------------------------------------------------------
if running:
    deform_mag = step_simulation()
else:
    zone = st.session_state.critical_zone
    dists = [np.linalg.norm(inst.pos - zone["center"]) for inst in st.session_state.instruments]
    deform_mag = np.linalg.norm(st.session_state.tissue_pts - st.session_state.tissue_base, axis=1)

col_field, col_side = st.columns([2.1, 1])

with col_field:
    st.pyplot(render_field(deform_mag), use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    vel_scale = st.session_state.vel_scale
    state = st.session_state.last_state
    state_color = {"nominal": TEAL, "caution": AMBER, "critical": RED}[state]
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Safety State</div>'
                     f'<div class="metric-value" style="color:{state_color}">{state.upper()}</div></div>',
                     unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Velocity Scale</div>'
                     f'<div class="metric-value">{vel_scale:0.2f}×</div></div>',
                     unsafe_allow_html=True)
    with m3:
        haptic = "ACTIVE" if st.session_state.haptic_active else "idle"
        hcolor = AMBER if st.session_state.haptic_active else MUTED
        st.markdown(f'<div class="metric-card"><div class="metric-label">Haptic Force-Limit</div>'
                     f'<div class="metric-value" style="color:{hcolor}">{haptic}</div></div>',
                     unsafe_allow_html=True)
    with m4:
        lat = st.session_state.ukf_latency_ms
        lcolor = TEAL if lat < 30 else RED
        st.markdown(f'<div class="metric-card"><div class="metric-label">UKF Latency (sim)</div>'
                     f'<div class="metric-value" style="color:{lcolor}">{lat:0.1f} ms</div></div>',
                     unsafe_allow_html=True)

with col_side:
    st.markdown('<div class="eyebrow">Proximity Risk</div>', unsafe_allow_html=True)
    st.pyplot(render_risk_gauge(), use_container_width=True)
    st.pyplot(render_risk_history(), use_container_width=True)

    st.markdown('<div class="eyebrow">Safety Event Log</div>', unsafe_allow_html=True)
    log_html = ""
    if st.session_state.log:
        for ts, level, msg in list(st.session_state.log)[:12]:
            cls = {"crit": "log-crit", "warn": "log-warn", "ok": "log-ok"}[level]
            log_html += f'<div class="log-line"><span class="log-time">{ts}</span><span class="{cls}">{msg}</span></div>'
    else:
        log_html = f'<div class="log-line" style="color:{MUTED}">No threshold crossings yet — steer Instrument B toward the critical zone.</div>'
    st.markdown(f'<div class="metric-card" style="max-height:260px; overflow-y:auto;">{log_html}</div>',
                unsafe_allow_html=True)

st.divider()
st.caption(
    "Scope: this demo renders a synthetic 2D surgical-field schematic with randomized instrument motion, "
    "a spring-mass tissue mesh, and a geometric risk score. It illustrates the shared-autonomy design "
    "philosophy — velocity scaling and simulated haptic feedback near a critical zone, with the operator "
    "always in control — and is not connected to any real imaging, tracking, or robotic hardware, and is "
    "not a validated or certified medical device."
)

# ----------------------------------------------------------------------
# Auto-refresh loop
# ----------------------------------------------------------------------
if running:
    time.sleep(0.09)
    st.rerun()