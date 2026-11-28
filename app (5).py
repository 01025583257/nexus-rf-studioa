import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="NEXUS RF Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Deep Cosmic RF Background with Multi-Layered Glow */
.stApp {
    background:
        radial-gradient(circle at 80% 30%, rgba(0, 229, 255, 0.14) 0%, transparent 45%),
        radial-gradient(circle at 20% 75%, rgba(139, 92, 246, 0.16) 0%, transparent 50%),
        linear-gradient(135deg, #04070D 0%, #091122 50%, #050811 100%);
    color: #F8FAFC;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1rem !important;
    max-width: 96% !important;
}
[data-testid="stSidebar"] {
    background-color: #070C18;
    border-right: 1px solid #1E293B;
}

/* Clean, Crisp Input Boxes (No White Backgrounds) */
div[data-testid="stNumberInput"] input,
div[data-baseweb="select"] > div {
    background-color: #0F172A !important;
    color: #00E5FF !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}
div[data-testid="stNumberInput"] button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: none !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid #1E293B !important;
    border-top: 2px solid #00E5FF !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] > div {
    color: #F8FAFC !important;
    font-size: 1.4rem !important;
    font-weight: 800 !important;
}

/* Simple, Sharp Navigation Buttons */
.stButton > button {
    width: 100%;
    background-color: #0F172A !important;
    color: #E2E8F0 !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
    padding: 0.65rem 1rem !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: #00E5FF !important;
    color: #00E5FF !important;
    background-color: #131F38 !important;
}

/* Hero Launch Button */
div.launch-btn > div > button {
    width: auto !important;
    min-width: 220px;
    background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 50%, #8B5CF6 100%) !important;
    color: #030712 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.85rem 2.6rem !important;
    font-size: 1.1rem !important;
    font-weight: 900 !important;
    letter-spacing: 1px;
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.45);
}
div.launch-btn > div > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 45px rgba(0, 229, 255, 0.75);
}

label, .stMarkdown p, h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "3D Far-Field"

# ---------------------------------------------------------
# PHYSICS ENGINE
# ---------------------------------------------------------
def compute_3d_pattern(Nx, Ny, d_lam, theta0_deg, phi0_deg, window_type="Uniform"):
    theta = np.linspace(0, np.pi, 85)
    phi = np.linspace(0, 2 * np.pi, 110)
    THETA, PHI = np.meshgrid(theta, phi)

    t0 = np.deg2rad(theta0_deg)
    p0 = np.deg2rad(phi0_deg)

    kx = 2 * np.pi * d_lam * (np.sin(THETA) * np.cos(PHI) - np.sin(t0) * np.cos(p0))
    ky = 2 * np.pi * d_lam * (np.sin(THETA) * np.sin(PHI) - np.sin(t0) * np.sin(p0))

    if window_type == "Hamming":
        wx = np.hamming(Nx)
        wy = np.hamming(Ny)
    elif window_type == "Taylor":
        wx = np.kaiser(Nx, 2.5)
        wy = np.kaiser(Ny, 2.5)
    else:
        wx = np.ones(Nx)
        wy = np.ones(Ny)

    af_x = np.zeros_like(THETA, dtype=complex)
    for m in range(Nx):
        af_x += wx[m] * np.exp(1j * m * kx)

    af_y = np.zeros_like(THETA, dtype=complex)
    for n in range(Ny):
        af_y += wy[n] * np.exp(1j * n * ky)

    AF = np.abs(af_x * af_y)
    AF_norm = AF / (np.max(AF) + 1e-12)
    AF_db = 20 * np.log10(np.maximum(AF_norm, 1e-3))

    r_plot = np.maximum(AF_norm, 0.04)
    X = r_plot * np.sin(THETA) * np.cos(PHI)
    Y = r_plot * np.sin(THETA) * np.sin(PHI)
    Z = r_plot * np.cos(THETA)

    return X, Y, Z, AF_db, wx, wy

# =========================================================
# 1. STUNNING HERO LANDING SCREEN
# =========================================================
if not st.session_state.started:
    c_left, c_right = st.columns([0.9, 1.4], vertical_alignment="center")

    with c_left:
        st.markdown("<p style='color:#00E5FF; font-weight:800; letter-spacing:4px; font-size:0.85rem; margin-bottom:6px;'>PHASED ARRAY & RF WORKSTATION</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:4.6rem; font-weight:900; line-height:1.0; margin:0 0 18px 0;'>NEXUS <span style='background: linear-gradient(90deg, #00E5FF, #3B82F6, #A855F7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.15rem; margin-bottom:32px;'>3D Beamforming • Radiation Synthesis • Link Analysis</p>", unsafe_allow_html=True)

        st.markdown('<div class="launch-btn">', unsafe_allow_html=True)
        if st.button("OPEN STUDIO  ➔"):
            st.session_state.started = True
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    with c_right:
        hero_html = """
        <!DOCTYPE html>
        <html>
        <body style="margin:0; padding:0; background:transparent; overflow:hidden; display:flex; justify-content:center; align-items:center;">
        <canvas id="c" width="760" height="620" style="width:100%; max-width:760px; height:auto; cursor:grab;"></canvas>
        <script>
        const canvas = document.getElementById('c');
        const ctx = canvas.getContext('2d');
        let angle = 0.55;
        let tilt = 0.44;
        let pulse = 0;
        let dragging = false;
        let lx = 0, ly = 0;

        // Floating ambient RF particles
        const particles = Array.from({length: 45}, () => ({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            r: Math.random() * 1.8 + 0.5,
            vx: (Math.random() - 0.5) * 0.35,
            vy: (Math.random() - 0.5) * 0.35,
            c: Math.random() > 0.5 ? 'rgba(0,229,255,0.45)' : 'rgba(168,85,247,0.45)'
        }));

        canvas.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
        window.addEventListener('mouseup', () => dragging = false);
        window.addEventListener('mousemove', e => {
            if (!dragging) return;
            angle += (e.clientX - lx) * 0.01;
            tilt = Math.max(0.15, Math.min(1.15, tilt + (e.clientY - ly) * 0.008));
            lx = e.clientX; ly = e.clientY;
        });

        function proj(x, y, z, rY, rX) {
            let x1 = x * Math.cos(rY) - z * Math.sin(rY);
            let z1 = x * Math.sin(rY) + z * Math.cos(rY);
            let y2 = y * Math.cos(rX) - z1 * Math.sin(rX);
            let z2 = y * Math.sin(rX) + z1 * Math.cos(rX);
            const fov = 620;
            const s = fov / (fov + z2 + 340);
            return { x: canvas.width/2 + x1*s, y: canvas.height/2 + 80 - y2*s, s: s };
        }

        function jetColor(t, alpha) {
            t = Math.max(0, Math.min(1, t));
            const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 3))));
            const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 2))));
            const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 1))));
            return `rgba(${r},${g},${b},${alpha})`;
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (!dragging) angle += 0.012;
            pulse += 0.04;

            // Ambient particle field
            particles.forEach(p => {
                p.x = (p.x + p.vx + canvas.width) % canvas.width;
                p.y = (p.y + p.vy + canvas.height) % canvas.height;
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                ctx.fillStyle = p.c;
                ctx.fill();
            });

            // Central energy aura
            const aura = ctx.createRadialGradient(canvas.width/2, canvas.height/2 + 10, 15, canvas.width/2, canvas.height/2 + 10, 290);
            aura.addColorStop(0, 'rgba(0, 229, 255, 0.22)');
            aura.addColorStop(0.45, 'rgba(59, 130, 246, 0.12)');
            aura.addColorStop(0.75, 'rgba(139, 92, 246, 0.06)');
            aura.addColorStop(1, 'rgba(0, 0, 0, 0)');
            ctx.fillStyle = aura;
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            // Outer Orbital Radar Ring
            ctx.beginPath();
            for (let s = 0; s <= 72; s++) {
                const u = (s / 72) * Math.PI * 2;
                const pt = proj(245 * Math.cos(u), 0, 245 * Math.sin(u), angle * 0.5, tilt);
                if (s === 0) ctx.moveTo(pt.x, pt.y);
                else ctx.lineTo(pt.x, pt.y);
            }
            ctx.strokeStyle = 'rgba(0, 229, 255, 0.22)';
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 6]);
            ctx.stroke();
            ctx.setLineDash([]);

            // Metallic Ground Plane Chassis
            const sz = 175;
            const c = [
                proj(-sz, 0, -sz, angle, tilt),
                proj(sz, 0, -sz, angle, tilt),
                proj(sz, 0, sz, angle, tilt),
                proj(-sz, 0, sz, angle, tilt)
            ];
            ctx.beginPath();
            ctx.moveTo(c.x, c.y);
            for (let i = 1; i < 4; i++) ctx.lineTo(c[i].x, c[i].y);
            ctx.closePath();
            ctx.fillStyle = 'rgba(10, 17, 34, 0.92)';
            ctx.fill();
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = '#00E5FF';
            ctx.stroke();

            // 8x8 AESA Phased Array Elements
            const N = 8;
            const step = (sz * 1.7) / (N - 1);
            const start = -sz * 0.85;
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    const ex = start + i * step;
                    const ez = start + j * step;
                    const pBase = proj(ex, 0, ez, angle, tilt);
                    const pTop = proj(ex, 26, ez, angle, tilt);

                    ctx.beginPath();
                    ctx.moveTo(pBase.x, pBase.y);
                    ctx.lineTo(pTop.x, pTop.y);
                    ctx.strokeStyle = '#F59E0B';
                    ctx.lineWidth = 1.8;
                    ctx.stroke();

                    const ps = 8.5;
                    const q1 = proj(ex-ps, 26, ez-ps, angle, tilt);
                    const q2 = proj(ex+ps, 26, ez-ps, angle, tilt);
                    const q3 = proj(ex+ps, 26, ez+ps, angle, tilt);
                    const q4 = proj(ex-ps, 26, ez+ps, angle, tilt);
                    ctx.beginPath();
                    ctx.moveTo(q1.x, q1.y); ctx.lineTo(q2.x, q2.y);
                    ctx.lineTo(q3.x, q3.y); ctx.lineTo(q4.x, q4.y);
                    ctx.closePath();
                    ctx.fillStyle = 'rgba(0, 229, 255, 0.35)';
                    ctx.fill();
                    ctx.strokeStyle = '#38BDF8';
                    ctx.lineWidth = 1.1;
                    ctx.stroke();
                }
            }

            // 3D Far-Field Main Beam + Sidelobes (Jet Spectral Mesh)
            const rings = 22;
            const segs = 36;
            const maxH = 290;
            for (let r = 1; r <= rings; r++) {
                const v = (r / rings) * (Math.PI * 0.48);
                const lobeGain = Math.pow(Math.cos(v), 2.8) + 0.24 * Math.abs(Math.sin(4.2 * v)) * Math.cos(v);
                const rad = lobeGain * Math.sin(v) * 250;
                const y = 26 + lobeGain * Math.cos(v) * maxH;

                ctx.beginPath();
                for (let s = 0; s <= segs; s++) {
                    const u = (s / segs) * Math.PI * 2;
                    const pt = proj(rad * Math.cos(u), y, rad * Math.sin(u), angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = jetColor(lobeGain, 0.78);
                ctx.lineWidth = 1.7;
                ctx.stroke();
            }

            // Expanding RF Wavefront Pulses
            for (let w = 0; w < 3; w++) {
                const prog = ((pulse + w * 2.1) % 6.3) / 6.3;
                const wy = 40 + prog * 285;
                const wr = 20 + prog * 135;
                ctx.beginPath();
                for (let s = 0; s <= 48; s++) {
                    const u = (s / 48) * Math.PI * 2;
                    const pt = proj(wr * Math.cos(u), wy, wr * Math.sin(u), angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = `rgba(0, 229, 255, ${(1 - prog) * 0.75})`;
                ctx.lineWidth = 2.2;
                ctx.stroke();
            }

            requestAnimationFrame(draw);
        }
        draw();
        </script>
        </body>
        </html>
        """
        components.html(hero_html, height=620)

# =========================================================
# 2. MAIN WORKSTATION
# =========================================================
else:
    with st.sidebar:
        st.markdown("<h2 style='color:#00E5FF; margin:0;'>NEXUS RF</h2>", unsafe_allow_html=True)
        st.divider()

        # Simple, Clear Button Navigation
        if st.button("3D Far-Field"):
            st.session_state.active_tab = "3D Far-Field"
        if st.button("2D & Polar"):
            st.session_state.active_tab = "2D & Polar"
        if st.button("Spectrum & Link"):
            st.session_state.active_tab = "Spectrum & Link"

        st.divider()
        freq_ghz = st.number_input("Frequency (GHz)", 0.5, 100.0, 28.0, 0.5)
        col_nx, col_ny = st.columns(2)
        with col_nx:
            Nx = st.number_input("Nx", 2, 16, 8, 1)
        with col_ny:
            Ny = st.number_input("Ny", 2, 16, 8, 1)

        d_lam = st.slider("Spacing (d / λ)", 0.25, 1.0, 0.50, 0.05)
        theta0 = st.slider("Elevation θ₀ (°)", -60, 60, 15, 1)
        phi0 = st.slider("Azimuth φ₀ (°)", 0, 360, 45, 5)
        window_type = st.selectbox("Window", ["Uniform", "Taylor", "Hamming"])

        st.divider()
        if st.button("Home"):
            st.session_state.started = False
            st.rerun()

    X, Y, Z, AF_db, wx, wy = compute_3d_pattern(Nx, Ny, d_lam, theta0, phi0, window_type)
    total_el = Nx * Ny
    directivity = 10 * np.log10(total_el * (2 * d_lam)) + 4.6
    hpbw = round(50.8 / (max(Nx, Ny) * d_lam * max(0.3, np.cos(np.deg2rad(theta0)))), 1)
    sll = -13.3 if window_type == "Uniform" else (-26.5 if window_type == "Taylor" else -38.0)

    # ---------------------------------------------------------
    # TAB 1: 3D FAR-FIELD & ARRAY GEOMETRY
    # ---------------------------------------------------------
    if st.session_state.active_tab == "3D Far-Field":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Directivity", f"{directivity:.2f} dBi")
        m2.metric("Elements", f"{Nx} × {Ny} ({total_el})")
        m3.metric("Beamwidth (HPBW)", f"{hpbw}°")
        m4.metric("Sidelobe (SLL)", f"{sll} dB")

        col_3d, col_arr = st.columns([1.65, 1.0])

        with col_3d:
            fig_3d = go.Figure(data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=AF_db + directivity,
                    cmin=directivity - 30,
                    cmax=directivity,
                    colorscale="Jet",
                    colorbar=dict(
                        title=dict(text="dBi", font=dict(color="#F8FAFC")),
                        tickfont=dict(color="#F8FAFC"),
                        len=0.75
                    )
                )
            ])
            fig_3d.update_layout(
                paper_bgcolor="#091122",
                height=520,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title="X", range=[-1.1, 1.1], gridcolor="#1E293B", backgroundcolor="#04070D", color="#94A3B8"),
                    yaxis=dict(title="Y", range=[-1.1, 1.1], gridcolor="#1E293B", backgroundcolor="#04070D", color="#94A3B8"),
                    zaxis=dict(title="Z", range=[-0.3, 1.1], gridcolor="#1E293B", backgroundcolor="#04070D", color="#94A3B8"),
                    aspectmode="cube",
                    camera=dict(eye=dict(x=1.55, y=1.55, z=1.15))
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with col_arr:
            gx, gy = np.meshgrid(np.arange(Nx) * d_lam, np.arange(Ny) * d_lam)
            phases = (np.rad2deg(
                2 * np.pi * gx * np.sin(np.deg2rad(theta0)) * np.cos(np.deg2rad(phi0)) +
                2 * np.pi * gy * np.sin(np.deg2rad(theta0)) * np.sin(np.deg2rad(phi0))
            )) % 360

            fig_geom = go.Figure(data=[
                go.Scatter3d(
                    x=gx.flatten(),
                    y=gy.flatten(),
                    z=np.zeros(total_el),
                    mode="markers",
                    marker=dict(
                        size=11,
                        symbol="square",
                        color=phases.flatten(),
                        colorscale="Jet",
                        colorbar=dict(
                            title=dict(text="Phase (°)", font=dict(color="#F8FAFC")),
                            tickfont=dict(color="#F8FAFC"),
                            len=0.7
                        ),
                        line=dict(color="#F8FAFC", width=1)
                    )
                )
            ])
            fig_geom.update_layout(
                paper_bgcolor="#091122",
                height=520,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title="x/λ", gridcolor="#1E293B", backgroundcolor="#04070D", color="#94A3B8"),
                    yaxis=dict(title="y/λ", gridcolor="#1E293B", backgroundcolor="#04070D", color="#94A3B8"),
                    zaxis=dict(visible=False, range=[-0.2, 0.2]),
                    camera=dict(eye=dict(x=1.2, y=1.2, z=1.4))
                )
            )
            st.plotly_chart(fig_geom, use_container_width=True)

    # ---------------------------------------------------------
    # TAB 2: 2D & POLAR CUTS
    # ---------------------------------------------------------
    elif st.session_state.active_tab == "2D & Polar":
        angles = np.linspace(-90, 90, 720)
        rad = np.deg2rad(angles)
        psi = 2 * np.pi * d_lam * (np.sin(rad) - np.sin(np.deg2rad(theta0)))

        af_1d = np.zeros_like(rad, dtype=complex)
        for m in range(Nx):
            af_1d += wx[m] * np.exp(1j * m * psi)
        gain_db = 20 * np.log10(np.maximum(np.abs(af_1d) / np.max(np.abs(af_1d)), 1e-3)) + directivity

        c1, c2 = st.columns([1.3, 1.0])
        with c1:
            fig_cut = go.Figure()
            fig_cut.add_trace(go.Scatter(
                x=angles, y=gain_db,
                mode="lines",
                line=dict(color="#00E5FF", width=2.8),
                fill="tozeroy",
                fillcolor="rgba(0, 229, 255, 0.12)"
            ))
            fig_cut.update_layout(
                title="Elevation Pattern Cut (dBi)",
                paper_bgcolor="#091122",
                plot_bgcolor="#04070D",
                height=480,
                xaxis=dict(title="Angle θ (°)", range=[-90, 90], gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Gain (dBi)", range=[directivity - 40, directivity + 2], gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=40, r=20, t=45, b=40)
            )
            st.plotly_chart(fig_cut, use_container_width=True)

        with c2:
            fig_polar = go.Figure(go.Scatterpolar(
                r=np.maximum(gain_db - (directivity - 35), 0),
                theta=angles,
                mode="lines",
                line=dict(color="#A855F7", width=2.8),
                fill="toself",
                fillcolor="rgba(168, 85, 247, 0.18)"
            ))
            fig_polar.update_layout(
                title="Polar Pattern",
                paper_bgcolor="#091122",
                height=480,
                polar=dict(
                    bgcolor="#04070D",
                    radialaxis=dict(visible=True, gridcolor="#1E293B", color="#94A3B8"),
                    angularaxis=dict(gridcolor="#1E293B", color="#F8FAFC", direction="clockwise", rotation=90)
                ),
                margin=dict(l=30, r=30, t=45, b=30)
            )
            st.plotly_chart(fig_polar, use_container_width=True)

    # ---------------------------------------------------------
    # TAB 3: SPECTRUM & LINK BUDGET
    # ---------------------------------------------------------
    elif st.session_state.active_tab == "Spectrum & Link":
        p1, p2, p3 = st.columns(3)
        with p1:
            tx_power = st.slider("Tx Power (dBm)", 0, 50, 30)
        with p2:
            rx_gain = st.slider("Rx Gain (dBi)", 0, 40, 18)
        with p3:
            dist_km = st.slider("Distance (km)", 0.1, 30.0, 2.0, 0.1)

        fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
        pr = tx_power + directivity + rx_gain - fspl

        k1, k2, k3 = st.columns(3)
        k1.metric("Path Loss (FSPL)", f"{fspl:.2f} dB")
        k2.metric("Received Power", f"{pr:.2f} dBm")
        k3.metric("Link Status", "LOCKED" if pr > -85 else "WEAK")

        col_spec, col_dial = st.columns([1.6, 1.0])
        with col_spec:
            freqs = np.linspace(freq_ghz - 0.5, freq_ghz + 0.5, 400)
            noise = np.random.normal(-102, 2.0, size=400)
            signal = pr * np.exp(-((freqs - freq_ghz) / 0.045) ** 2)
            psd = np.maximum(noise, signal + noise + 95)

            fig_spec = go.Figure()
            fig_spec.add_trace(go.Scatter(x=freqs, y=psd, mode="lines", line=dict(color="#00E5FF", width=2.2)))
            fig_spec.update_layout(
                title="RF Spectrum (PSD)",
                paper_bgcolor="#091122",
                plot_bgcolor="#04070D",
                height=390,
                xaxis=dict(title="Frequency (GHz)", gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Power (dBm)", range=[-115, 20], gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=40, r=20, t=45, b=40)
            )
            st.plotly_chart(fig_spec, use_container_width=True)

        with col_dial:
            fig_dial = go.Figure(go.Scatterpolar(
                r=[0, 1],
                theta=[0, phi0],
                mode="lines+markers",
                line=dict(color="#00E5FF", width=4),
                marker=dict(size=12, color="#EF4444")
            ))
            fig_dial.update_layout(
                title=f"Azimuth Steering ({phi0}°)",
                paper_bgcolor="#091122",
                height=390,
                polar=dict(
                    bgcolor="#04070D",
                    radialaxis=dict(visible=False, range=[0, 1]),
                    angularaxis=dict(direction="clockwise", rotation=90, gridcolor="#1E293B", color="#F8FAFC")
                ),
                margin=dict(l=30, r=30, t=45, b=30)
            )
            st.plotly_chart(fig_dial, use_container_width=True)
