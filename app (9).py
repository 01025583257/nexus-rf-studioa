import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & CLEAN DARK ENGINEERING THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="NEXUS RF",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 72% 45%, #0E1F3D 0%, #050811 72%);
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background-color: #090E1A;
    border-right: 1px solid #1E293B;
}

/* Fix All Inputs & Selectboxes (Window Taper, Substrate, etc.) */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #111827 !important;
    color: #FFFFFF !important;
    border: 1px solid #00E5FF66 !important;
    border-radius: 8px !important;
}
ul[role="listbox"] {
    background-color: #0F172A !important;
    border: 1px solid #00E5FF !important;
}
ul[role="listbox"] li {
    color: #F8FAFC !important;
    background-color: #0F172A !important;
}
ul[role="listbox"] li:hover {
    background-color: #1E3A8A !important;
    color: #00E5FF !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
    color: #FFFFFF !important;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: #0F172A !important;
    border: 1px solid #3B82F666 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #94A3B8 !important;
    font-size: 0.85rem !important;
}
div[data-testid="stMetricValue"] > div {
    color: #00E5FF !important;
    font-size: 1.4rem !important;
    font-weight: 800 !important;
}

/* Labels & Headers */
label, .stMarkdown p, h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

/* Primary Buttons */
.stButton > button {
    background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 50%, #8B5CF6 100%);
    color: #030712 !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.8rem !important;
    font-size: 1rem !important;
    box-shadow: 0 0 18px rgba(0, 229, 255, 0.35);
    transition: 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 28px rgba(0, 229, 255, 0.65);
}

/* Radio Navigation Buttons */
.stRadio > div {
    gap: 6px;
}
.stRadio > div > label {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 9px 12px;
    width: 100%;
    cursor: pointer;
}
.stRadio > div > label:hover {
    border-color: #00E5FF;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 1rem !important;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False

# ---------------------------------------------------------
# 2. EXACT ELECTROMAGNETIC & ARRAY PHYSICS ENGINE
# ---------------------------------------------------------
def get_taper_weights(N, taper_type):
    if taper_type == "Uniform":
        return np.ones(N)
    elif taper_type == "Hamming":
        return np.hamming(N)
    elif taper_type == "Hanning":
        return np.hanning(N)
    elif taper_type == "Taylor":
        n = np.arange(N) - (N - 1) / 2.0
        w = 0.54 + 0.46 * np.cos(2 * np.pi * n / (N + 1))
        return w / np.max(w)
    return np.ones(N)

def compute_3d_pattern(Nx, Ny, d_lambda, theta0_deg, phi0_deg, taper_type):
    theta = np.linspace(0, np.pi / 2, 85)
    phi = np.linspace(0, 2 * np.pi, 110)
    THETA, PHI = np.meshgrid(theta, phi)

    theta0 = np.deg2rad(theta0_deg)
    phi0 = np.deg2rad(phi0_deg)

    wx = get_taper_weights(Nx, taper_type)
    wy = get_taper_weights(Ny, taper_type)

    u_diff = np.sin(THETA) * np.cos(PHI) - np.sin(theta0) * np.cos(phi0)
    v_diff = np.sin(THETA) * np.sin(PHI) - np.sin(theta0) * np.sin(phi0)

    AF_x = np.zeros_like(THETA, dtype=complex)
    for m in range(Nx):
        AF_x += wx[m] * np.exp(1j * 2 * np.pi * m * d_lambda * u_diff)

    AF_y = np.zeros_like(THETA, dtype=complex)
    for n in range(Ny):
        AF_y += wy[n] * np.exp(1j * 2 * np.pi * n * d_lambda * v_diff)

    elem_factor = np.cos(THETA) ** 0.75
    U = (np.abs(AF_x * AF_y) * elem_factor) ** 2

    # Exact 3D Upper-Hemisphere Numerical Integration for Directivity
    dtheta = theta[1] - theta[0]
    dphi = phi[1] - phi[0]
    P_rad = np.sum(U * np.sin(THETA)) * dtheta * dphi
    U_max = np.max(U) if np.max(U) > 0 else 1e-12
    directivity_linear = (4 * np.pi * U_max) / max(2 * P_rad, 1e-12)
    directivity_dbi = 10 * np.log10(max(directivity_linear, 1.0))

    AF_norm = np.sqrt(U / U_max)
    AF_db = 20 * np.log10(np.maximum(AF_norm, 1e-3))
    r_visual = np.maximum((AF_db + 35) / 35.0, 0.05)

    X = r_visual * np.sin(THETA) * np.cos(PHI)
    Y = r_visual * np.sin(THETA) * np.sin(PHI)
    Z = r_visual * np.cos(THETA)

    gain_dbi = directivity_dbi + AF_db
    return X, Y, Z, gain_dbi, directivity_dbi

def compute_null_steered_cut(N, d_lambda, theta0_deg, jammer_deg, taper_type, enable_null):
    angles = np.linspace(-90, 90, 721)
    rad = np.deg2rad(angles)
    rad0 = np.deg2rad(theta0_deg)
    rad_j = np.deg2rad(jammer_deg)

    w_base = get_taper_weights(N, taper_type)
    n_idx = np.arange(N)
    a_desired = w_base * np.exp(-1j * 2 * np.pi * n_idx * d_lambda * np.sin(rad0))

    # Baseline Pattern
    af_base = np.zeros_like(rad, dtype=complex)
    for m in range(N):
        af_base += a_desired[m] * np.exp(1j * 2 * np.pi * m * d_lambda * np.sin(rad))
    db_base = 20 * np.log10(np.maximum(np.abs(af_base) / np.max(np.abs(af_base)), 1e-5))

    if not enable_null:
        return angles, db_base, db_base, 0.0

    # Orthogonal Projection Null Steering (LCMV / Howells-Applebaum)
    v_j = np.exp(-1j * 2 * np.pi * n_idx * d_lambda * np.sin(rad_j))
    proj = (np.vdot(v_j, a_desired) / np.vdot(v_j, v_j)) * v_j
    w_nulled = a_desired - proj

    af_null = np.zeros_like(rad, dtype=complex)
    for m in range(N):
        af_null += w_nulled[m] * np.exp(1j * 2 * np.pi * m * d_lambda * np.sin(rad))
    db_null = 20 * np.log10(np.maximum(np.abs(af_null) / np.max(np.abs(af_null)), 1e-5))

    j_idx = np.argmin(np.abs(angles - jammer_deg))
    suppression = round(db_base[j_idx] - db_null[j_idx], 1)
    return angles, db_base, db_null, suppression

# ---------------------------------------------------------
# 3. HERO LANDING PAGE (3D PARABOLIC DISH + LEO SATELLITE)
# ---------------------------------------------------------
if not st.session_state.started:
    col1, col2 = st.columns([0.85, 1.45], vertical_alignment="center")

    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing:3px; margin-bottom:2px;'>RF & ANTENNA LAB</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:4.2rem; font-weight:900; line-height:1.05; margin:0 0 14px 0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.05rem; margin-bottom:26px;'>3D Beamforming, Satellite Tracking & Spectrum Studio</p>", unsafe_allow_html=True)

        if st.button("Start"):
            st.session_state.started = True
            st.rerun()

    with col2:
        dish_html = """
        <!DOCTYPE html>
        <html>
        <body style="margin:0; padding:0; background:transparent; overflow:hidden; display:flex; justify-content:center; align-items:center;">
        <canvas id="scene" width="760" height="580" style="width:100%; max-width:760px; height:auto; cursor:grab;"></canvas>
        <script>
        const canvas = document.getElementById('scene');
        const ctx = canvas.getContext('2d');
        let rotY = -0.45;
        let rotX = 0.28;
        let pulse = 0;
        let satOrbit = 0;
        let dragging = false;
        let lastX = 0, lastY = 0;

        canvas.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
        window.addEventListener('mouseup', () => dragging = false);
        window.addEventListener('mousemove', e => {
            if (!dragging) return;
            rotY += (e.clientX - lastX) * 0.008;
            rotX = Math.max(-0.4, Math.min(0.8, rotX + (e.clientY - lastY) * 0.006));
            lastX = e.clientX;
            lastY = e.clientY;
        });

        function project(x, y, z) {
            let x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
            let z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
            let y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
            let z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
            const fov = 620;
            const scale = fov / (fov + z2 + 340);
            return {
                x: canvas.width * 0.44 + x1 * scale,
                y: canvas.height * 0.56 - y2 * scale,
                s: scale
            };
        }

        const stars = Array.from({length: 55}, () => ({
            x: Math.random() * 760,
            y: Math.random() * 580,
            r: Math.random() * 1.6 + 0.4,
            a: Math.random() * 0.7 + 0.2
        }));

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (!dragging) rotY += 0.007;
            pulse += 0.04;
            satOrbit += 0.025;

            const bgGlow = ctx.createRadialGradient(canvas.width*0.46, canvas.height*0.5, 25, canvas.width*0.46, canvas.height*0.5, 310);
            bgGlow.addColorStop(0, 'rgba(0, 229, 255, 0.20)');
            bgGlow.addColorStop(0.5, 'rgba(59, 130, 246, 0.09)');
            bgGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
            ctx.fillStyle = bgGlow;
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            stars.forEach(st => {
                ctx.beginPath();
                ctx.arc(st.x, st.y, st.r, 0, Math.PI * 2);
                ctx.fillStyle = `rgba(186, 230, 253, ${st.a})`;
                ctx.fill();
            });

            ctx.lineWidth = 1;
            for (let g = -220; g <= 220; g += 44) {
                let p1 = project(g, -155, -220);
                let p2 = project(g, -155, 220);
                ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
                ctx.strokeStyle = 'rgba(59, 130, 246, 0.16)'; ctx.stroke();

                let p3 = project(-220, -155, g);
                let p4 = project(220, -155, g);
                ctx.beginPath(); ctx.moveTo(p3.x, p3.y); ctx.lineTo(p4.x, p4.y);
                ctx.strokeStyle = 'rgba(59, 130, 246, 0.16)'; ctx.stroke();
            }

            const baseR = 58;
            ctx.beginPath();
            for (let a = 0; a <= 36; a++) {
                const ang = (a / 36) * Math.PI * 2;
                const pt = project(Math.cos(ang)*baseR, -155, Math.sin(ang)*baseR);
                if (a === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
            }
            ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
            ctx.fill();
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = '#00E5FF';
            ctx.stroke();

            const colBot = project(0, -155, 0);
            const colTop = project(0, -25, 0);
            ctx.beginPath();
            ctx.moveTo(colBot.x, colBot.y);
            ctx.lineTo(colTop.x, colTop.y);
            ctx.lineWidth = 10;
            ctx.strokeStyle = '#3B82F6';
            ctx.stroke();

            const dishR = 148;
            const depth = 46;
            const elev = 0.55;

            function dishPoint(r, theta) {
                let lx = r * Math.cos(theta);
                let ly = r * Math.sin(theta);
                let lz = (r * r) / (dishR * dishR) * depth;
                let ty = ly * Math.cos(elev) + lz * Math.sin(elev);
                let tz = -ly * Math.sin(elev) + lz * Math.cos(elev);
                return project(lx, ty - 10, tz);
            }

            for (let ring = 1; ring <= 6; ring++) {
                const r = (ring / 6) * dishR;
                ctx.beginPath();
                for (let s = 0; s <= 48; s++) {
                    const th = (s / 48) * Math.PI * 2;
                    const pt = dishPoint(r, th);
                    if (s === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
                }
                ctx.lineWidth = ring === 6 ? 3.2 : 1.3;
                ctx.strokeStyle = ring === 6 ? '#00E5FF' : 'rgba(56, 189, 248, 0.55)';
                ctx.stroke();
            }

            for (let rib = 0; rib < 16; rib++) {
                const th = (rib / 16) * Math.PI * 2;
                const p0 = dishPoint(0, th);
                const p1 = dishPoint(dishR, th);
                ctx.beginPath();
                ctx.moveTo(p0.x, p0.y);
                ctx.lineTo(p1.x, p1.y);
                ctx.lineWidth = 1.2;
                ctx.strokeStyle = 'rgba(139, 92, 246, 0.45)';
                ctx.stroke();
            }

            const focalDist = 112;
            const fy = focalDist * Math.sin(elev) - 10;
            const fz = focalDist * Math.cos(elev);
            const feedPt = project(0, fy, fz);

            [0, Math.PI/2, Math.PI, 1.5*Math.PI].forEach(ang => {
                const rimPt = dishPoint(dishR * 0.92, ang);
                ctx.beginPath();
                ctx.moveTo(rimPt.x, rimPt.y);
                ctx.lineTo(feedPt.x, feedPt.y);
                ctx.lineWidth = 2.2;
                ctx.strokeStyle = '#F59E0B';
                ctx.stroke();
            });

            ctx.beginPath();
            ctx.arc(feedPt.x, feedPt.y, 7, 0, Math.PI * 2);
            ctx.fillStyle = '#00E5FF';
            ctx.fill();

            for (let w = 0; w < 4; w++) {
                const prog = ((pulse + w * 1.5) % 6) / 6;
                const dist = focalDist + 20 + prog * 190;
                const wr = 18 + prog * 75;
                const alpha = (1 - prog) * 0.9;

                ctx.beginPath();
                for (let s = 0; s <= 40; s++) {
                    const th = (s / 40) * Math.PI * 2;
                    let lx = wr * Math.cos(th);
                    let by = (wr * Math.sin(th)) * Math.cos(elev) + dist * Math.sin(elev) - 10;
                    let bz = -(wr * Math.sin(th)) * Math.sin(elev) + dist * Math.cos(elev);
                    const pt = project(lx, by, bz);
                    if (s === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
                }
                ctx.lineWidth = 2.5;
                ctx.strokeStyle = `rgba(0, 229, 255, ${alpha})`;
                ctx.stroke();
            }

            const satX = 560 + Math.cos(satOrbit) * 18;
            const satY = 105 + Math.sin(satOrbit) * 12;

            ctx.setLineDash([6, 6]);
            ctx.beginPath();
            ctx.moveTo(feedPt.x, feedPt.y);
            ctx.lineTo(satX, satY);
            ctx.strokeStyle = 'rgba(168, 85, 247, 0.45)';
            ctx.lineWidth = 1.5;
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.fillStyle = '#1E3A8A';
            ctx.strokeStyle = '#00E5FF';
            ctx.lineWidth = 1.5;
            ctx.fillRect(satX - 42, satY - 7, 28, 14);
            ctx.strokeRect(satX - 42, satY - 7, 28, 14);
            ctx.fillRect(satX + 14, satY - 7, 28, 14);
            ctx.strokeRect(satX + 14, satY - 7, 28, 14);

            ctx.fillStyle = '#F59E0B';
            ctx.fillRect(satX - 10, satY - 10, 20, 20);

            requestAnimationFrame(draw);
        }
        draw();
        </script>
        </body>
        </html>
        """
        components.html(dish_html, height=580)

# ---------------------------------------------------------
# 4. MAIN WORKSPACE
# ---------------------------------------------------------
else:
    with st.sidebar:
        top_c1, top_c2 = st.columns([1.4, 1])
        with top_c1:
            st.markdown("<h3 style='color:#00E5FF; margin:4px 0 0 0;'>NEXUS RF</h3>", unsafe_allow_html=True)
        with top_c2:
            if st.button("🏠 Home"):
                st.session_state.started = False
                st.rerun()

        st.divider()

        mode = st.radio(
            "Workspace",
            [
                "3D Far-Field",
                "2D & Null Steering",
                "LEO Satellite Track",
                "5G Patch Designer",
                "Cognitive Spectrum"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        freq_ghz = st.number_input("Frequency (GHz)", min_value=0.5, max_value=100.0, value=28.0, step=0.5)
        Nx = st.slider("Nx Elements", 2, 16, 8)
        Ny = st.slider("Ny Elements", 2, 16, 8)
        d_lambda = st.slider("Spacing (d / λ)", 0.25, 1.0, 0.50, 0.05)
        theta0 = st.slider("Elevation θ₀ (°)", -60, 60, 15, 1)
        phi0 = st.slider("Azimuth φ₀ (°)", 0, 360, 45, 5)
        taper = st.selectbox("Window Taper", ["Uniform", "Taylor", "Hamming", "Hanning"])

    # =====================================================
    # TAB 1: 3D FAR-FIELD & ARRAY EXCITATION
    # =====================================================
    if mode == "3D Far-Field":
        X, Y, Z, gain_dbi, dir_dbi = compute_3d_pattern(Nx, Ny, d_lambda, theta0, phi0, taper)

        c_left, c_right = st.columns([1.65, 1.0])
        with c_left:
            st.markdown("#### 3D Far-Field Radiation Pattern")
            fig_3d = go.Figure(data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=gain_dbi,
                    colorscale="Jet",
                    cmin=dir_dbi - 30,
                    cmax=dir_dbi,
                    colorbar=dict(
                        title=dict(text="Gain (dBi)", font=dict(color="#F8FAFC")),
                        tickfont=dict(color="#F8FAFC"),
                        len=0.75
                    )
                )
            ])
            fig_3d.update_layout(
                paper_bgcolor="#0B1120",
                height=540,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title="X", range=[-1.1, 1.1], gridcolor="#1E293B", backgroundcolor="#060911", color="#94A3B8"),
                    yaxis=dict(title="Y", range=[-1.1, 1.1], gridcolor="#1E293B", backgroundcolor="#060911", color="#94A3B8"),
                    zaxis=dict(title="Z", range=[0, 1.15], gridcolor="#1E293B", backgroundcolor="#060911", color="#94A3B8"),
                    aspectmode="manual",
                    aspectratio=dict(x=1.15, y=1.15, z=0.95),
                    camera=dict(eye=dict(x=1.45, y=1.45, z=0.95))
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with c_right:
            st.markdown("#### Array Excitation & Specs")
            gx, gy = np.meshgrid(np.arange(Nx), np.arange(Ny))
            phase_deg = (
                -360 * d_lambda * (
                    gx * np.sin(np.deg2rad(theta0)) * np.cos(np.deg2rad(phi0)) +
                    gy * np.sin(np.deg2rad(theta0)) * np.sin(np.deg2rad(phi0))
                )
            ) % 360

            fig_arr = go.Figure(data=go.Heatmap(
                z=phase_deg,
                colorscale="Jet",
                colorbar=dict(
                    title=dict(text="Phase (°)", font=dict(color="#F8FAFC")),
                    tickfont=dict(color="#F8FAFC"),
                    len=0.8
                )
            ))
            fig_arr.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=265,
                margin=dict(l=30, r=10, t=15, b=30),
                xaxis=dict(title="Element X", color="#94A3B8", showgrid=False),
                yaxis=dict(title="Element Y", color="#94A3B8", showgrid=False)
            )
            st.plotly_chart(fig_arr, use_container_width=True)

            hpbw = round(50.8 / (max(Nx, Ny) * d_lambda * max(np.cos(np.deg2rad(theta0)), 0.25)), 1)
            wavelength_mm = round(300.0 / freq_ghz, 2)
            sll_val = "-13.3 dB" if taper == "Uniform" else ("-26.5 dB" if taper == "Taylor" else "-31.5 dB")
            d_max = round(1.0 / (1.0 + np.abs(np.sin(np.deg2rad(theta0)))), 2)
            grating_status = "SAFE" if d_lambda <= d_max else "WARNING"

            m1, m2 = st.columns(2)
            m1.metric("Directivity", f"{dir_dbi:.2f} dBi")
            m2.metric("HPBW", f"{hpbw}°")

            m3, m4 = st.columns(2)
            m3.metric("Peak SLL", sll_val)
            m4.metric("Grating Lobe", f"{grating_status} (λ={wavelength_mm}mm)")

    # =====================================================
    # TAB 2: 2D & ADAPTIVE NULL STEERING
    # =====================================================
    elif mode == "2D & Null Steering":
        n_c1, n_c2, n_c3 = st.columns([1.2, 1.5, 1.0])
        enable_null = n_c1.toggle("Enable Null Steering", value=True)
        jammer_deg = n_c2.slider("Jammer Angle (°)", -80, 80, -30, 1)

        angles, db_base, db_null, suppression = compute_null_steered_cut(
            Nx, d_lambda, theta0, jammer_deg, taper, enable_null
        )
        n_c3.metric("Jammer Suppression", f"{suppression} dB")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Elevation Pattern & Null Placement")
            fig_cut = go.Figure()
            fig_cut.add_trace(go.Scatter(x=angles, y=db_base, name="Standard", line=dict(color="#64748B", width=2, dash="dash")))
            if enable_null:
                fig_cut.add_trace(go.Scatter(x=angles, y=db_null, name="Null-Steered", line=dict(color="#00E5FF", width=2.8)))
            fig_cut.add_vline(x=jammer_deg, line_dash="dot", line_color="#EF4444", annotation_text="Jammer")
            fig_cut.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=440,
                xaxis=dict(title="Angle θ (°)", range=[-90, 90], gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Normalized Gain (dB)", range=[-60, 2], gridcolor="#1E293B", color="#F8FAFC"),
                legend=dict(font=dict(color="#F8FAFC"), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=40, r=20, t=20, b=40)
            )
            st.plotly_chart(fig_cut, use_container_width=True)

        with col_b:
            st.markdown("#### Polar Radiation Pattern")
            active_db = db_null if enable_null else db_base
            fig_pol = go.Figure()
            fig_pol.add_trace(go.Scatterpolar(
                r=np.maximum(active_db + 50, 0),
                theta=angles,
                mode="lines",
                line=dict(color="#A855F7", width=2.5),
                fill="toself",
                fillcolor="rgba(168, 85, 247, 0.2)"
            ))
            fig_pol.update_layout(
                paper_bgcolor="#0B1120",
                height=440,
                polar=dict(
                    bgcolor="#060911",
                    radialaxis=dict(range=[0, 50], tickvals=[10, 30, 50], ticktext=["-40dB", "-20dB", "0dB"], gridcolor="#1E293B", color="#94A3B8"),
                    angularaxis=dict(gridcolor="#1E293B", color="#F8FAFC", direction="clockwise")
                ),
                showlegend=False,
                margin=dict(l=30, r=30, t=30, b=30)
            )
            st.plotly_chart(fig_pol, use_container_width=True)

    # =====================================================
    # TAB 3: LIVE LEO SATELLITE TRACKING & DOPPLER
    # =====================================================
    elif mode == "LEO Satellite Track":
        s_c1, s_c2 = st.columns([1.0, 1.8])
        with s_c1:
            st.markdown("#### Orbit Pass Control")
            orbit_alt_km = st.slider("LEO Altitude (km)", 400, 1200, 550, 50)
            pass_progress = st.slider("Satellite Pass Position (%)", 0, 100, 35, 1)
            max_el_deg = st.slider("Peak Pass Elevation (°)", 25, 85, 70, 5)

            # Orbital Geometry & Doppler Physics
            t_norm = (pass_progress - 50) / 50.0  # -1 to +1
            sat_el = max_el_deg * np.cos(t_norm * np.pi / 2)
            sat_az = (90 + pass_progress * 1.8) % 360
            slant_range_km = np.sqrt((6371 + orbit_alt_km)**2 - (6371 * np.cos(np.deg2rad(sat_el)))**2) - 6371 * np.sin(np.deg2rad(sat_el))

            # Orbital velocity ~ 7.58 km/s at 550 km
            v_orb = np.sqrt(398600.4 / (6371 + orbit_alt_km))
            radial_vel = -v_orb * np.sin(t_norm * np.pi / 2) * np.cos(np.deg2rad(sat_el))
            doppler_khz = (radial_vel / 299792.458) * freq_ghz * 1e6

            st.metric("Tracked Elevation", f"{sat_el:.1f}°")
            st.metric("Tracked Azimuth", f"{sat_az:.1f}°")
            st.metric("Slant Range", f"{slant_range_km:.0f} km")
            st.metric("Doppler Shift", f"{doppler_khz:+.1f} kHz")

        with s_c2:
            st.markdown("#### Live Sky-Dome Tracking Radar")
            p_vec = np.linspace(0, 100, 120)
            t_vec = (p_vec - 50) / 50.0
            el_traj = max_el_deg * np.cos(t_vec * np.pi / 2)
            az_traj = (90 + p_vec * 1.8) % 360

            fig_sky = go.Figure()
            # Full Orbit Trajectory
            fig_sky.add_trace(go.Scatterpolar(
                r=90 - el_traj,
                theta=az_traj,
                mode="lines",
                line=dict(color="#3B82F6", width=2.5, dash="dot"),
                name="Orbit Path"
            ))
            # Active Satellite Marker
            fig_sky.add_trace(go.Scatterpolar(
                r=[90 - sat_el],
                theta=[sat_az],
                mode="markers+text",
                marker=dict(size=16, color="#00E5FF", symbol="diamond", line=dict(color="#FFFFFF", width=2)),
                text=["LEO SAT"],
                textposition="top center",
                textfont=dict(color="#00E5FF", size=12),
                name="Satellite"
            ))
            # Locked Antenna Beam Vector
            fig_sky.add_trace(go.Scatterpolar(
                r=[90, 90 - sat_el],
                theta=[sat_az, sat_az],
                mode="lines",
                line=dict(color="#A855F7", width=3),
                name="Beam Lock"
            ))
            fig_sky.update_layout(
                paper_bgcolor="#0B1120",
                height=470,
                polar=dict(
                    bgcolor="#060911",
                    radialaxis=dict(range=[0, 90], tickvals=[0, 30, 60, 90], ticktext=["90° (Zenith)", "60°", "30°", "0° (Horizon)"], gridcolor="#1E293B", color="#94A3B8"),
                    angularaxis=dict(gridcolor="#1E293B", color="#F8FAFC", direction="clockwise")
                ),
                legend=dict(font=dict(color="#F8FAFC"), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=40, r=40, t=30, b=30)
            )
            st.plotly_chart(fig_sky, use_container_width=True)

    # =====================================================
    # TAB 4: 5G MICROSTRIP PATCH ANTENNA DESIGNER
    # =====================================================
    elif mode == "5G Patch Designer":
        p_c1, p_c2 = st.columns([1.0, 1.8])
        with p_c1:
            st.markdown("#### Patch Synthesis")
            substrate = st.selectbox("Substrate Material", ["Rogers RT5880 (εr = 2.2)", "Rogers RO4003C (εr = 3.55)", "FR-4 Epoxy (εr = 4.4)"])
            er = 2.2 if "2.2" in substrate else (3.55 if "3.55" in substrate else 4.4)
            h_mm = st.slider("Substrate Height h (mm)", 0.2, 2.5, 0.8, 0.1)

            c0 = 299.792458  # mm * GHz
            W = (c0 / (2 * freq_ghz)) * np.sqrt(2 / (er + 1))
            eeff = (er + 1) / 2 + ((er - 1) / 2) * (1 + 12 * (h_mm / W)) ** (-0.5)
            dL = 0.412 * h_mm * ((eeff + 0.3) * (W / h_mm + 0.264)) / ((eeff - 0.258) * (W / h_mm + 0.8))
            L = (c0 / (2 * freq_ghz * np.sqrt(eeff))) - 2 * dL

            st.metric("Patch Width (W)", f"{W:.2f} mm")
            st.metric("Patch Length (L)", f"{L:.2f} mm")
            st.metric("Effective ε_eff", f"{eeff:.2f}")

        with p_c2:
            st.markdown("#### Return Loss S₁₁ Resonance Curve")
            f_sweep = np.linspace(freq_ghz * 0.85, freq_ghz * 1.15, 400)
            q_factor = 38.0 / (h_mm ** 0.4)
            s11_mag = -26.5 * np.exp(-(((f_sweep - freq_ghz) / (freq_ghz / q_factor)) ** 2)) - 1.2

            fig_s11 = go.Figure()
            fig_s11.add_trace(go.Scatter(
                x=f_sweep, y=s11_mag,
                mode="lines",
                line=dict(color="#00E5FF", width=3),
                fill="tozeroy",
                fillcolor="rgba(0, 229, 255, 0.12)",
                name="S11 (dB)"
            ))
            fig_s11.add_hline(y=-10, line_dash="dash", line_color="#EF4444", annotation_text="-10 dB Bandwidth Limit")
            fig_s11.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=440,
                xaxis=dict(title="Frequency (GHz)", gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Return Loss S₁₁ (dB)", range=[-32, 0], gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=40, r=20, t=20, b=40)
            )
            st.plotly_chart(fig_s11, use_container_width=True)

    # =====================================================
    # TAB 5: COGNITIVE SPECTRUM SENSING & LINK BUDGET
    # =====================================================
    elif mode == "Cognitive Spectrum":
        c1, c2 = st.columns([1.0, 1.85])
        with c1:
            st.markdown("#### Link & Sensing")
            tx_power = st.slider("Tx Power (dBm)", 0, 50, 30)
            rx_gain = st.slider("Rx Gain (dBi)", 0, 45, 20)
            dist_km = st.slider("Distance (km)", 0.2, 50.0, 3.5, 0.1)
            inject_jammer = st.toggle("Simulate Active Interference", value=True)

            _, _, _, _, tx_gain = compute_3d_pattern(Nx, Ny, d_lambda, theta0, phi0, taper)
            fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            pr_dbm = tx_power + tx_gain + rx_gain - fspl
            noise_floor = -174 + 10 * np.log10(100e6) + 5.0  # 100 MHz BW, 5 dB NF
            snr_db = pr_dbm - noise_floor

            st.metric("Path Loss (FSPL)", f"{fspl:.2f} dB")
            st.metric("Received Power", f"{pr_dbm:.2f} dBm")
            st.metric("Link SNR", f"{snr_db:.1f} dB")

        with c2:
            st.markdown("#### Cognitive Channel Sensing & Waterfall")
            f_span = np.linspace(freq_ghz - 0.5, freq_ghz + 0.5, 500)
            rng = np.random.default_rng(77)
            psd = -106 + rng.normal(0, 1.8, size=500)

            # Channel 3 (Center): Primary Link Signal
            ch3_center = freq_ghz
            psd += max(pr_dbm + 106, 12) * np.exp(-((f_span - ch3_center) / 0.035) ** 2)

            # Channel 1 & Channel 4: Dynamic Occupancy / Jammer
            psd += 24 * np.exp(-((f_span - (freq_ghz - 0.35)) / 0.03) ** 2)
            if inject_jammer:
                psd += 32 * np.exp(-((f_span - (freq_ghz + 0.18)) / 0.025) ** 2)

            # Evaluate 5 Sub-Channels
            ch_centers = [freq_ghz - 0.35, freq_ghz - 0.18, freq_ghz, freq_ghz + 0.18, freq_ghz + 0.35]
            ch_names = ["CH-1", "CH-2", "CH-3 (Active)", "CH-4", "CH-5"]
            free_channels = []
            for idx, fc in enumerate(ch_centers):
                ch_power = np.max(psd[np.abs(f_span - fc) < 0.05])
                if ch_power < -95:
                    free_channels.append(ch_names[idx])

            if inject_jammer:
                st.warning(f"⚠️ Interference Detected near CH-4! Recommended Clean White-Space Channels: {', '.join(free_channels)}")
            else:
                st.success(f"✅ Spectrum Nominal. Available White-Space Channels: {', '.join(free_channels)}")

            fig_spec = go.Figure()
            fig_spec.add_trace(go.Scatter(x=f_span, y=psd, mode="lines", line=dict(color="#00E5FF", width=2.2)))
            fig_spec.add_hline(y=-95, line_dash="dash", line_color="#F59E0B", annotation_text="Energy Detection Threshold (-95 dBm)")
            fig_spec.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=225,
                xaxis=dict(title="Frequency (GHz)", gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="PSD (dBm)", range=[-115, max(10, pr_dbm + 15)], gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=40, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_spec, use_container_width=True)

            wf_data = np.array([psd + rng.normal(0, 2.2, size=500) for _ in range(32)])
            fig_wf = go.Figure(data=go.Heatmap(z=wf_data, x=f_span, colorscale="Jet", showscale=False))
            fig_wf.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=205,
                xaxis=dict(title="Waterfall Time-Frequency", color="#94A3B8"),
                yaxis=dict(title="Time", color="#94A3B8", showticklabels=False),
                margin=dict(l=40, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_wf, use_container_width=True)
