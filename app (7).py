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

/* Fix All White Boxes, Number Inputs, and Selectboxes (Window Taper) */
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
    padding: 0.65rem 2.2rem !important;
    font-size: 1.05rem !important;
    box-shadow: 0 0 20px rgba(0, 229, 255, 0.35);
    transition: 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.65);
}

/* Radio Navigation Buttons */
.stRadio > div {
    gap: 8px;
}
.stRadio > div > label {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 10px 14px;
    width: 100%;
    cursor: pointer;
}
.stRadio > div > label:hover {
    border-color: #00E5FF;
}

.block-container {
    padding-top: 1.5rem !important;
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
# 2. PHYSICS & ARRAY FACTOR ENGINE
# ---------------------------------------------------------
def get_taper_weights(N, taper_type):
    if taper_type == "Uniform":
        return np.ones(N)
    elif taper_type == "Hamming":
        return np.hamming(N)
    elif taper_type == "Hanning":
        return np.hanning(N)
    elif taper_type == "Taylor (Low SLL)":
        n = np.arange(N) - (N - 1) / 2.0
        return 1.0 - 0.45 * (2.0 * n / max(N - 1, 1)) ** 2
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

    elem_factor = np.cos(THETA) ** 0.6
    AF_total = np.abs(AF_x * AF_y) * elem_factor

    AF_max = np.max(AF_total) if np.max(AF_total) > 0 else 1.0
    AF_norm = AF_total / AF_max

    AF_db = 20 * np.log10(np.maximum(AF_norm, 1e-3))
    r_visual = np.maximum((AF_db + 35) / 35.0, 0.05)

    X = r_visual * np.sin(THETA) * np.cos(PHI)
    Y = r_visual * np.sin(THETA) * np.sin(PHI)
    Z = r_visual * np.cos(THETA)

    directivity_dbi = 10 * np.log10(Nx * Ny * (2 * d_lambda) * (np.sum(wx)/Nx) * (np.sum(wy)/Ny)) + 5.0
    gain_dbi = directivity_dbi + AF_db

    return X, Y, Z, gain_dbi, directivity_dbi

# ---------------------------------------------------------
# 3. LANDING PAGE (LARGE 3D PARABOLIC DISH + LEO SATELLITE)
# ---------------------------------------------------------
if not st.session_state.started:
    col1, col2 = st.columns([0.85, 1.45], vertical_alignment="center")

    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing:3px; margin-bottom:2px;'>RF & ANTENNA LAB</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:4.2rem; font-weight:900; line-height:1.05; margin:0 0 14px 0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.05rem; margin-bottom:26px;'>3D Beamforming, Radiation Pattern & Link Analysis</p>", unsafe_allow_html=True)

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
            ["3D Far-Field", "2D & Polar", "Spectrum & Link"],
            label_visibility="collapsed"
        )

        st.divider()

        freq_ghz = st.number_input("Frequency (GHz)", min_value=0.5, max_value=100.0, value=28.0, step=0.5)
        Nx = st.slider("Nx Elements", 2, 16, 8)
        Ny = st.slider("Ny Elements", 2, 16, 8)
        d_lambda = st.slider("Spacing (d / λ)", 0.25, 1.0, 0.50, 0.05)
        theta0 = st.slider("Elevation θ₀ (°)", -60, 60, 15, 1)
        phi0 = st.slider("Azimuth φ₀ (°)", 0, 360, 45, 5)
        taper = st.selectbox("Window Taper", ["Uniform", "Taylor (Low SLL)", "Hamming", "Hanning"])

    # =====================================================
    # TAB 1: 3D FAR-FIELD & ARRAY GEOMETRY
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
            sll_val = "-13.3 dB" if taper == "Uniform" else ("-26.5 dB" if taper == "Taylor (Low SLL)" else "-31.5 dB")

            m1, m2 = st.columns(2)
            m1.metric("Directivity", f"{dir_dbi:.2f} dBi")
            m2.metric("HPBW", f"{hpbw}°")

            m3, m4 = st.columns(2)
            m3.metric("Sidelobe (SLL)", sll_val)
            m4.metric("Wavelength λ", f"{wavelength_mm} mm")

    # =====================================================
    # TAB 2: 2D RECTANGULAR & POLAR CUTS
    # =====================================================
    elif mode == "2D & Polar":
        angles = np.linspace(-90, 90, 721)
        rad = np.deg2rad(angles)
        rad0 = np.deg2rad(theta0)

        w_az = get_taper_weights(Nx, taper)
        w_el = get_taper_weights(Ny, taper)

        af_az = np.zeros_like(rad, dtype=complex)
        for m in range(Nx):
            af_az += w_az[m] * np.exp(1j * 2 * np.pi * m * d_lambda * (np.sin(rad) - np.sin(rad0)))

        af_el = np.zeros_like(rad, dtype=complex)
        for n in range(Ny):
            af_el += w_el[n] * np.exp(1j * 2 * np.pi * n * d_lambda * (np.sin(rad) - np.sin(rad0)))

        db_az = 20 * np.log10(np.maximum(np.abs(af_az) / np.max(np.abs(af_az)), 1e-4))
        db_el = 20 * np.log10(np.maximum(np.abs(af_el) / np.max(np.abs(af_el)), 1e-4))

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Azimuth & Elevation Cuts (dB)")
            fig_cut = go.Figure()
            fig_cut.add_trace(go.Scatter(x=angles, y=db_az, name="Azimuth Cut", line=dict(color="#00E5FF", width=2.5)))
            fig_cut.add_trace(go.Scatter(x=angles, y=db_el, name="Elevation Cut", line=dict(color="#A855F7", width=2.2, dash="dash")))
            fig_cut.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=470,
                xaxis=dict(title="Angle θ (°)", range=[-90, 90], gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Normalized Gain (dB)", range=[-50, 2], gridcolor="#1E293B", color="#F8FAFC"),
                legend=dict(font=dict(color="#F8FAFC"), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=40, r=20, t=20, b=40)
            )
            st.plotly_chart(fig_cut, use_container_width=True)

        with col_b:
            st.markdown("#### Polar Radiation Pattern")
            fig_pol = go.Figure()
            fig_pol.add_trace(go.Scatterpolar(
                r=np.maximum(db_az + 45, 0),
                theta=angles,
                mode="lines",
                line=dict(color="#00E5FF", width=2.5),
                fill="toself",
                fillcolor="rgba(0, 229, 255, 0.18)",
                name="Azimuth"
            ))
            fig_pol.update_layout(
                paper_bgcolor="#0B1120",
                height=470,
                polar=dict(
                    bgcolor="#060911",
                    radialaxis=dict(range=[0, 45], tickvals=[15, 30, 45], ticktext=["-30dB", "-15dB", "0dB"], gridcolor="#1E293B", color="#94A3B8"),
                    angularaxis=dict(gridcolor="#1E293B", color="#F8FAFC", direction="clockwise")
                ),
                showlegend=False,
                margin=dict(l=30, r=30, t=30, b=30)
            )
            st.plotly_chart(fig_pol, use_container_width=True)

    # =====================================================
    # TAB 3: SPECTRUM, WATERFALL & LINK BUDGET
    # =====================================================
    elif mode == "Spectrum & Link":
        c1, c2 = st.columns([1.0, 1.8])

        with c1:
            st.markdown("#### Link Parameters")
            tx_power = st.slider("Tx Power (dBm)", 0, 50, 30)
            rx_gain = st.slider("Rx Gain (dBi)", 0, 45, 20)
            dist_km = st.slider("Distance (km)", 0.2, 50.0, 3.5, 0.1)

            tx_gain = round(10 * np.log10(Nx * Ny * 2 * d_lambda) + 5.0, 2)
            fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            pr_dbm = tx_power + tx_gain + rx_gain - fspl

            st.metric("Tx Array Gain", f"{tx_gain:.2f} dBi")
            st.metric("Path Loss (FSPL)", f"{fspl:.2f} dB")
            st.metric("Received Power", f"{pr_dbm:.2f} dBm")

        with c2:
            st.markdown("#### RF Spectrum & Waterfall")
            f_span = np.linspace(freq_ghz - 0.5, freq_ghz + 0.5, 400)
            rng = np.random.default_rng(42)
            noise = -105 + rng.normal(0, 2.2, size=400)
            carrier = (pr_dbm + 105) * np.exp(-((f_span - freq_ghz) / 0.035) ** 2)
            psd = noise + carrier

            fig_spec = go.Figure()
            fig_spec.add_trace(go.Scatter(x=f_span, y=psd, mode="lines", line=dict(color="#00E5FF", width=2)))
            fig_spec.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=230,
                xaxis=dict(title="Frequency (GHz)", gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="Power (dBm)", range=[-115, max(10, pr_dbm + 15)], gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=40, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_spec, use_container_width=True)

            wf_data = np.array([psd + rng.normal(0, 2.5, size=400) for _ in range(35)])
            fig_wf = go.Figure(data=go.Heatmap(
                z=wf_data,
                x=f_span,
                colorscale="Jet",
                showscale=False
            ))
            fig_wf.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=220,
                xaxis=dict(title="Waterfall Time-Frequency", color="#94A3B8"),
                yaxis=dict(title="Time", color="#94A3B8", showticklabels=False),
                margin=dict(l=40, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_wf, use_container_width=True)
