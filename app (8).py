import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & HIGH-CONTRAST ENGINEERING THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Deep Space Engineering Background */
.stApp {
    background: radial-gradient(circle at 72% 45%, #0D1F3C 0%, #050811 72%);
    color: #F8FAFC;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #090E1A;
    border-right: 1px solid #1E293B;
}

/* Fix Selectbox (Window Taper) & All Inputs - High Contrast */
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
    border: 1px solid #1E293B !important;
    border-top: 3px solid #00E5FF !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] > div {
    color: #00E5FF !important;
    font-size: 1.38rem !important;
    font-weight: 800 !important;
}

/* Labels & Typography */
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
    font-size: 1.02rem !important;
    box-shadow: 0 0 20px rgba(0, 229, 255, 0.35);
    transition: 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.65);
}

/* Workspace Navigation Radio Buttons */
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

/* Remove Default Chrome & Extra Padding */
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
    if N <= 1:
        return np.ones(1)
    if taper_type == "Taylor (Low SLL)":
        n = np.arange(N) - (N - 1) / 2.0
        w = 1.0 - 0.48 * (2.0 * n / (N - 1)) ** 2
        return w / np.max(w)
    elif taper_type == "Hamming":
        w = np.hamming(N)
        return w / np.max(w)
    elif taper_type == "Hanning":
        w = np.hanning(N)
        w = np.maximum(w, 0.12)
        return w / np.max(w)
    return np.ones(N)

def synthesize_3d_array(Nx, Ny, d_lambda, theta0_deg, phi0_deg, taper_type):
    """Computes exact 3D far-field radiation pattern, numerical directivity, HPBW, and SLL."""
    n_theta = 91
    n_phi = 144
    theta = np.linspace(0, np.pi / 2, n_theta)
    phi = np.linspace(0, 2 * np.pi, n_phi)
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

    # Active microstrip element pattern (accounts for realistic scan roll-off)
    elem_pattern = np.cos(THETA) ** 0.75
    U = (np.abs(AF_x * AF_y) * elem_pattern) ** 2

    U_max = np.max(U) if np.max(U) > 0 else 1.0
    U_norm = U / U_max

    # Exact Numerical Integration over Upper Hemisphere: D0 = 4*pi*U_max / Prad
    d_theta = theta[1] - theta[0]
    d_phi = phi[1] - phi[0]
    integrand = U_norm * np.sin(THETA)
    prad_norm = np.sum(integrand) * d_theta * d_phi
    directivity_linear = (2 * np.pi) / max(prad_norm, 1e-6)
    directivity_dbi = 10 * np.log10(max(directivity_linear, 1.0))

    # Volumetric dB surface mapping (-32 dB dynamic range)
    pat_db = 10 * np.log10(np.maximum(U_norm, 10 ** (-3.2)))
    r_vis = np.maximum((pat_db + 32.0) / 32.0, 0.03)

    X = r_vis * np.sin(THETA) * np.cos(PHI)
    Y = r_vis * np.sin(THETA) * np.sin(PHI)
    Z = r_vis * np.cos(THETA)

    gain_dbi = directivity_dbi + pat_db

    # Principal Plane Cut for Exact HPBW & Peak SLL Extraction
    cut_angles = np.linspace(-90, 90, 1801)
    cut_rad = np.deg2rad(cut_angles)
    af_cut = np.zeros_like(cut_rad, dtype=complex)
    N_eff = max(Nx, Ny)
    w_eff = get_taper_weights(N_eff, taper_type)
    for m in range(N_eff):
        af_cut += w_eff[m] * np.exp(1j * 2 * np.pi * m * d_lambda * (np.sin(cut_rad) - np.sin(theta0)))
    u_cut = (np.abs(af_cut) * (np.cos(cut_rad) ** 0.75)) ** 2
    u_cut_db = 10 * np.log10(np.maximum(u_cut / np.max(u_cut), 1e-6))

    # HPBW (-3 dB width)
    above_3db = cut_angles[u_cut_db >= -3.0]
    hpbw_deg = round(float(np.max(above_3db) - np.min(above_3db)), 1) if len(above_3db) > 1 else 1.0

    # Peak Sidelobe Level (local maxima outside main beam)
    peaks = []
    for idx in range(1, len(u_cut_db) - 1):
        if u_cut_db[idx] > u_cut_db[idx - 1] and u_cut_db[idx] > u_cut_db[idx + 1]:
            if abs(cut_angles[idx] - theta0_deg) > max(hpbw_deg * 0.85, 4.0):
                peaks.append(u_cut_db[idx])
    peak_sll_db = round(float(max(peaks)), 1) if len(peaks) > 0 else -40.0

    # Grating Lobe Condition: d/lambda < 1 / (1 + |sin(theta0)|)
    d_max_safe = 1.0 / (1.0 + abs(np.sin(theta0)))
    grating_status = "SAFE" if d_lambda <= d_max_safe else "ALERT"

    return X, Y, Z, gain_dbi, directivity_dbi, hpbw_deg, peak_sll_db, grating_status

# ---------------------------------------------------------
# 3. LANDING PAGE (LARGE 3D RADAR DISH + LEO SATELLITE)
# ---------------------------------------------------------
if not st.session_state.started:
    col1, col2 = st.columns([0.85, 1.45], vertical_alignment="center")

    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing:3px; margin-bottom:2px;'>RF & ANTENNA LAB</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:4.2rem; font-weight:900; line-height:1.05; margin:0 0 14px 0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.05rem; margin-bottom:26px;'>3D Phased Array, Radiation & Link Workstation</p>", unsafe_allow_html=True)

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

            // Ground Radar Coordinate Grid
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

            // Pedestal Base & Tower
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

            // Large Tilted Parabolic Reflector Dish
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

            // Focal Feed Horn & Struts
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

            // Propagating RF Wave Rings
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

            // Orbiting LEO Satellite
            const satX = 560 + Math.cos(satOrbit) * 18;
            const satY = 105 + Math.sin(satOrbit) * 12;

            ctx.setLineDash([5, 5]);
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
# 4. MAIN ENGINEERING WORKSPACE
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

    X, Y, Z, gain_dbi, dir_dbi, hpbw_deg, peak_sll_db, grating_status = synthesize_3d_array(
        Nx, Ny, d_lambda, theta0, phi0, taper
    )

    # =====================================================
    # TAB 1: 3D FAR-FIELD & ARRAY EXCITATION
    # =====================================================
    if mode == "3D Far-Field":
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
                        len=0.78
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
            st.markdown("#### Array Excitation & Metrics")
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
                zmin=0,
                zmax=360,
                colorbar=dict(
                    title=dict(text="Phase (°)", font=dict(color="#F8FAFC")),
                    tickfont=dict(color="#F8FAFC"),
                    len=0.82
                )
            ))
            fig_arr.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=250,
                margin=dict(l=30, r=10, t=10, b=30),
                xaxis=dict(title="Element X", color="#94A3B8", showgrid=False),
                yaxis=dict(title="Element Y", color="#94A3B8", showgrid=False)
            )
            st.plotly_chart(fig_arr, use_container_width=True)

            wavelength_mm = round(299.792 / freq_ghz, 2)
            aperture_cm = round((max(Nx - 1, 1) * d_lambda * wavelength_mm) / 10.0, 2)

            m1, m2 = st.columns(2)
            m1.metric("Directivity", f"{dir_dbi:.2f} dBi")
            m2.metric("HPBW (-3 dB)", f"{hpbw_deg}°")

            m3, m4 = st.columns(2)
            m3.metric("Peak SLL", f"{peak_sll_db} dB")
            m4.metric("Grating Lobe", grating_status)

            m5, m6 = st.columns(2)
            m5.metric("Wavelength λ", f"{wavelength_mm} mm")
            m6.metric("Aperture Span", f"{aperture_cm} cm")

    # =====================================================
    # TAB 2: 2D RECTANGULAR & POLAR RADIATION CUTS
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

        u_az = (np.abs(af_az) * (np.cos(rad) ** 0.75)) ** 2
        u_el = (np.abs(af_el) * (np.cos(rad) ** 0.75)) ** 2

        db_az = 10 * np.log10(np.maximum(u_az / np.max(u_az), 1e-5))
        db_el = 10 * np.log10(np.maximum(u_el / np.max(u_el), 1e-5))

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Azimuth & Elevation Cuts (dB)")
            fig_cut = go.Figure()
            fig_cut.add_trace(go.Scatter(x=angles, y=db_az, name="Azimuth Cut", line=dict(color="#00E5FF", width=2.5)))
            fig_cut.add_trace(go.Scatter(x=angles, y=db_el, name="Elevation Cut", line=dict(color="#A855F7", width=2.2, dash="dash")))
            fig_cut.add_hline(y=-3.0, line_dash="dot", line_color="#94A3B8")
            fig_cut.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=480,
                xaxis=dict(title="Scan Angle θ (°)", range=[-90, 90], gridcolor="#1E293B", color="#F8FAFC"),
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
                fillcolor="rgba(0, 229, 255, 0.18)"
            ))
            fig_pol.update_layout(
                paper_bgcolor="#0B1120",
                height=480,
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
    # TAB 3: SPECTRUM, WATERFALL & FRIIS LINK BUDGET
    # =====================================================
    elif mode == "Spectrum & Link":
        c1, c2 = st.columns([1.0, 1.8])

        with c1:
            st.markdown("#### Link Parameters")
            tx_power = st.slider("Tx Power (dBm)", 0, 50, 30)
            rx_gain = st.slider("Rx Gain (dBi)", 0, 45, 20)
            dist_km = st.slider("Distance (km)", 0.2, 50.0, 3.5, 0.1)
            bw_mhz = st.slider("Bandwidth (MHz)", 10, 400, 100, 10)

            tx_gain = round(dir_dbi, 2)
            fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            pr_dbm = tx_power + tx_gain + rx_gain - fspl
            noise_floor_dbm = -174.0 + 10 * np.log10(bw_mhz * 1e6) + 5.0
            snr_db = pr_dbm - noise_floor_dbm

            m_a, m_b = st.columns(2)
            m_a.metric("Tx Array Gain", f"{tx_gain:.2f} dBi")
            m_b.metric("FSPL Loss", f"{fspl:.2f} dB")

            m_c, m_d = st.columns(2)
            m_c.metric("Rx Power", f"{pr_dbm:.2f} dBm")
            m_d.metric("Link SNR", f"{snr_db:.1f} dB")

        with c2:
            st.markdown("#### RF Spectrum & Waterfall")
            span_ghz = (bw_mhz * 2.5) / 1000.0
            f_span = np.linspace(freq_ghz - span_ghz, freq_ghz + span_ghz, 400)
            rng = np.random.default_rng(42)

            psd_floor = noise_floor_dbm - 10 * np.log10(400)
            noise = psd_floor + rng.normal(0, 1.8, size=400)
            bw_ghz = bw_mhz / 1000.0
            in_band = np.abs(f_span - freq_ghz) <= (bw_ghz / 2.0)
            carrier_psd = (pr_dbm - 10 * np.log10(max(np.sum(in_band), 1)))
            signal_envelope = np.where(in_band, carrier_psd - psd_floor, 0.0)
            psd = noise + np.maximum(signal_envelope, 0.0)

            fig_spec = go.Figure()
            fig_spec.add_trace(go.Scatter(x=f_span, y=psd, mode="lines", line=dict(color="#00E5FF", width=2)))
            fig_spec.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=240,
                xaxis=dict(title="Frequency (GHz)", gridcolor="#1E293B", color="#F8FAFC"),
                yaxis=dict(title="PSD (dBm/bin)", gridcolor="#1E293B", color="#F8FAFC"),
                margin=dict(l=45, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_spec, use_container_width=True)

            wf_data = np.array([psd + rng.normal(0, 2.2, size=400) for _ in range(35)])
            fig_wf = go.Figure(data=go.Heatmap(
                z=wf_data,
                x=f_span,
                colorscale="Jet",
                showscale=False
            ))
            fig_wf.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#060911",
                height=225,
                xaxis=dict(title="Waterfall Time-Frequency (GHz)", color="#94A3B8"),
                yaxis=dict(title="Time", color="#94A3B8", showticklabels=False),
                margin=dict(l=45, r=20, t=10, b=35)
            )
            st.plotly_chart(fig_wf, use_container_width=True)
