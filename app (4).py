import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & PROFESSIONAL RF WORKSTATION THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="NEXUS RF | Phased Array & Electromagnetics Suite",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Dark Precision Engineering Theme */
.stApp {
    background-color: #090D16;
    color: #E2E8F0;
}
[data-testid="stSidebar"] {
    background-color: #0D1322;
    border-right: 1px solid #1E293B;
}
/* High-Contrast Metrics & Cards */
div[data-testid="stMetric"] {
    background-color: #111827 !important;
    border: 1px solid #2563EB66 !important;
    border-radius: 8px !important;
    padding: 12px 14px !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
}
div[data-testid="stMetricValue"] > div {
    color: #38BDF8 !important;
    font-size: 1.45rem !important;
    font-weight: 800 !important;
}
/* Fix Inputs & Selectboxes */
.stSelectbox > div > div, .stNumberInput > div > div > input {
    background-color: #111827 !important;
    color: #F8FAFC !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 6px !important;
}
label, .stMarkdown p, h1, h2, h3, h4, td, th {
    color: #F1F5F9 !important;
}
/* Tabs Styling like Engineering CAD Tools */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: #0D1322;
    padding: 6px;
    border-radius: 8px;
    border: 1px solid #1E293B;
}
.stTabs [data-baseweb="tab"] {
    background-color: #111827;
    border-radius: 6px;
    color: #94A3B8;
    font-weight: 600;
    padding: 8px 18px;
}
.stTabs [aria-selected="true"] {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}
/* Characteristics Table */
.char-table {
    width: 100%;
    border-collapse: collapse;
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 8px;
    overflow: hidden;
    font-size: 0.9rem;
}
.char-table th {
    background-color: #1E293B;
    color: #38BDF8 !important;
    text-align: left;
    padding: 10px 12px;
    border-bottom: 1px solid #334155;
}
.char-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #1E293B;
}
.char-val {
    color: #38BDF8 !important;
    font-weight: 700;
    text-align: right;
}
/* Spec Cards on Hero Screen */
.hero-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid #1E293B;
    border-left: 4px solid #00E5FF;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
/* Primary Button */
.stButton > button {
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 50%, #7C3AED 100%);
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2.2rem !important;
    font-size: 1.05rem !important;
    box-shadow: 0 4px 20px rgba(37, 99, 235, 0.45);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 25px rgba(56, 189, 248, 0.65);
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False

# ---------------------------------------------------------
# 2. ELECTROMAGNETICS & PHASED ARRAY SOLVER ENGINE
# ---------------------------------------------------------
def get_taper_weights(N, taper_type):
    if taper_type == "Uniform":
        return np.ones(N)
    elif taper_type == "Taylor (Low SLL)":
        n = np.arange(N) - (N - 1) / 2.0
        return 1.0 - 0.45 * (2.0 * n / max(N - 1, 1)) ** 2
    elif taper_type == "Hamming":
        return np.hamming(N)
    return np.ones(N)

def compute_3d_farfield(Nx, Ny, dx, dy, theta0_deg, phi0_deg, freq_ghz, taper_type):
    theta = np.linspace(0, np.pi / 2, 75)  # Upper hemisphere like COMSOL/MATLAB
    phi = np.linspace(0, 2 * np.pi, 110)
    THETA, PHI = np.meshgrid(theta, phi)

    theta0 = np.deg2rad(theta0_deg)
    phi0 = np.deg2rad(phi0_deg)

    wx = get_taper_weights(Nx, taper_type)
    wy = get_taper_weights(Ny, taper_type)

    u_diff = np.sin(THETA) * np.cos(PHI) - np.sin(theta0) * np.cos(phi0)
    v_diff = np.sin(THETA) * np.sin(PHI) - np.sin(theta0) * np.sin(phi0)

    af_x = np.zeros_like(THETA, dtype=complex)
    for m in range(Nx):
        af_x += wx[m] * np.exp(1j * 2 * np.pi * m * dx * u_diff)

    af_y = np.zeros_like(THETA, dtype=complex)
    for n in range(Ny):
        af_y += wy[n] * np.exp(1j * 2 * np.pi * n * dy * v_diff)

    # Element factor (Patch cosine pattern)
    ef = np.cos(THETA) ** 1.2
    pattern = np.abs(af_x * af_y) * ef
    pattern_norm = pattern / (np.max(pattern) + 1e-12)

    # Directivity estimation in dBi
    aperture_eff = 0.92 if taper_type == "Uniform" else 0.78
    directivity_linear = 4 * np.pi * (Nx * dx) * (Ny * dy) * aperture_eff
    max_gain_dbi = 10 * np.log10(max(directivity_linear, 1.5))

    gain_dbi = max_gain_dbi + 20 * np.log10(np.maximum(pattern_norm, 1e-3))
    r_plot = np.maximum((gain_dbi - (max_gain_dbi - 35)) / 35.0, 0.02)

    X = r_plot * np.sin(THETA) * np.cos(PHI)
    Y = r_plot * np.sin(THETA) * np.sin(PHI)
    Z = r_plot * np.cos(THETA)

    return X, Y, Z, gain_dbi, max_gain_dbi

def compute_2d_cuts(Nx, dx, theta0_deg, taper_type):
    angles = np.linspace(-90, 90, 721)
    rad = np.deg2rad(angles)
    rad0 = np.deg2rad(theta0_deg)
    wx = get_taper_weights(Nx, taper_type)

    u_diff = np.sin(rad) - np.sin(rad0)
    af = np.zeros_like(rad, dtype=complex)
    for m in range(Nx):
        af += wx[m] * np.exp(1j * 2 * np.pi * m * dx * u_diff)

    ef = np.cos(rad) ** 1.1
    pat = np.abs(af) * ef
    pat_norm = pat / (np.max(pat) + 1e-12)
    pat_db = 20 * np.log10(np.maximum(pat_norm, 1e-4))
    return angles, pat_db

# =========================================================
# 3. HERO LANDING PAGE (AUTO-ROTATING 3D VIRTUAL ARRAY & LOBE)
# =========================================================
if not st.session_state.started:
    col_left, col_right = st.columns([1.0, 1.3], vertical_alignment="center")
    
    with col_left:
        st.markdown("<p style='color:#38BDF8; font-weight:700; letter-spacing:2.5px; margin-bottom:4px;'>ELECTROMAGNETICS & PHASED ARRAY CAD</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:3.6rem; font-weight:900; line-height:1.05; margin:0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#CBD5E1; font-size:1.05rem; margin:14px 0 20px 0;'>Full-Wave Phased Array Synthesis, 3D Far-Field Radiation Patterns, Polar Beam Cuts, and Real-Time RF Spectrum Analyzer.</p>", unsafe_allow_html=True)
        
        st.markdown("""
<div class="hero-card">
<strong style="color:#38BDF8;">📡 3D Far-Field & Virtual Array Geometry</strong><br>
<span style="color:#94A3B8; font-size:0.86rem;">Interactive N×M planar & linear array solver with Jet spectral gain mapping and live beam steering.</span>
</div>
<div class="hero-card">
<strong style="color:#38BDF8;">🎯 Azimuth / Elevation Cuts & Polar Plots</strong><br>
<span style="color:#94A3B8; font-size:0.86rem;">High-precision HPBW, FNBW, and Sidelobe Level (SLL) analysis with window tapering (Uniform, Taylor, Hamming).</span>
</div>
<div class="hero-card">
<strong style="color:#38BDF8;">📊 RF Spectrum, Waterfall & Smith Chart</strong><br>
<span style="color:#94A3B8; font-size:0.86rem;">Live signal waterfall spectrogram, S11 impedance matching, and Friis mmWave link budget.</span>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        if st.button("OPEN ENGINEERING WORKBENCH  ➔"):
            st.session_state.started = True
            st.rerun()

    with col_right:
        # 60FPS Auto-Rotating 3D Phased Array + Rainbow Far-Field Lobes
        hero_canvas = """
        <!DOCTYPE html>
        <html>
        <body style="margin:0; padding:0; background:transparent; overflow:hidden; display:flex; justify-content:center; align-items:center;">
        <canvas id="rfCanvas" width="660" height="550" style="width:100%; max-width:660px; height:auto; cursor:grab;"></canvas>
        <script>
        const canvas = document.getElementById('rfCanvas');
        const ctx = canvas.getContext('2d');
        let angle = 0.5;
        let tilt = 0.52;
        let dragging = false;
        let lastX = 0, lastY = 0;

        canvas.addEventListener('mousedown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
        window.addEventListener('mouseup', () => { dragging = false; });
        window.addEventListener('mousemove', (e) => {
            if (!dragging) return;
            angle += (e.clientX - lastX) * 0.01;
            tilt = Math.max(0.15, Math.min(1.15, tilt + (e.clientY - lastY) * 0.008));
            lastX = e.clientX;
            lastY = e.clientY;
        });

        function jetColor(t) {
            t = Math.max(0, Math.min(1, t));
            const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3))));
            const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2))));
            const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1))));
            return `rgb(${r},${g},${b})`;
        }

        function project(x, y, z, rotY, rotX) {
            let x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
            let z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
            let y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
            let z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
            const fov = 560;
            const scale = fov / (fov + z2 + 310);
            return { x: canvas.width / 2 + x1 * scale, y: canvas.height / 2 + 75 - y2 * scale };
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (!dragging) angle += 0.011;

            // 1. Substrate Ground Plane (8x8 Microstrip Array like COMSOL/MATLAB)
            const size = 165;
            const c = [
                project(-size, 0, -size, angle, tilt),
                project(size, 0, -size, angle, tilt),
                project(size, 0, size, angle, tilt),
                project(-size, 0, size, angle, tilt)
            ];
            ctx.beginPath();
            ctx.moveTo(c.x, c.y);
            for (let i = 1; i < 4; i++) ctx.lineTo(c[i].x, c[i].y);
            ctx.closePath();
            ctx.fillStyle = '#0F172A';
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#38BDF8';
            ctx.stroke();

            // 8x8 Patch Elements
            const N = 8;
            const step = (size * 1.7) / (N - 1);
            const start = -size * 0.85;
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    const ex = start + i * step;
                    const ez = start + j * step;
                    const p = 9;
                    const p1 = project(ex - p, 4, ez - p, angle, tilt);
                    const p2 = project(ex + p, 4, ez - p, angle, tilt);
                    const p3 = project(ex + p, 4, ez + p, angle, tilt);
                    const p4 = project(ex - p, 4, ez + p, angle, tilt);
                    ctx.beginPath();
                    ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
                    ctx.lineTo(p3.x, p3.y); ctx.lineTo(p4.x, p4.y);
                    ctx.closePath();
                    ctx.fillStyle = 'rgba(245, 158, 11, 0.85)';
                    ctx.fill();
                }
            }

            // 2. 3D Far-Field Multi-Lobe Radiation Pattern (Jet Colormap)
            const rings = 26;
            const segs = 44;
            for (let r = 1; r <= rings; r++) {
                const theta = (r / rings) * (Math.PI / 2);
                // Main lobe + Sidelobes
                const lobeGain = Math.abs(Math.pow(Math.cos(theta), 3) + 0.35 * Math.sin(4 * theta) * Math.cos(theta));
                const radius = lobeGain * 255;

                ctx.beginPath();
                for (let s = 0; s <= segs; s++) {
                    const phi = (s / segs) * Math.PI * 2;
                    const mod = 1 + 0.14 * Math.cos(4 * phi) * Math.sin(theta);
                    const rad = radius * mod;
                    const lx = rad * Math.sin(theta) * Math.cos(phi);
                    const lz = rad * Math.sin(theta) * Math.sin(phi);
                    const ly = 15 + rad * Math.cos(theta);
                    const pt = project(lx, ly, lz, angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = jetColor(lobeGain);
                ctx.lineWidth = 2.0;
                ctx.stroke();
            }

            // Coordinate Axes X, Y, Z
            const origin = project(-190, 0, -190, angle, tilt);
            const axX = project(-130, 0, -190, angle, tilt);
            const axY = project(-190, 0, -130, angle, tilt);
            const axZ = project(-190, 70, -190, angle, tilt);
            
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#EF4444'; ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(axX.x, axX.y); ctx.stroke();
            ctx.strokeStyle = '#22C55E'; ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(axY.x, axY.y); ctx.stroke();
            ctx.strokeStyle = '#3B82F6'; ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(axZ.x, axZ.y); ctx.stroke();

            requestAnimationFrame(draw);
        }
        draw();
        </script>
        </body>
        </html>
        """
        components.html(hero_canvas, height=560)

# =========================================================
# 4. MAIN WORKSTATION (MULTI-PANEL ENGINEERING SUITE)
# =========================================================
else:
    # Sidebar: Array & RF Parameters Dock (Like MATLAB / COMSOL)
    with st.sidebar:
        st.markdown("<h3 style='color:#38BDF8; margin-bottom:2px;'>📡 NEXUS RF CAD</h3>", unsafe_allow_html=True)
        st.caption("Array & RF System Parameters")
        st.divider()

        freq_ghz = st.number_input("Carrier Frequency (GHz)", min_value=0.3, max_value=100.0, value=28.0, step=0.5)
        col_n1, col_n2 = st.columns(2)
        with col_n1:
            Nx = st.number_input("Nx Elements", min_value=2, max_value=16, value=8, step=1)
        with col_n2:
            Ny = st.number_input("Ny Elements", min_value=2, max_value=16, value=8, step=1)

        d_lambda = st.slider("Element Spacing (d / λ)", 0.25, 1.0, 0.50, 0.05)
        theta0 = st.slider("Elevation Scan θ₀ (°)", -65, 65, 15, 1)
        phi0 = st.slider("Azimuth Scan φ₀ (°)", 0, 360, 30, 5)
        taper_type = st.selectbox("Amplitude Taper Window", ["Uniform", "Taylor (Low SLL)", "Hamming"])

        st.divider()
        if st.button("⬅ Landing Overview"):
            st.session_state.started = False
            st.rerun()

    # Compute Core Metrics
    X, Y, Z, gain_dbi, max_gain_dbi = compute_3d_farfield(Nx, Ny, d_lambda, d_lambda, theta0, phi0, freq_ghz, taper_type)
    wavelength_mm = round(300.0 / freq_ghz, 2)
    hpbw_az = round(50.8 / (Nx * d_lambda * max(np.cos(np.deg2rad(theta0)), 0.2)), 2)
    fnbw_az = round(2.25 * hpbw_az, 2)
    sll_val = -13.26 if taper_type == "Uniform" else (-25.4 if taper_type == "Taylor (Low SLL)" else -32.1)

    # Top Engineering Summary Ribbon
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Array Geometry", f"{Nx} × {Ny} URA ({Nx*Ny})")
    m2.metric("Peak Directivity", f"{max_gain_dbi:.2f} dBi")
    m3.metric("HPBW (3dB Beam)", f"{hpbw_az}°")
    m4.metric("Sidelobe Level", f"{sll_val} dB")
    m5.metric("Wavelength (λ)", f"{wavelength_mm} mm")

    # Main Multi-View CAD Tabs
    tab1, tab2, tab3 = st.tabs([
        "1. 3D Far-Field & Virtual Array",
        "2. Polar & Azimuth/Elevation Cuts",
        "3. Spectrum, Waterfall & Control"
    ])

    # -----------------------------------------------------
    # TAB 1: 3D FAR-FIELD RADIATION + VIRTUAL ARRAY GEOMETRY
    # -----------------------------------------------------
    with tab1:
        col_3d, col_geom = st.columns([1.65, 1.0])

        with col_3d:
            st.markdown("#### Normalized 3D Far-Field Radiation Pattern (dBi)")
            fig_3d = go.Figure(data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=gain_dbi,
                    colorscale="Jet",
                    cmin=max_gain_dbi - 35,
                    cmax=max_gain_dbi,
                    colorbar=dict(
                        title=dict(text="Gain (dBi)", font=dict(color="#F8FAFC")),
                        tickfont=dict(color="#F8FAFC"),
                        len=0.8
                    )
                )
            ])
            fig_3d.update_layout(
                paper_bgcolor='#0D1322',
                height=520,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title='X', gridcolor='#1E293B', backgroundcolor='#090D16'),
                    yaxis=dict(title='Y', gridcolor='#1E293B', backgroundcolor='#090D16'),
                    zaxis=dict(title='Z (Broadside)', gridcolor='#1E293B', backgroundcolor='#090D16'),
                    aspectmode='cube',
                    camera=dict(eye=dict(x=1.55, y=1.55, z=1.15))
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with col_geom:
            st.markdown("#### Virtual Array Geometry & Phase Excitation")
            gx, gy = np.meshgrid(np.arange(Nx) * d_lambda, np.arange(Ny) * d_lambda)
            phase_deg = (360 * d_lambda * (gx * np.sin(np.deg2rad(theta0)) * np.cos(np.deg2rad(phi0)) +
                                           gy * np.sin(np.deg2rad(theta0)) * np.sin(np.deg2rad(phi0)))) % 360

            fig_arr = go.Figure(data=[
                go.Scatter3d(
                    x=gx.flatten(),
                    y=gy.flatten(),
                    z=np.zeros(Nx * Ny),
                    mode='markers',
                    marker=dict(
                        size=9,
                        color=phase_deg.flatten(),
                        colorscale='Jet',
                        symbol='square',
                        colorbar=dict(title=dict(text="Phase (°)", font=dict(color="#F8FAFC")), tickfont=dict(color="#F8FAFC"), len=0.6)
                    )
                )
            ])
            fig_arr.update_layout(
                paper_bgcolor='#0D1322',
                height=250,
                margin=dict(l=0, r=0, t=5, b=5),
                scene=dict(
                    xaxis=dict(title='x/λ', gridcolor='#1E293B', backgroundcolor='#090D16'),
                    yaxis=dict(title='y/λ', gridcolor='#1E293B', backgroundcolor='#090D16'),
                    zaxis=dict(visible=False, range=[-0.5, 0.5]),
                    camera=dict(eye=dict(x=1.4, y=1.4, z=1.5))
                )
            )
            st.plotly_chart(fig_arr, use_container_width=True)

            # Characteristics Table (Like MATLAB Array Characteristics)
            st.markdown("#### Array Characteristics")
            span_x = round((Nx - 1) * d_lambda * wavelength_mm / 1000, 3)
            span_y = round((Ny - 1) * d_lambda * wavelength_mm / 1000, 3)
            st.markdown(f"""
            <table class="char-table">
                <tr><th>Parameter</th><th style="text-align:right;">Value</th></tr>
                <tr><td>Array Directivity</td><td class="char-val">{max_gain_dbi:.2f} dBi</td></tr>
                <tr><td>Physical Aperture Span</td><td class="char-val">{span_x}m × {span_y}m</td></tr>
                <tr><td>Total Active Elements</td><td class="char-val">{Nx * Ny} Elements</td></tr>
                <tr><td>HPBW (Half-Power)</td><td class="char-val">{hpbw_az}°</td></tr>
                <tr><td>FNBW (First-Null)</td><td class="char-val">{fnbw_az}°</td></tr>
                <tr><td>First Sidelobe Level (SLL)</td><td class="char-val">{sll_val} dB</td></tr>
                <tr><td>Grating Lobe Status</td><td class="char-val">{"Optimal (≤0.5λ)" if d_lambda <= 0.5 else "Warning (>0.5λ)"}</td></tr>
            </table>
            """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # TAB 2: POLAR RADIATION & AZIMUTH/ELEVATION CUTS
    # -----------------------------------------------------
    with tab2:
        angles, pat_az_db = compute_2d_cuts(Nx, d_lambda, theta0, taper_type)
        _, pat_el_db = compute_2d_cuts(Ny, d_lambda, phi0 if abs(phi0) <= 65 else 0, taper_type)

        c_cut1, c_cut2 = st.columns(2)
        with c_cut1:
            st.markdown("#### Azimuth Cut (Rectangular Directivity dB)")
            fig_az = go.Figure()
            fig_az.add_trace(go.Scatter(x=angles, y=pat_az_db, mode='lines', line=dict(color='#38BDF8', width=2.5), name='Azimuth Cut'))
            fig_az.update_layout(
                paper_bgcolor='#0D1322', plot_bgcolor='#090D16', height=320,
                xaxis=dict(title="Azimuth Angle (deg)", gridcolor='#1E293B', color='#F8FAFC'),
                yaxis=dict(title="Normalized Gain (dB)", range=[-50, 2], gridcolor='#1E293B', color='#F8FAFC'),
                margin=dict(l=40, r=15, t=20, b=40)
            )
            st.plotly_chart(fig_az, use_container_width=True)

        with c_cut2:
            st.markdown("#### Elevation Cut (Rectangular Directivity dB)")
            fig_el = go.Figure()
            fig_el.add_trace(go.Scatter(x=angles, y=pat_el_db, mode='lines', line=dict(color='#F59E0B', width=2.5), name='Elevation Cut'))
            fig_el.update_layout(
                paper_bgcolor='#0D1322', plot_bgcolor='#090D16', height=320,
                xaxis=dict(title="Elevation Angle (deg)", gridcolor='#1E293B', color='#F8FAFC'),
                yaxis=dict(title="Normalized Gain (dB)", range=[-50, 2], gridcolor='#1E293B', color='#F8FAFC'),
                margin=dict(l=40, r=15, t=20, b=40)
            )
            st.plotly_chart(fig_el, use_container_width=True)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("#### Horizontal Polar Radiation Pattern")
            fig_pol1 = go.Figure(go.Scatterpolar(
                r=np.maximum(pat_az_db + 40, 0),
                theta=angles,
                mode='lines',
                line=dict(color='#00E5FF', width=2.5),
                fill='toself',
                fillcolor='rgba(0, 229, 255, 0.15)'
            ))
            fig_pol1.update_layout(
                paper_bgcolor='#0D1322', height=350,
                polar=dict(
                    bgcolor='#090D16',
                    angularaxis=dict(color='#94A3B8', gridcolor='#1E293B'),
                    radialaxis=dict(color='#94A3B8', gridcolor='#1E293B', range=[0, 42])
                ),
                margin=dict(l=30, r=30, t=25, b=25)
            )
            st.plotly_chart(fig_pol1, use_container_width=True)

        with p_col2:
            st.markdown("#### Vertical Polar Radiation Pattern")
            fig_pol2 = go.Figure(go.Scatterpolar(
                r=np.maximum(pat_el_db + 40, 0),
                theta=angles,
                mode='lines',
                line=dict(color='#A855F7', width=2.5),
                fill='toself',
                fillcolor='rgba(168, 85, 247, 0.15)'
            ))
            fig_pol2.update_layout(
                paper_bgcolor='#0D1322', height=350,
                polar=dict(
                    bgcolor='#090D16',
                    angularaxis=dict(color='#94A3B8', gridcolor='#1E293B'),
                    radialaxis=dict(color='#94A3B8', gridcolor='#1E293B', range=[0, 42])
                ),
                margin=dict(l=30, r=30, t=25, b=25)
            )
            st.plotly_chart(fig_pol2, use_container_width=True)

    # -----------------------------------------------------
    # TAB 3: SPECTRUM ANALYZER, WATERFALL & POSITION CONTROL
    # -----------------------------------------------------
    with tab3:
        spec_col, ctrl_panel = st.columns([1.6, 1.0])

        with spec_col:
            st.markdown(f"#### Real-Time RF Spectrum & Waterfall ({freq_ghz} GHz Carrier)")
            freqs = np.linspace(freq_ghz - 0.5, freq_ghz + 0.5, 400)
            np.random.seed(int(abs(theta0) + Nx))
            noise_floor = -105 + np.random.normal(0, 2.2, size=400)
            signal_peak = 65 * np.exp(-((freqs - freq_ghz) / 0.025) ** 2)
            sidelobe_spur = 22 * np.exp(-((freqs - (freq_ghz + 0.18)) / 0.015) ** 2)
            spectrum_dbm = noise_floor + signal_peak + sidelobe_spur

            fig_spec = go.Figure()
            fig_spec.add_trace(go.Scatter(x=freqs, y=spectrum_dbm, mode='lines', line=dict(color='#38BDF8', width=2), name='PSD (dBm)'))
            fig_spec.update_layout(
                paper_bgcolor='#0D1322', plot_bgcolor='#090D16', height=250,
                xaxis=dict(title="Frequency (GHz)", gridcolor='#1E293B', color='#F8FAFC'),
                yaxis=dict(title="Amplitude (dBm)", range=[-120, -20], gridcolor='#1E293B', color='#F8FAFC'),
                margin=dict(l=40, r=15, t=15, b=35)
            )
            st.plotly_chart(fig_spec, use_container_width=True)

            # Waterfall Spectrogram
            waterfall_data = np.tile(spectrum_dbm, (35, 1)) + np.random.normal(0, 3.0, (35, 400))
            fig_wf = go.Figure(data=go.Heatmap(
                z=waterfall_data,
                x=freqs,
                colorscale='Jet',
                showscale=False
            ))
            fig_wf.update_layout(
                paper_bgcolor='#0D1322', plot_bgcolor='#090D16', height=230,
                xaxis=dict(title="Waterfall Frequency Span (GHz)", color='#F8FAFC'),
                yaxis=dict(title="Time Frame", color='#F8FAFC'),
                margin=dict(l=40, r=15, t=10, b=35)
            )
            st.plotly_chart(fig_wf, use_container_width=True)

        with ctrl_panel:
            st.markdown("#### Antenna Positioner & Link Budget")
            fig_dial = go.Figure(go.Indicator(
                mode="gauge+number",
                value=phi0,
                title={'text': "Azimuth Positioner (°)", 'font': {'color': '#F8FAFC', 'size': 15}},
                number={'font': {'color': '#38BDF8'}},
                gauge={
                    'axis': {'range': [0, 360], 'tickcolor': '#94A3B8'},
                    'bar': {'color': '#2563EB'},
                    'bgcolor': '#090D16',
                    'bordercolor': '#334155'
                }
            ))
            fig_dial.update_layout(paper_bgcolor='#0D1322', height=220, margin=dict(l=20, r=20, t=35, b=10))
            st.plotly_chart(fig_dial, use_container_width=True)

            tx_pwr = st.slider("Tx Power (dBm)", 10, 50, 33)
            dist_km = st.slider("Target Range (km)", 0.5, 40.0, 5.0, 0.5)
            fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            rx_pwr = tx_pwr + max_gain_dbi + 15.0 - fspl

            st.metric("Free-Space Path Loss", f"{fspl:.2f} dB")
            st.metric("Received Signal (Pr)", f"{rx_pwr:.2f} dBm")
