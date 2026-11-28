import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 75% 45%, #0F1E3A 0%, #060911 70%);
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="stMetric"] {
        background-color: #111827 !important;
        border: 1px solid #00E5FF55 !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }
    div[data-testid="stMetricLabel"] > div {
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #00E5FF !important;
        font-weight: 800 !important;
    }
    .stSelectbox > div > div, .stNumberInput > div > div > input {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 8px !important;
    }
    .stRadio > div {
        background-color: #111827;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    label, .stMarkdown p, h1, h2, h3, h4 {
        color: #F8FAFC !important;
    }
    .spec-card {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(59, 130, 246, 0.4);
        border-left: 4px solid #00E5FF;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .spec-title {
        color: #00E5FF;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 4px;
    }
    .spec-desc {
        color: #CBD5E1;
        font-size: 0.88rem;
        margin: 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 50%, #8B5CF6 100%);
        color: #030712 !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.8rem 2.5rem !important;
        font-size: 1.1rem !important;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 35px rgba(0, 229, 255, 0.75);
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False

def calculate_array_factor_3d(N, d_lambda, theta0_deg, phi0_deg):
    theta = np.linspace(0, np.pi, 80)
    phi = np.linspace(0, 2 * np.pi, 100)
    THETA, PHI = np.meshgrid(theta, phi)

    theta0 = np.deg2rad(theta0_deg)
    phi0 = np.deg2rad(phi0_deg)

    psi_x = 2 * np.pi * d_lambda * (np.sin(THETA) * np.cos(PHI) - np.sin(theta0) * np.cos(phi0))
    psi_y = 2 * np.pi * d_lambda * (np.sin(THETA) * np.sin(PHI) - np.sin(theta0) * np.sin(phi0))

    with np.errstate(divide='ignore', invalid='ignore'):
        af_x = np.where(np.abs(psi_x) < 1e-6, 1.0, np.sin(N * psi_x / 2) / (N * np.sin(psi_x / 2)))
        af_y = np.where(np.abs(psi_y) < 1e-6, 1.0, np.sin(N * psi_y / 2) / (N * np.sin(psi_y / 2)))

    AF = np.abs(af_x * af_y)
    AF_norm = AF / np.max(AF)

    X = AF_norm * np.sin(THETA) * np.cos(PHI)
    Y = AF_norm * np.sin(THETA) * np.sin(PHI)
    Z = AF_norm * np.cos(THETA)
    return X, Y, Z, AF_norm

if not st.session_state.started:
    col1, col2 = st.columns([1.0, 1.25], vertical_alignment="center")
    
    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing: 3px; margin-bottom:4px;'>PHASED ARRAY & ELECTROMAGNETICS</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size: 4rem; font-weight: 900; line-height: 1.05; margin: 0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#CBD5E1; font-size:1.1rem; margin: 16px 0 24px 0; line-height:1.5;'>Real-time 3D Beamforming Synthesis, Array Factor Radiation Modeling, and mmWave Link Budget Engineering Workstation.</p>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="spec-card">
            <div class="spec-title">⚡ 3D Volumetric Beam Steering</div>
            <p class="spec-desc">Live spherical radiation synthesis with dynamic elevation (θ₀) & azimuth (φ₀) phase control.</p>
        </div>
        <div class="spec-card">
            <div class="spec-title">📐 Sidelobe & Grating Lobe Diagnostics</div>
            <p class="spec-desc">High-resolution polar cuts, HPBW beamwidth tracking, and element spacing optimization.</p>
        </div>
        <div class="spec-card">
            <div class="spec-title">🛰️ Friis & mmWave Link Budget</div>
            <p class="spec-desc">Instant Free-Space Path Loss (FSPL) and receiver sensitivity margin analysis up to 100 GHz.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("LAUNCH WORKSTATION  ➔"):
            st.session_state.started = True
            st.rerun()

    with col2:
        antenna_html = """
        <div style="width:100%; height:560px; display:flex; justify-content:center; align-items:center; background:transparent;">
            <canvas id="antennaCanvas" width="650" height="550" style="width:100%; height:100%;"></canvas>
        </div>
        <script>
        const canvas = document.getElementById('antennaCanvas');
        const ctx = canvas.getContext('2d');
        let angle = 0;
        let pulse = 0;

        function project(x, y, z, rotY, rotX) {
            let x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
            let z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
            let y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
            let z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
            
            const fov = 520;
            const scale = fov / (fov + z2 + 280);
            return {
                x: canvas.width / 2 + x1 * scale,
                y: canvas.height / 2 + 40 - y2 * scale,
                scale: scale,
                z: z2
            };
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            angle += 0.014;
            pulse += 0.05;
            const tilt = 0.48;

            const size = 155;
            const corners = [
                project(-size, 0, -size, angle, tilt),
                project(size, 0, -size, angle, tilt),
                project(size, 0, size, angle, tilt),
                project(-size, 0, size, angle, tilt)
            ];

            ctx.beginPath();
            ctx.moveTo(corners[0].x, corners[0].y);
            for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y);
            ctx.closePath();
            ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
            ctx.fill();
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = '#3B82F6';
            ctx.stroke();

            const N = 6;
            const step = (size * 1.65) / (N - 1);
            const start = -size * 0.825;

            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    const ex = start + i * step;
                    const ez = start + j * step;
                    
                    const base = project(ex, 0, ez, angle, tilt);
                    const top = project(ex, 38, ez, angle, tilt);

                    ctx.beginPath();
                    ctx.moveTo(base.x, base.y);
                    ctx.lineTo(top.x, top.y);
                    ctx.lineWidth = 2.2;
                    ctx.strokeStyle = '#F59E0B';
                    ctx.stroke();

                    const pSize = 11;
                    const p1 = project(ex - pSize, 38, ez - pSize, angle, tilt);
                    const p2 = project(ex + pSize, 38, ez - pSize, angle, tilt);
                    const p3 = project(ex + pSize, 38, ez + pSize, angle, tilt);
                    const p4 = project(ex - pSize, 38, ez + pSize, angle, tilt);

                    ctx.beginPath();
                    ctx.moveTo(p1.x, p1.y);
                    ctx.lineTo(p2.x, p2.y);
                    ctx.lineTo(p3.x, p3.y);
                    ctx.lineTo(p4.x, p4.y);
                    ctx.closePath();
                    ctx.fillStyle = 'rgba(0, 229, 255, 0.25)';
                    ctx.fill();
                    ctx.lineWidth = 1.5;
                    ctx.strokeStyle = '#00E5FF';
                    ctx.stroke();

                    const d1 = project(ex - 14, 48, ez, angle, tilt);
                    const d2 = project(ex + 14, 48, ez, angle, tilt);
                    ctx.beginPath();
                    ctx.moveTo(d1.x, d1.y);
                    ctx.lineTo(d2.x, d2.y);
                    ctx.lineWidth = 2;
                    ctx.strokeStyle = '#A855F7';
                    ctx.stroke();
                }
            }

            const lobeHeight = 230;
            const rings = 12;
            const segments = 24;

            for (let r = 1; r <= rings; r++) {
                const v = (r / rings) * (Math.PI / 2);
                const rad = Math.pow(Math.cos(v), 2.5) * 95 * Math.sin(v) * 2.2;
                const y = 48 + Math.cos(v) * lobeHeight;

                ctx.beginPath();
                for (let s = 0; s <= segments; s++) {
                    const u = (s / segments) * Math.PI * 2;
                    const lx = rad * Math.cos(u);
                    const lz = rad * Math.sin(u);
                    const pt = project(lx, y, lz, angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                const alpha = 0.15 + (1 - r / rings) * 0.55;
                ctx.strokeStyle = `rgba(0, 229, 255, ${alpha})`;
                ctx.lineWidth = 1.4;
                ctx.stroke();
            }

            for (let w = 0; w < 3; w++) {
                const progress = ((pulse + w * 2.1) % 6.3) / 6.3;
                const wy = 65 + progress * 220;
                const wr = 25 + progress * 110;
                const wAlpha = (1 - progress) * 0.85;

                ctx.beginPath();
                for (let s = 0; s <= 40; s++) {
                    const u = (s / 40) * Math.PI * 2;
                    const pt = project(wr * Math.cos(u), wy, wr * Math.sin(u), angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = `rgba(168, 85, 247, ${wAlpha})`;
                ctx.lineWidth = 2.5;
                ctx.stroke();
            }

            requestAnimationFrame(draw);
        }
        draw();
        </script>
        """
        components.html(antenna_html, height=570)

else:
    with st.sidebar:
        st.markdown("<h2 style='color:#00E5FF; margin-bottom:0;'>NEXUS RF</h2>", unsafe_allow_html=True)
        st.caption("Antenna & Beamforming Studio")
        st.divider()
        
        module = st.radio(
            "SIMULATION MODULES",
            [
                "1. 3D Beamforming & Steering",
                "2. 2D Polar & Null Analysis",
                "3. RF Link Budget & Friis"
            ]
        )
        
        st.divider()
        if st.button("⬅ Return to Overview"):
            st.session_state.started = False
            st.rerun()

    if module == "1. 3D Beamforming & Steering":
        st.markdown("## 3D Phased Array Radiation Pattern")
        ctrl_col, plot_col = st.columns([1, 2.3], vertical_alignment="top")
        
        with ctrl_col:
            st.markdown("#### Array Parameters")
            N = st.slider("Elements per Axis (N × N)", min_value=2, max_value=12, value=6, step=1)
            d_lambda = st.slider("Element Spacing (d / λ)", min_value=0.25, max_value=1.0, value=0.50, step=0.05)
            theta0 = st.slider("Elevation Steering θ₀ (°)", min_value=-60, max_value=60, value=20, step=2)
            phi0 = st.slider("Azimuth Steering φ₀ (°)", min_value=0, max_value=360, value=45, step=5)
            
            total_elements = N * N
            directivity_dbi = 10 * np.log10(total_elements * (2 * d_lambda)) + 4.5
            hpbw_deg = round(50.8 / (N * d_lambda * np.cos(np.deg2rad(theta0))), 1)
            
            st.metric("Total Array Elements", f"{total_elements} Elements")
            st.metric("Estimated Directivity", f"{directivity_dbi:.2f} dBi")
            st.metric("Beamwidth (HPBW)", f"{hpbw_deg}°")

        with plot_col:
            X, Y, Z, AF_norm = calculate_array_factor_3d(N, d_lambda, theta0, phi0)
            fig_3d = go.Figure(data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=AF_norm,
                    colorscale=[[0.0, '#0F172A'], [0.3, '#3B82F6'], [0.7, '#8B5CF6'], [1.0, '#00E5FF']],
                    colorbar=dict(
                        title=dict(text="Gain (Norm)", font=dict(color="#F8FAFC")),
                        tickfont=dict(color="#F8FAFC")
                    )
                )
            ])
            fig_3d.update_layout(
                paper_bgcolor='#0D1322',
                height=580,
                margin=dict(l=10, r=10, t=20, b=10),
                scene=dict(
                    xaxis=dict(title='X', gridcolor='#1E293B', zerolinecolor='#334155', backgroundcolor='#070B14'),
                    yaxis=dict(title='Y', gridcolor='#1E293B', zerolinecolor='#334155', backgroundcolor='#070B14'),
                    zaxis=dict(title='Z (Broadside)', gridcolor='#1E293B', zerolinecolor='#334155', backgroundcolor='#070B14'),
                    aspectmode='cube',
                    camera=dict(eye=dict(x=1.6, y=1.6, z=1.2))
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True)

    elif module == "2. 2D Polar & Null Analysis":
        st.markdown("## Array Factor Cut & Null Steering")
        c1, c2 = st.columns([1, 2.3])
        with c1:
            N_lin = st.slider("Linear Elements (N)", 2, 24, 8)
            d_lin = st.slider("Spacing (d / λ)", 0.25, 1.0, 0.5, 0.05)
            steer_ang = st.slider("Main Beam Angle θ₀ (°)", -75, 75, 0, 1)
            
            sll_db = -13.26 if N_lin > 3 else -9.5
            st.metric("First Sidelobe Level", f"{sll_db} dB")
            st.metric("Grating Lobe Risk", "Safe" if d_lin <= 0.5 else "High")

        with c2:
            angles = np.linspace(-90, 90, 720)
            rad = np.deg2rad(angles)
            rad0 = np.deg2rad(steer_ang)
            psi = 2 * np.pi * d_lin * (np.sin(rad) - np.sin(rad0))
            
            with np.errstate(divide='ignore', invalid='ignore'):
                af = np.where(np.abs(psi) < 1e-6, 1.0, np.abs(np.sin(N_lin * psi / 2) / (N_lin * np.sin(psi / 2))))
            
            af_db = 20 * np.log10(np.maximum(af, 1e-4))
            fig_2d = go.Figure()
            fig_2d.add_trace(go.Scatter(
                x=angles, y=af_db,
                mode='lines',
                line=dict(color='#00E5FF', width=3),
                fill='tozeroy',
                fillcolor='rgba(0, 229, 255, 0.12)',
                name='Array Factor (dB)'
            ))
            fig_2d.update_layout(
                paper_bgcolor='#0D1322',
                plot_bgcolor='#070B14',
                height=520,
                xaxis=dict(title="Elevation Angle θ (Degrees)", range=[-90, 90], gridcolor='#1E293B', color='#F8FAFC'),
                yaxis=dict(title="Normalized Gain (dB)", range=[-45, 2], gridcolor='#1E293B', color='#F8FAFC'),
                margin=dict(l=40, r=20, t=30, b=40)
            )
            st.plotly_chart(fig_2d, use_container_width=True)

    elif module == "3. RF Link Budget & Friis":
        st.markdown("## RF Link Budget & Propagation Loss")
        col_in, col_out = st.columns([1.1, 1.9])
        with col_in:
            freq_ghz = st.number_input("Carrier Frequency (GHz)", min_value=0.1, max_value=100.0, value=28.0, step=0.5)
            tx_power_dbm = st.slider("Tx Power (dBm)", 0, 50, 30)
            tx_gain_dbi = st.slider("Tx Array Gain (dBi)", 0, 45, 24)
            rx_gain_dbi = st.slider("Rx Antenna Gain (dBi)", 0, 45, 18)
            dist_km = st.slider("Link Distance (km)", 0.1, 50.0, 2.5, 0.1)

        with col_out:
            fspl_db = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            rx_power_dbm = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - fspl_db
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Path Loss (FSPL)", f"{fspl_db:.2f} dB")
            m2.metric("Received Power (Pr)", f"{rx_power_dbm:.2f} dBm")
            m3.metric("Link Status", "OPTIMAL" if rx_power_dbm > -85 else "WEAK SIGNAL")

            d_range = np.linspace(0.1, 50.0, 200)
            fspl_curve = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(d_range)
            pr_curve = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - fspl_curve

            fig_link = go.Figure()
            fig_link.add_trace(go.Scatter(
                x=d_range, y=pr_curve,
                mode='lines',
                line=dict(color='#8B5CF6', width=3),
                name='Received Power (dBm)'
            ))
            fig_link.add_hline(y=-85, line_dash="dash", line_color="#00E5FF", annotation_text="Sensitivity Threshold (-85 dBm)")
            fig_link.update_layout(
                paper_bgcolor='#0D1322',
                plot_bgcolor='#070B14',
                height=390,
                xaxis=dict(title="Distance (km)", gridcolor='#1E293B', color='#F8FAFC'),
                yaxis=dict(title="Received Power (dBm)", gridcolor='#1E293B', color='#F8FAFC'),
                margin=dict(l=40, r=20, t=30, b=40)
            )
            st.plotly_chart(fig_link, use_container_width=True)
