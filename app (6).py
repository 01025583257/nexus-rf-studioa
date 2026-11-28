import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 1. CLEAN DARK ENGINEERING THEME
# ---------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 70% 45%, #0D1B35 0%, #050811 75%);
    color: #F8FAFC;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1.5rem !important;
    max-width: 96% !important;
}
[data-testid="stSidebar"] {
    background-color: #090E1A;
    border-right: 1px solid #1E293B;
}
div[data-testid="stMetric"] {
    background-color: #0F172A !important;
    border: 1px solid #00E5FF44 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
}
div[data-testid="stMetricLabel"] > div {
    color: #94A3B8 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] > div {
    color: #00E5FF !important;
    font-size: 1.45rem !important;
    font-weight: 800 !important;
}
.stSelectbox > div > div, .stNumberInput > div > div > input {
    background-color: #0F172A !important;
    color: #00E5FF !important;
    font-weight: 700 !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 8px !important;
}
.stNumberInput button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
}
div[role="radiogroup"] {
    gap: 8px;
}
div[role="radiogroup"] label {
    background-color: #0F172A !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    color: #F8FAFC !important;
    font-weight: 600 !important;
    transition: all 0.2s ease;
}
div[role="radiogroup"] label:hover {
    border-color: #00E5FF !important;
}
label, .stMarkdown p, h1, h2, h3, h4 {
    color: #F8FAFC !important;
}
.stButton > button {
    background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 100%);
    color: #030712 !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2.4rem !important;
    font-size: 1.05rem !important;
    letter-spacing: 0.5px;
    box-shadow: 0 0 25px rgba(0, 229, 255, 0.35);
    transition: all 0.25s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 35px rgba(0, 229, 255, 0.7);
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "started" not in st.session_state:
    st.session_state.started = False

# ---------------------------------------------------------
# 2. ELECTROMAGNETICS & ARRAY SOLVER
# ---------------------------------------------------------
def get_taper_weights(N, window_type):
    if window_type == "Taylor":
        n = np.arange(N)
        return 1.0 - 0.45 * np.cos(2 * np.pi * n / max(N - 1, 1))
    elif window_type == "Hamming":
        return np.hamming(N)
    return np.ones(N)

def solve_planar_array_3d(Nx, Ny, d_lambda, theta0_deg, phi0_deg, window_type="Uniform"):
    theta = np.linspace(0, np.pi, 85)
    phi = np.linspace(0, 2 * np.pi, 110)
    THETA, PHI = np.meshgrid(theta, phi)

    theta0 = np.deg2rad(theta0_deg)
    phi0 = np.deg2rad(phi0_deg)

    wx = get_taper_weights(Nx, window_type)
    wy = get_taper_weights(Ny, window_type)

    u = 2 * np.pi * d_lambda * (np.sin(THETA) * np.cos(PHI) - np.sin(theta0) * np.cos(phi0))
    v = 2 * np.pi * d_lambda * (np.sin(THETA) * np.sin(PHI) - np.sin(theta0) * np.sin(phi0))

    af_x = np.zeros_like(THETA, dtype=complex)
    for m in range(Nx):
        af_x += wx[m] * np.exp(1j * m * u)

    af_y = np.zeros_like(THETA, dtype=complex)
    for n in range(Ny):
        af_y += wy[n] * np.exp(1j * n * v)

    AF = np.abs(af_x * af_y)
    AF_norm = AF / (np.max(AF) + 1e-12)
    AF_db = 20 * np.log10(np.maximum(AF_norm, 1e-3))

    X = AF_norm * np.sin(THETA) * np.cos(PHI)
    Y = AF_norm * np.sin(THETA) * np.sin(PHI)
    Z = AF_norm * np.cos(THETA)

    return X, Y, Z, AF_norm, AF_db

# =========================================================
# 3. HERO LANDING PAGE (3D PARABOLIC RADAR DISH ANTENNA)
# =========================================================
if not st.session_state.started:
    col1, col2 = st.columns([0.95, 1.35], vertical_alignment="center")
    
    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing:3px; margin-bottom:6px;'>ANTENNA & BEAMFORMING LAB</p>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size:4.2rem; font-weight:900; line-height:1.05; margin:0 0 18px 0;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.12rem; margin-bottom:28px; line-height:1.5;'>3D Phased Array Synthesis, Radiation Pattern Analysis & RF Link Budget Simulation.</p>", unsafe_allow_html=True)
        
        if st.button("OPEN STUDIO  ➔"):
            st.session_state.started = True
            st.rerun()

    with col2:
        # Unmistakable 3D Parabolic Satellite / Radar Dish Antenna with Feed Horn & RF Waves
        hero_antenna_html = """
        <!DOCTYPE html>
        <html>
        <body style="margin:0; padding:0; background:transparent; overflow:hidden; display:flex; justify-content:center; align-items:center;">
        <canvas id="dishCanvas" width="700" height="580" style="width:100%; max-width:700px; height:auto; cursor:grab;"></canvas>
        <script>
        const canvas = document.getElementById('dishCanvas');
        const ctx = canvas.getContext('2d');
        let angle = 0.5;
        let tilt = 0.28;
        let pulse = 0;
        let dragging = false;
        let lastX = 0, lastY = 0;

        // Ambient RF Starfield
        const stars = Array.from({length: 55}, () => ({
            x: Math.random() * 700,
            y: Math.random() * 580,
            r: Math.random() * 1.6 + 0.4,
            a: Math.random() * 0.6 + 0.2
        }));

        canvas.addEventListener('mousedown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
        window.addEventListener('mouseup', () => { dragging = false; });
        window.addEventListener('mousemove', (e) => {
            if (!dragging) return;
            angle += (e.clientX - lastX) * 0.01;
            tilt = Math.max(-0.4, Math.min(0.8, tilt + (e.clientY - lastY) * 0.008));
            lastX = e.clientX;
            lastY = e.clientY;
        });

        // 3D Projection (Antenna pointed along +Z, rotated around Y and X)
        function project(x, y, z, rotY, rotX) {
            let x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
            let z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
            let y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
            let z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
            
            const fov = 620;
            const scale = fov / (fov + z2 + 340);
            return {
                x: canvas.width / 2 - 20 + x1 * scale,
                y: canvas.height / 2 + 20 - y2 * scale,
                scale: scale
            };
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (!dragging) angle += 0.009;
            pulse += 0.045;

            // 1. Multi-layer Neon Glow Aura
            const glow = ctx.createRadialGradient(canvas.width/2, canvas.height/2, 20, canvas.width/2, canvas.height/2, 290);
            glow.addColorStop(0, 'rgba(0, 229, 255, 0.16)');
            glow.addColorStop(0.5, 'rgba(59, 130, 246, 0.08)');
            glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
            ctx.fillStyle = glow;
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            // Stars
            stars.forEach(s => {
                ctx.beginPath();
                ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
                ctx.fillStyle = `rgba(148, 163, 184, ${s.a})`;
                ctx.fill();
            });

            // 2. Pedestal Tower & Gimbal Mount (Below Dish)
            const baseCenter = project(0, -185, -35, angle, tilt);
            const pivot = project(0, -15, -35, angle, tilt);

            // Base Ring
            ctx.beginPath();
            for (let i = 0; i <= 32; i++) {
                const a = (i / 32) * Math.PI * 2;
                const p = project(65 * Math.cos(a), -185, -35 + 65 * Math.sin(a), angle, tilt);
                if (i === 0) ctx.moveTo(p.x, p.y);
                else ctx.lineTo(p.x, p.y);
            }
            ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
            ctx.fill();
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = '#3B82F6';
            ctx.stroke();

            // Tower Mast
            ctx.beginPath();
            ctx.moveTo(baseCenter.x, baseCenter.y);
            ctx.lineTo(pivot.x, pivot.y);
            ctx.lineWidth = 10;
            ctx.strokeStyle = '#1E293B';
            ctx.stroke();
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = '#38BDF8';
            ctx.stroke();

            // 3. 3D Parabolic Reflector Dish (Facing +Z)
            const dishRadius = 155;
            const focalDepth = 58;
            const rings = 11;
            const sectors = 32;

            // Concentric parabolic rings
            for (let r = 1; r <= rings; r++) {
                const rad = (r / rings) * dishRadius;
                const z = (rad * rad) / (dishRadius * dishRadius) * focalDepth - 25;
                ctx.beginPath();
                for (let s = 0; s <= sectors; s++) {
                    const theta = (s / sectors) * Math.PI * 2;
                    const pt = project(rad * Math.cos(theta), rad * Math.sin(theta), z, angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = r === rings ? '#00E5FF' : 'rgba(56, 189, 248, 0.42)';
                ctx.lineWidth = r === rings ? 3.2 : 1.3;
                ctx.stroke();
            }

            // Radial parabolic ribs
            for (let s = 0; s < sectors; s += 2) {
                const theta = (s / sectors) * Math.PI * 2;
                ctx.beginPath();
                for (let r = 0; r <= rings; r++) {
                    const rad = (r / rings) * dishRadius;
                    const z = (rad * rad) / (dishRadius * dishRadius) * focalDepth - 25;
                    const pt = project(rad * Math.cos(theta), rad * Math.sin(theta), z, angle, tilt);
                    if (r === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = 'rgba(139, 92, 246, 0.45)';
                ctx.lineWidth = 1.3;
                ctx.stroke();
            }

            // 4. Quadrupod Struts & Central LNB Feed Horn at Focal Point
            const focalZ = 105;
            const focalPt = project(0, 0, focalZ, angle, tilt);
            const strutAngles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
            
            strutAngles.forEach(sa => {
                const rimZ = focalDepth - 25;
                const rimPt = project(dishRadius * 0.92 * Math.cos(sa), dishRadius * 0.92 * Math.sin(sa), rimZ, angle, tilt);
                ctx.beginPath();
                ctx.moveTo(rimPt.x, rimPt.y);
                ctx.lineTo(focalPt.x, focalPt.y);
                ctx.lineWidth = 2.4;
                ctx.strokeStyle = '#94A3B8';
                ctx.stroke();
            });

            // Feed Horn Cylinder & Glowing Tip
            const hornBack = project(0, 0, focalZ - 18, angle, tilt);
            ctx.beginPath();
            ctx.moveTo(hornBack.x, hornBack.y);
            ctx.lineTo(focalPt.x, focalPt.y);
            ctx.lineWidth = 9;
            ctx.strokeStyle = '#F59E0B';
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(focalPt.x, focalPt.y, 6, 0, Math.PI * 2);
            ctx.fillStyle = '#00E5FF';
            ctx.fill();

            // 5. Focused RF Beam Cone & Propagating Electromagnetic Wavefronts
            // Signal rays from feed horn to dish and out
            for (let w = 0; w < 4; w++) {
                const prog = ((pulse + w * 1.55) % 6.2) / 6.2;
                const waveZ = focalZ + 25 + prog * 210;
                const waveR = 18 + prog * 95;
                const alpha = (1 - prog) * 0.9;

                ctx.beginPath();
                for (let s = 0; s <= 40; s++) {
                    const u = (s / 40) * Math.PI * 2;
                    const pt = project(waveR * Math.cos(u), waveR * Math.sin(u), waveZ, angle, tilt);
                    if (s === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }
                ctx.strokeStyle = w % 2 === 0 ? `rgba(0, 229, 255, ${alpha})` : `rgba(168, 85, 247, ${alpha})`;
                ctx.lineWidth = 2.6;
                ctx.stroke();
            }

            requestAnimationFrame(draw);
        }
        draw();
        </script>
        </body>
        </html>
        """
        components.html(hero_antenna_html, height=580)

# =========================================================
# 4. MAIN ENGINEERING WORKSPACE
# =========================================================
else:
    with st.sidebar:
        st.markdown("<h2 style='color:#00E5FF; margin-bottom:2px;'>NEXUS RF</h2>", unsafe_allow_html=True)
        st.caption("Antenna Simulation Studio")
        st.divider()
        
        nav = st.radio(
            "MODE",
            ["3D Far-Field", "2D & Polar", "Spectrum & Link"],
            label_visibility="collapsed"
        )
        
        st.divider()
        freq_ghz = st.number_input("Frequency (GHz)", 0.5, 100.0, 28.0, 0.5)
        Nx = st.slider("Nx Elements", 2, 16, 8)
        Ny = st.slider("Ny Elements", 2, 16, 8)
        d_lam = st.slider("Spacing (d/λ)", 0.25, 1.0, 0.50, 0.05)
        theta0 = st.slider("Elevation θ₀ (°)", -60, 60, 15, 1)
        phi0 = st.slider("Azimuth φ₀ (°)", 0, 360, 30, 5)
        taper = st.selectbox("Window Taper", ["Uniform", "Taylor", "Hamming"])
        
        st.divider()
        if st.button("⬅ Home"):
            st.session_state.started = False
            st.rerun()

    total_el = Nx * Ny
    dir_dbi = 10 * np.log10(total_el * (2 * d_lam)) + 4.8
    hpbw = round(50.8 / (max(Nx, Ny) * d_lam * max(np.cos(np.deg2rad(theta0)), 0.2)), 1)
    sll_val = -13.3 if taper == "Uniform" else (-26.5 if taper == "Taylor" else -34.0)

    # -----------------------------------------------------
    # VIEW 1: 3D FAR-FIELD & ARRAY GEOMETRY
    # -----------------------------------------------------
    if nav == "3D Far-Field":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Directivity", f"{dir_dbi:.2f} dBi")
        m2.metric("HPBW", f"{hpbw}°")
        m3.metric("Sidelobe (SLL)", f"{sll_val} dB")
        m4.metric("Active Elements", f"{total_el}")

        col_3d, col_arr = st.columns([1.45, 1.0])
        with col_3d:
            st.markdown("#### 3D Radiation Pattern")
            X, Y, Z, AF_norm, AF_db = solve_planar_array_3d(Nx, Ny, d_lam, theta0, phi0, taper)
            
            fig_3d = go.Figure(data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=AF_db + dir_dbi,
                    colorscale='Jet',
                    cmin=dir_dbi - 35,
                    cmax=dir_dbi,
                    colorbar=dict(title="Gain (dBi)", thickness=14, tickfont=dict(color="#F8FAFC"))
                )
            ])
            fig_3d.update_layout(
                paper_bgcolor='#090E1A',
                height=520,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title='X', range=[-1.15, 1.15], gridcolor='#1E293B', backgroundcolor='#050811'),
                    yaxis=dict(title='Y', range=[-1.15, 1.15], gridcolor='#1E293B', backgroundcolor='#050811'),
                    zaxis=dict(title='Z', range=[-0.2, 1.15], gridcolor='#1E293B', backgroundcolor='#050811'),
                    aspectmode='cube',
                    camera=dict(eye=dict(x=1.65, y=1.65, z=1.25))
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with col_arr:
            st.markdown("#### Array Phase Excitation")
            gx, gy = np.meshgrid(np.arange(Nx), np.arange(Ny))
            phase_deg = (360 * d_lam * (
                gx * np.sin(np.deg2rad(theta0)) * np.cos(np.deg2rad(phi0)) +
                gy * np.sin(np.deg2rad(theta0)) * np.sin(np.deg2rad(phi0))
            )) % 360

            fig_geom = go.Figure(data=[
                go.Scatter3d(
                    x=gx.flatten() * d_lam,
                    y=gy.flatten() * d_lam,
                    z=np.zeros(total_el),
                    mode='markers',
                    marker=dict(
                        size=10,
                        symbol='square',
                        color=phase_deg.flatten(),
                        colorscale='Jet',
                        cmin=0, cmax=360,
                        colorbar=dict(title="Phase (°)", thickness=12, tickfont=dict(color="#F8FAFC"))
                    )
                )
            ])
            fig_geom.update_layout(
                paper_bgcolor='#090E1A',
                height=280,
                margin=dict(l=0, r=0, t=5, b=0),
                scene=dict(
                    xaxis=dict(title='x/λ', gridcolor='#1E293B', backgroundcolor='#050811'),
                    yaxis=dict(title='y/λ', gridcolor='#1E293B', backgroundcolor='#050811'),
                    zaxis=dict(visible=False),
                    camera=dict(eye=dict(x=1.3, y=1.3, z=1.6))
                )
            )
            st.plotly_chart(fig_geom, use_container_width=True)

            lam_mm = 300.0 / freq_ghz
            span_x = round((Nx - 1) * d_lam * lam_mm / 1000, 3)
            span_y = round((Ny - 1) * d_lam * lam_mm / 1000, 3)
            df_specs = pd.DataFrame({
                "Parameter": ["Wavelength (λ)", "Aperture Size", "FNBW", "Polarization"],
                "Value": [f"{lam_mm:.2f} mm", f"{span_x}m × {span_y}m", f"{round(hpbw*2.2, 1)}°", "Linear / Dual"]
            })
            st.dataframe(df_specs, hide_index=True, use_container_width=True)

    # -----------------------------------------------------
    # VIEW 2: 2D CUTS & POLAR PATTERNS
    # -----------------------------------------------------
    elif nav == "2D & Polar":
        angles = np.linspace(-90, 90, 721)
        rad = np.deg2rad(angles)
        wx = get_taper_weights(Nx, taper)
        psi = 2 * np.pi * d_lam * (np.sin(rad) - np.sin(np.deg2rad(theta0)))
        af_el = np.abs(np.sum([wx[m] * np.exp(1j * m * psi) for m in range(Nx)], axis=0))
        af_el_db = 20 * np.log10(np.maximum(af_el / np.max(af_el), 1e-3))

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Elevation Cut (dB)")
            fig_cut = go.Figure(go.Scatter(
                x=angles, y=af_el_db, mode='lines',
                line=dict(color='#00E5FF', width=2.8),
                fill='tozeroy', fillcolor='rgba(0, 229, 255, 0.12)'
            ))
            fig_cut.update_layout(
                paper_bgcolor='#090E1A', plot_bgcolor='#050811', height=430,
                xaxis=dict(title="Angle θ (°)", range=[-90, 90], gridcolor='#1E293B'),
                yaxis=dict(title="Gain (dB)", range=[-45, 2], gridcolor='#1E293B'),
                margin=dict(l=40, r=20, t=20, b=40)
            )
            st.plotly_chart(fig_cut, use_container_width=True)

        with c_right:
            st.markdown("#### Polar Radiation Pattern")
            fig_polar = go.Figure(go.Scatterpolar(
                r=af_el_db + 45, theta=angles, mode='lines',
                line=dict(color='#38BDF8', width=2.8),
                fill='toself', fillcolor='rgba(56, 189, 248, 0.16)'
            ))
            fig_polar.update_layout(
                paper_bgcolor='#090E1A', height=430,
                polar=dict(
                    bgcolor='#050811',
                    radialaxis=dict(range=[0, 45], tickvals=[15, 30, 45], ticktext=['-30dB', '-15dB', '0dB'], gridcolor='#1E293B'),
                    angularaxis=dict(direction="clockwise", rotation=90, gridcolor='#1E293B')
                ),
                margin=dict(l=30, r=30, t=30, b=30)
            )
            st.plotly_chart(fig_polar, use_container_width=True)

    # -----------------------------------------------------
    # VIEW 3: SPECTRUM, WATERFALL & LINK BUDGET
    # -----------------------------------------------------
    elif nav == "Spectrum & Link":
        col_ctrl, col_spec = st.columns([1.0, 2.0])
        with col_ctrl:
            st.markdown("#### Link Parameters")
            tx_pwr = st.slider("Tx Power (dBm)", 0, 50, 30)
            rx_gain = st.slider("Rx Gain (dBi)", 0, 40, 18)
            dist_km = st.slider("Distance (km)", 0.1, 30.0, 2.5, 0.1)

            fspl = 92.45 + 20 * np.log10(freq_ghz) + 20 * np.log10(dist_km)
            pr_dbm = tx_pwr + dir_dbi + rx_gain - fspl

            st.metric("Path Loss (FSPL)", f"{fspl:.1f} dB")
            st.metric("Received Power", f"{pr_dbm:.1f} dBm")
            st.metric("Status", "LOCKED" if pr_dbm > -85 else "WEAK")

        with col_spec:
            st.markdown("#### RF Spectrum & Waterfall")
            np.random.seed(int(freq_ghz * 10) + abs(theta0))
            f_axis = np.linspace(freq_ghz - 0.5, freq_ghz + 0.5, 350)
            carrier = (pr_dbm + 115) * np.exp(-((f_axis - freq_ghz) / 0.035) ** 2)
            psd = -115 + carrier + np.random.normal(0, 2.0, size=len(f_axis))

            fig_psd = go.Figure(go.Scatter(
                x=f_axis, y=psd, mode='lines',
                line=dict(color='#00E5FF', width=2),
                fill='tozeroy', fillcolor='rgba(0, 229, 255, 0.1)'
            ))
            fig_psd.update_layout(
                paper_bgcolor='#090E1A', plot_bgcolor='#050811', height=240,
                xaxis=dict(title="Frequency (GHz)", gridcolor='#1E293B'),
                yaxis=dict(title="Power (dBm)", range=[-125, -20], gridcolor='#1E293B'),
                margin=dict(l=40, r=15, t=15, b=35)
            )
            st.plotly_chart(fig_psd, use_container_width=True)

            wf = np.tile(psd, (25, 1)) + np.random.normal(0, 3.0, (25, len(f_axis)))
            fig_wf = go.Figure(go.Heatmap(z=wf, x=f_axis, colorscale='Jet', showscale=False))
            fig_wf.update_layout(
                paper_bgcolor='#090E1A', plot_bgcolor='#050811', height=210,
                xaxis=dict(title="Waterfall Time-Frequency (GHz)"),
                yaxis=dict(title="Frames"),
                margin=dict(l=40, r=15, t=10, b=35)
            )
            st.plotly_chart(fig_wf, use_container_width=True)
