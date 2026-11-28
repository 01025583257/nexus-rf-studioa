import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & CLEAN ENGINEERING THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS: Dark theme, Neon accents, High-contrast inputs (No white boxes)
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #070B14;
        color: #F1F5F9;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0D1322;
        border-right: 1px solid #1E293B;
    }
    
    /* Fix white input/metric boxes & make text crystal clear */
    div[data-testid="stMetric"] {
        background-color: #111827 !important;
        border: 1px solid #00E5FF44 !important;
        border-radius: 10px !important;
        padding: 15px !important;
        box-shadow: 0 4px 15px rgba(0, 229, 255, 0.08);
    }
    div[data-testid="stMetricLabel"] > div {
        color: #94A3B8 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #00E5FF !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
    }

    /* Selectbox, Number Inputs, and Text Boxes */
    .stSelectbox > div > div, .stNumberInput > div > div > input {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 8px !important;
    }
    
    /* Radio & Navigation Tabs */
    .stRadio > div {
        background-color: #111827;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    label, .stMarkdown p, h1, h2, h3, h4 {
        color: #F8FAFC !important;
    }

    /* Primary Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 50%, #8B5CF6 100%);
        color: #050811 !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        font-size: 1.05rem !important;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 20px rgba(0, 229, 255, 0.5);
    }
    
    /* Hide Streamlit default branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. SESSION STATE FOR NAVIGATION
# ---------------------------------------------------------
if "started" not in st.session_state:
    st.session_state.started = False

# ---------------------------------------------------------
# 3. HELPER FUNCTIONS: 3D ANTENNA & PHYSICS CALCULATIONS
# ---------------------------------------------------------
def create_auto_rotating_antenna():
    """Creates a realistic 3D Phased Array Antenna with continuous auto-rotation."""
    fig = go.Figure()

    # Base Ground Plane (Metallic Dark Plate)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 10), np.linspace(-2.5, 2.5, 10))
    gz = np.zeros_like(gx)
    fig.add_trace(go.Surface(
        x=gx, y=gy, z=gz,
        colorscale=[[0, '#1E293B'], [1, '#334155']],
        showscale=False,
        opacity=0.9,
        name="Ground Plane"
    ))

    # 4x4 Patch / Dipole Array Elements
    positions = np.linspace(-1.5, 1.5, 4)
    for x in positions:
        for y in positions:
            # Vertical feed pin
            fig.add_trace(go.Scatter3d(
                x=[x, x], y=[y, y], z=[0, 0.6],
                mode='lines',
                line=dict(color='#00E5FF', width=5),
                showlegend=False
            ))
            # Radiating Patch Element
            px = [x-0.25, x+0.25, x+0.25, x-0.25, x-0.25]
            py = [y-0.25, y-0.25, y+0.25, y+0.25, y-0.25]
            pz = [0.6]*5
            fig.add_trace(go.Scatter3d(
                x=px, y=py, z=pz,
                mode='lines',
                line=dict(color='#8B5CF6', width=4),
                showlegend=False
            ))

    # Simulated Main Beam Cone emerging from Array
    u = np.linspace(0, 2 * np.pi, 35)
    v = np.linspace(0, np.pi / 2.2, 25)
    U, V = np.meshgrid(u, v)
    R = 3.2 * (np.cos(V) ** 3)
    bx = R * np.sin(V) * np.cos(U)
    by = R * np.sin(V) * np.sin(U)
    bz = 0.6 + R * np.cos(V)

    fig.add_trace(go.Surface(
        x=bx, y=by, z=bz,
        colorscale=[[0, 'rgba(59,130,246,0.1)'], [0.5, 'rgba(139,92,246,0.45)'], [1, 'rgba(0,229,255,0.85)']],
        showscale=False,
        opacity=0.65,
        name="RF Main Lobe"
    ))

    # Animation frames for continuous 360-degree rotation
    frames = []
    for angle in np.linspace(0, 2 * np.pi, 60):
        cam_x = 4.8 * np.cos(angle)
        cam_y = 4.8 * np.sin(angle)
        frames.append(go.Frame(layout=dict(scene_camera=dict(eye=dict(x=cam_x, y=cam_y, z=2.4)))))

    fig.frames = frames

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=480,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            camera=dict(eye=dict(x=4.8, y=0, z=2.4))
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            visible=False,
            buttons=[dict(
                label="Play",
                method="animate",
                args=[None, dict(frame=dict(duration=50, redraw=True), fromcurrent=True, mode="immediate")]
            )]
        )]
    )
    return fig


def calculate_array_factor_3d(N, d_lambda, theta0_deg, phi0_deg):
    """Computes exact 3D Array Factor for a Uniform Linear/Planar Array."""
    theta = np.linspace(0, np.pi, 90)
    phi = np.linspace(0, 2 * np.pi, 120)
    THETA, PHI = np.meshgrid(theta, phi)

    theta0 = np.deg2rad(theta0_deg)
    phi0 = np.deg2rad(phi0_deg)

    # Progressive phase shift
    psi_x = 2 * np.pi * d_lambda * (np.sin(THETA) * np.cos(PHI) - np.sin(theta0) * np.cos(phi0))
    psi_y = 2 * np.pi * d_lambda * (np.sin(THETA) * np.sin(PHI) - np.sin(theta0) * np.sin(phi0))

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        af_x = np.where(np.abs(psi_x) < 1e-6, 1.0, np.sin(N * psi_x / 2) / (N * np.sin(psi_x / 2)))
        af_y = np.where(np.abs(psi_y) < 1e-6, 1.0, np.sin(N * psi_y / 2) / (N * np.sin(psi_y / 2)))

    AF = np.abs(af_x * af_y)
    AF_norm = AF / np.max(AF)

    # Spherical to Cartesian
    X = AF_norm * np.sin(THETA) * np.cos(PHI)
    Y = AF_norm * np.sin(THETA) * np.sin(PHI)
    Z = AF_norm * np.cos(THETA)

    return X, Y, Z, AF_norm, theta, AF


# ---------------------------------------------------------
# 4. LANDING PAGE (AUTO-ROTATING 3D ANTENNA)
# ---------------------------------------------------------
if not st.session_state.started:
    col1, col2 = st.columns([1.1, 1.2], vertical_alignment="center")
    
    with col1:
        st.markdown("<h3 style='color:#00E5FF; letter-spacing: 3px; margin-bottom:0;'>RF SIMULATION SUITE</h3>", unsafe_allow_html=True)
        st.markdown("<h1 style='font-size: 3.6rem; font-weight: 800; line-height: 1.1; margin-top:5px;'>NEXUS <span style='color:#3B82F6;'>RF</span></h1>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:1.15rem; margin: 20px 0 30px 0;'>Interactive 3D Phased Array Beamforming, Radiation Pattern Analysis, and RF Link Budget Engineering Workstation.</p>", unsafe_allow_html=True)
        
        if st.button("START STUDIO  ➔"):
            st.session_state.started = True
            st.rerun()

    with col2:
        fig_intro = create_auto_rotating_antenna()
        st.plotly_chart(fig_intro, use_container_width=True, config={'displayModeBar': False})

        st.components.v1.html("""
        <script>
            setTimeout(() => {
                const buttons = window.parent.document.querySelectorAll('.updatemenu-button');
                if (buttons.length > 0) buttons[0].dispatchEvent(new MouseEvent('click'));
            }, 600);
        </script>
        """, height=0)

# ---------------------------------------------------------
# 5. MAIN WORKSPACE (SEPARATE MODULES, LIVE 3D CONTROLS)
# ---------------------------------------------------------
else:
    with st.sidebar:
        st.markdown("<h2 style='color:#00E5FF; margin-bottom:0;'>NEXUS RF</h2>", unsafe_allow_html=True)
        st.caption("Antenna & Beamforming Lab")
        st.divider()
        
        module = st.radio(
            "WORKBENCH MODULES",
            [
                "1. 3D Beamforming & Steering",
                "2. 2D Polar & Null Analysis",
                "3. RF Link Budget & Friis"
            ]
        )
        
        st.divider()
        if st.button("⬅ Back to Home"):
            st.session_state.started = False
            st.rerun()

    # =====================================================
    # MODULE 1: 3D BEAMFORMING & STEERING
    # =====================================================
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
            X, Y, Z, AF_norm, _, _ = calculate_array_factor_3d(N, d_lambda, theta0, phi0)
            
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

    # =====================================================
    # MODULE 2: 2D POLAR & NULL ANALYSIS
    # =====================================================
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

    # =====================================================
    # MODULE 3: RF LINK BUDGET & FRIIS
    # =====================================================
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
