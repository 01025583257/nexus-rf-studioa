import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & HIGH-IMPACT ENGINEERING THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="NEXUS RF | Antenna & Beamforming Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Deep Space Engineering Background with subtle radial glow */
    .stApp {
        background: radial-gradient(circle at 75% 40%, #0F1E3A 0%, #070B14 65%);
        color: #F1F5F9;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid #1E293B;
    }
    
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #111827 !important;
        border: 1px solid #00E5FF55 !important;
        border-radius: 12px !important;
        padding: 16px !important;
        box-shadow: 0 4px 20px rgba(0, 229, 255, 0.1);
    }
    div[data-testid="stMetricLabel"] > div {
        color: #94A3B8 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #00E5FF !important;
        font-size: 1.65rem !important;
        font-weight: 800 !important;
    }

    /* Inputs & Selectboxes */
    .stSelectbox > div > div, .stNumberInput > div > div > input {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 8px !important;
    }
    
    /* Radio & Navigation */
    .stRadio > div {
        background-color: #111827;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    label, .stMarkdown p, h1, h2, h3, h4 {
        color: #F8FAFC !important;
    }

    /* Feature Badges on Landing Page */
    .spec-card {
        background: rgba(17, 24, 39, 0.75);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-left: 4px solid #00E5FF;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
        backdrop-filter: blur(8px);
    }
    .spec-title {
        color: #00E5FF;
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 3px;
    }
    .spec-desc {
        color: #CBD5E1;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Primary Launch Button */
    .stButton > button {
        background: linear-gradient(90deg, #00E5FF 0%, #3B82F6 50%, #8B5CF6 100%);
        color: #030712 !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.75rem 2.4rem !important;
        font-size: 1.1rem !important;
        letter-spacing: 0.5px;
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.35);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 0 35px rgba(0, 229, 255, 0.65);
    }
    
    /* Hide Streamlit default UI */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. SESSION STATE
# ---------------------------------------------------------
if "started" not in st.session_state:
    st.session_state.started = False

# ---------------------------------------------------------
# 3. REALISTIC 3D PHASED ARRAY ANTENNA & PHYSICS
# ---------------------------------------------------------
def create_realistic_3d_antenna():
    """Builds a detailed, large-scale 3D AESA Radar / Phased Array Antenna with continuous auto-rotation."""
    fig = go.Figure()

    # 1. Heavy Metallic Chassis / Heat Sink Base
    bx, by = np.meshgrid(np.linspace(-3.2, 3.2, 15), np.linspace(-3.2, 3.2, 15))
    bz_bottom = np.full_like(bx, -0.35)
    bz_top = np.zeros_like(bx)
    
    fig.add_trace(go.Surface(
        x=bx, y=by, z=bz_top,
        colorscale=[[0, '#0F172A'], [0.5, '#1E293B'], [1, '#334155']],
        showscale=False,
        opacity=0.95
    ))

    # Golden RF Shielding Frame Border
    frame_coords = [
        [-3.2, -3.2, 0.02], [3.2, -3.2, 0.02], [3.2, 3.2, 0.02],
        [-3.2, 3.2, 0.02], [-3.2, -3.2, 0.02]
    ]
    fx, fy, fz = zip(*frame_coords)
    fig.add_trace(go.Scatter3d(
        x=fx, y=fy, z=fz,
        mode='lines',
        line=dict(color='#38BDF8', width=6),
        showlegend=False
    ))

    # 2. 6x6 High-Precision Patch & Dipole Array Elements
    grid_pos = np.linspace(-2.3, 2.3, 6)
    for x in grid_pos:
        for y in grid_pos:
            # Coaxial Copper/Gold Feed Pin
            fig.add_trace(go.Scatter3d(
                x=[x, x], y=[y, y], z=[0, 0.55],
                mode='lines',
                line=dict(color='#F59E0B', width=5),
                showlegend=False
            ))
            # Square Microstrip Patch Radiator
            s = 0.26
            px = [x-s, x+s, x+s, x-s, x-s]
            py = [y-s, y-s, y+s, y+s, y-s]
            pz = [0.55]*5
            fig.add_trace(go.Scatter3d(
                x=px, y=py, z=pz,
                mode='lines',
                line=dict(color='#00E5FF', width=5),
                showlegend=False
            ))
            # Crossed Dipole Arms on top
            fig.add_trace(go.Scatter3d(
                x=[x-0.32, x+0.32, None, x, x],
                y=[y, y, None, y-0.32, y+0.32],
                z=[0.75, 0.75, None, 0.75, 0.75],
                mode='lines',
                line=dict(color='#A855F7', width=4),
                showlegend=False
            ))

    # 3. Electromagnetic Wavefront Rings (Propagating RF Energy)
    theta_ring = np.linspace(0, 2*np.pi, 60)
    for idx, (r_ring, z_ring, op) in enumerate([(0.9, 1.6, 0.8), (1.5, 2.6, 0.55), (2.2, 3.7, 0.35)]):
        rx = r_ring * np.cos(theta_ring)
        ry = r_ring * np.sin(theta_ring)
        rz = np.full_like(rx, z_ring)
        fig.add_trace(go.Scatter3d(
            x=rx, y=ry, z=rz,
            mode='lines',
            line=dict(color='#00E5FF', width=4),
            opacity=op,
            showlegend=False
        ))

    # 4. Sculpted Main Radiation Lobe + Side Lobes
    u = np.linspace(0, 2 * np.pi, 45)
    v = np.linspace(0, np.pi / 2, 35)
    U, V = np.meshgrid(u, v)
    # Realistic pattern with main beam and subtle sidelobe ripple
    R = 3.8 * (np.abs(np.cos(V))**4 + 0.18 * np.abs(np.sin(3*V)))
    lx = R * np.sin(V) * np.cos(U)
    ly = R * np.sin(V) * np.sin(U)
    lz = 0.75 + R * np.cos(V)

    fig.add_trace(go.Surface(
        x=lx, y=ly, z=lz,
        colorscale=[
            [0.0, 'rgba(30, 58, 138, 0.05)'],
            [0.4, 'rgba(139, 92, 246, 0.35)'],
            [0.8, 'rgba(59, 130, 246, 0.65)'],
            [1.0, 'rgba(0, 229, 255, 0.9)']
        ],
        showscale=False,
        opacity=0.6
    ))

    # Continuous Smooth 360° Camera Orbit Frames
    frames = []
    num_frames = 72
    for i in range(num_frames):
        angle = 2 * np.pi * i / num_frames
        cam_x = 1.65 * np.cos(angle)
        cam_y = 1.65 * np.sin(angle)
        frames.append(go.Frame(
            layout=dict(scene_camera=dict(eye=dict(x=cam_x, y=cam_y, z=0.85)))
        ))

    fig.frames = frames

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=620,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=dict(visible=False, range=[-3.6, 3.6]),
            yaxis=dict(visible=False, range=[-3.6, 3.6]),
            zaxis=dict(visible=False, range=[-0.5, 4.8]),
            aspectmode='manual',
            aspectratio=dict(x=1.1, y=1.1, z=1.0),
            camera=dict(eye=dict(x=1.65, y=0.0, z=0.85))
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.5, y=0.02,
            xanchor="center",
            buttons=[dict(
                label="⟳ Auto-Rotate",
                method="animate",
                args=[None, dict(
                    frame=dict(duration=45, redraw=True),
                    fromcurrent=True,
                    transition=dict(duration=0),
                    mode="immediate"
                )]
            )]
        )]
    )
    return fig


def calculate_array_factor_3d(N, d_lambda, theta0_deg, phi0_deg):
    """Computes exact 3D Array Factor for a Uniform Planar Array."""
    theta = np.linspace(0, np.pi, 90)
    phi = np.linspace(0, 2 * np.pi, 120)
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

    return X, Y, Z, AF_norm, theta, AF


# ---------------------------------------------------------
# 4. LANDING PAGE (HERO VISUAL + AUTO-SPINNING 3D ARRAY)
# ---------------------------------------------------------
if not st.session_state.started:
    col1, col2 = st.columns([1.0, 1.35], vertical_alignment="center")
    
    with col1:
        st.markdown("<p style='color:#00E5FF; font-weight:700; letter-spacing: 3px; margin-bottom:4px;'>PHASED ARRAY & ELECTROMAGNETICS</p>", unsafe_allow_html=True)
