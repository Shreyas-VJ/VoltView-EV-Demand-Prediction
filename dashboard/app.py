from pathlib import Path
import json
import sys
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import DATA_DIR, MODEL_DIR, load_hourly_data
from src.predict import load_model, predict_demand

st.set_page_config(
    page_title="VoltView | EV Demand Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
BG = "#0D0A1B"
PANEL = "#17112B"
PANEL_2 = "#21183A"
TEXT = "#F4F0FF"
MUTED = "#B2A6CC"
CYAN = "#C084FC"
BLUE = "#8B5CF6"
GREEN = "#E879F9"
PURPLE = "#A78BFA"
GRID = "#382750"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#0D0A1B; --panel:#17112B; --panel2:#21183A; --text:#F4F0FF; --muted:#B2A6CC; --cyan:#C084FC; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 80% 0%, #281747 0%, #0D0A1B 48%, #090714 100%); color:var(--text); }
[data-testid="stHeader"] { background:rgba(8,17,31,.86); }
.block-container { max-width:1500px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] {
 background:radial-gradient(ellipse at 12% 2%,rgba(168,85,247,.22),transparent 34%),linear-gradient(165deg,#211538 0%,#140D24 48%,#0D0A1B 100%);
 border-right:1px solid rgba(91,139,184,.22);
}
[data-testid="stSidebar"] > div:first-child { padding:1.35rem 1rem 1rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:#EEE7FF; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
 color:#B7A4D9!important;font-size:.70rem!important;font-weight:800!important;
 letter-spacing:1.7px;text-transform:uppercase;margin:8px 0 12px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:7px; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
 padding:10px 12px;border:1px solid transparent;border-radius:12px;
 background:rgba(255,255,255,.018);transition:all .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
 background:rgba(192,132,252,.12);border-color:rgba(192,132,252,.28);transform:translateX(2px);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
 background:linear-gradient(100deg,rgba(139,92,246,.28),rgba(192,132,252,.16));
 border:1px solid rgba(192,132,252,.52);box-shadow:inset 3px 0 0 #C084FC,0 5px 18px rgba(0,0,0,.14);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p { color:#EEE7FF!important;font-size:.88rem;font-weight:600; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p { color:#fff!important;font-weight:750; }
[data-testid="stSidebar"] [data-testid="stRadio"] input { accent-color:#C084FC; }
.sidebar-brand {
 padding:17px 15px 19px;margin:0 0 25px;border-radius:17px;
 background:linear-gradient(135deg,rgba(31,65,98,.72),rgba(15,34,56,.42));
 border:1px solid rgba(87,155,198,.25);box-shadow:0 12px 30px rgba(0,0,0,.18);
}
.brand-row { display:flex;align-items:center;gap:10px; }
.brand-mark {
 display:flex;align-items:center;justify-content:center;width:38px;height:38px;border-radius:12px;
 font-size:1.35rem;background:linear-gradient(145deg,#C084FC,#8B5CF6);box-shadow:0 5px 18px rgba(255,132,73,.25);
}
.brand-name { color:#FBF8FF;font-family:'Space Grotesk',sans-serif;font-size:1.38rem;font-weight:700;letter-spacing:-.6px; }
.brand-tag { color:#C4A7F5;font-size:.64rem;font-weight:700;letter-spacing:1.45px;margin:9px 0 0 1px; }
.sidebar-model {
 margin-top:22px;padding:14px;border-radius:14px;
 background:linear-gradient(135deg,rgba(24,54,76,.75),rgba(14,30,48,.72));
 border:1px solid rgba(192,132,252,.28);
}
.sidebar-model-label { color:#B7A4D9;font-size:.64rem;font-weight:800;letter-spacing:1.5px;text-transform:uppercase; }
.sidebar-model-value { color:#E9A8FF;font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:700;margin-top:6px; }
.sidebar-footer { position:fixed;bottom:19px;color:#607B99;font-size:.62rem;letter-spacing:1px;font-weight:600; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#FBF8FF !important; letter-spacing:-.5px; }
h1 { font-size:2.25rem !important; font-weight:700 !important; }
h2 { font-size:1.45rem !important; font-weight:650 !important; }
h3 { font-size:1.08rem !important; font-weight:650 !important; }
p, label, .stMarkdown { color:#D8CDEB; }
small, .stCaption { color:var(--muted) !important; }
.hero { padding:26px 30px; border:1px solid #29445f; border-radius:20px; background:linear-gradient(115deg,rgba(43,26,70,.97),rgba(24,15,42,.95)); box-shadow:0 14px 40px rgba(0,0,0,.22); margin-bottom:24px; position:relative; overflow:hidden; }
.hero:before { content:""; position:absolute; width:260px;height:260px;right:10px;top:-135px;border:1px solid rgba(216,180,254,.24);border-radius:50%;box-shadow:0 0 0 24px rgba(192,132,252,.035),0 0 0 52px rgba(192,132,252,.025),0 0 70px rgba(168,85,247,.22); }
.hero:after { content:'⚡'; position:absolute; right:64px; top:15px; font-size:88px; opacity:.20; color:#E9D5FF;text-shadow:0 0 34px rgba(216,180,254,.55); }
.hero { background:radial-gradient(circle at 88% 45%,rgba(168,85,247,.24),transparent 27%),linear-gradient(115deg,rgba(43,26,70,.98),rgba(24,15,42,.96)); border-color:#51356F; }
.metric-card { background:linear-gradient(145deg,rgba(39,27,64,.98),rgba(22,16,39,.98)); border-color:#493365; }
.panel { background:linear-gradient(145deg,rgba(27,19,47,.92),rgba(19,14,34,.92)); border-color:#3B2A55; }
.sidebar-brand { background:linear-gradient(135deg,rgba(91,50,140,.34),rgba(31,20,52,.72)); border-color:rgba(192,132,252,.28); }
.brand-mark { background:linear-gradient(145deg,#D8B4FE,#9333EA); box-shadow:0 5px 22px rgba(168,85,247,.32); }
.brand-tag { color:#C4A7F5; }
.sidebar-model-value { color:#E9A8FF; }

.eyebrow { color:#D8B4FE; font-size:.76rem; text-transform:uppercase; letter-spacing:2px; font-weight:800; margin-bottom:8px; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; color:#FBF8FF; margin:0; }
.hero-sub { color:#C5B5E4; margin-top:8px; font-size:.96rem; }
.section-kicker { color:#D8B4FE; text-transform:uppercase; letter-spacing:1.5px; font-size:.72rem; font-weight:800; margin:22px 0 7px; }
.metric-card { background:linear-gradient(145deg,#14263D,#17112B); border:1px solid #45305F; border-radius:16px; padding:17px 19px; min-height:112px; box-shadow:0 8px 24px rgba(0,0,0,.16); }
.metric-label { color:#9FB3CC; font-size:.78rem; font-weight:600; margin-bottom:9px; }
.metric-value { color:#FBF8FF; font-family:'Space Grotesk',sans-serif; font-size:1.72rem; font-weight:700; line-height:1.15; }
.metric-note { color:#9886B8; font-size:.72rem; margin-top:7px; }
.panel { background:rgba(16,29,48,.78); border:1px solid #3B2A55; border-radius:17px; padding:18px 20px 10px; box-shadow:0 8px 24px rgba(0,0,0,.13); }
div[data-testid="stMetric"] { background:linear-gradient(145deg,#14263D,#17112B); border:1px solid #45305F; padding:16px 18px; border-radius:15px; }
div[data-testid="stMetric"] label { color:#C5B5E4 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#FBF8FF !important; font-family:'Space Grotesk',sans-serif; }
.stButton>button, .stFormSubmitButton>button, .stDownloadButton>button { background:linear-gradient(100deg,#8B5CF6,#D946EF); color:white; border:0; border-radius:10px; font-weight:700; padding:.62rem 1.2rem; }
.stButton>button:hover, .stFormSubmitButton>button:hover, .stDownloadButton>button:hover { border:0; filter:brightness(1.12); color:white; }
[data-testid="stSelectbox"] div, [data-testid="stDateInput"] input, [data-testid="stNumberInput"] input { background:#21183A; color:#F4F0FF; border-color:#5A4277; }
[data-testid="stDataFrame"] { border:1px solid #45305F; border-radius:12px; overflow:hidden; }
hr { border-color:#263B54; }
div[data-testid="stAlert"] { background:#24183D; border:1px solid #62418B; border-radius:12px; }
.visual-strip { display:flex;align-items:center;justify-content:space-between;gap:20px;margin:22px 0 10px;padding:22px 28px;border:1px solid #493365;border-radius:18px;background:radial-gradient(circle at 80% 50%,rgba(168,85,247,.20),transparent 28%),linear-gradient(110deg,#211538,#17112B);overflow:hidden; }
.visual-copy { max-width:520px; }.visual-kicker { color:#D8B4FE;font-size:.68rem;font-weight:800;letter-spacing:1.8px; }.visual-heading { color:#FBF8FF;font-family:'Space Grotesk',sans-serif;font-size:1.35rem;font-weight:700;margin:7px 0; }.visual-caption { color:#B7A4D9;font-size:.86rem;line-height:1.5; }.station-art { width:320px;max-width:42%;height:auto;filter:drop-shadow(0 8px 22px rgba(168,85,247,.18)); }
@media(max-width:700px){.visual-strip{padding:18px;}.station-art{max-width:38%;}}
.footer { color:#9886B8; font-size:.78rem; text-align:center; padding:22px 0 4px; }
/* Depth, glass and soft 3D lift */
.metric-card, .panel, div[data-testid="stMetric"] { transform:translateY(0); transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease; box-shadow:0 12px 26px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.055); }
.metric-card:hover, .panel:hover, div[data-testid="stMetric"]:hover { transform:translateY(-5px); border-color:rgba(216,180,254,.72); box-shadow:0 20px 38px rgba(91,33,182,.22), 0 7px 15px rgba(0,0,0,.25), inset 0 1px 0 rgba(255,255,255,.09); }
.hero, .visual-strip, .sidebar-brand { box-shadow:0 22px 45px rgba(0,0,0,.27), inset 0 1px 0 rgba(255,255,255,.07); }
.hero { transform:perspective(1100px) rotateX(.35deg); }
[data-testid="stPlotlyChart"] { border-radius:14px; }
</style>
""", unsafe_allow_html=True)

metrics_path = MODEL_DIR / "model_metrics.json"
model_path = MODEL_DIR / "best_model.joblib"
hourly_path = DATA_DIR / "hourly_demand.csv"

if not metrics_path.exists() or not model_path.exists() or not hourly_path.exists():
    st.markdown('<div class="hero"><div class="eyebrow">VoltView · EV intelligence</div><div class="hero-title">Charging Demand Analytics</div><div class="hero-sub">Your dashboard is waiting for the dataset and trained model.</div></div>', unsafe_allow_html=True)
    st.warning("The dataset and trained model are not ready yet.")
    st.code("python download_dataset.py\npython -m src.train_model\npython -m streamlit run dashboard/app.py", language="bash")
    st.stop()

with metrics_path.open("r", encoding="utf-8") as file:
    info = json.load(file)
hourly = load_hourly_data()
model = load_model()

st.sidebar.markdown(
    """<div class="sidebar-brand">
      <div class="brand-row"><div class="brand-mark">⚡</div><div class="brand-name">VoltView</div></div>
      <div class="brand-tag">EV DEMAND INTELLIGENCE</div>
    </div>""",
    unsafe_allow_html=True
)
page = st.sidebar.radio(
    "WORKSPACE",
    ["Overview", "3D Demand View", "Demand Prediction", "Model Evaluation", "Dataset Explorer"],
    label_visibility="visible"
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""<div class="sidebar-model">
      <div class="sidebar-model-label">Active model</div>
      <div class="sidebar-model-value">✦ &nbsp;{info['best_model']}</div>
    </div>""",
    unsafe_allow_html=True
)
st.sidebar.markdown(
    '<div class="sidebar-footer">ACADEMIC ML PROJECT&nbsp; · &nbsp;2026</div>',
    unsafe_allow_html=True
)

# ---------- Shared chart styling ----------
def style_chart(fig, height=390):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans", color="#B9C9DD", size=12),
        title=dict(font=dict(family="Space Grotesk", size=16, color="#F0F6FF"), x=0.02),
        margin=dict(l=18,r=18,t=55,b=24), hoverlabel=dict(bgcolor="#172B43", font_color="#FBF8FF"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color="#B2A6CC"))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color="#B2A6CC"))
    return fig

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

if page == "Overview":
    st.markdown('<div class="hero"><div class="eyebrow">EV intelligence platform</div><div class="hero-title">Charging Demand Overview</div><div class="hero-sub">Understand historical charging patterns and explore hourly energy demand across the network.</div></div>', unsafe_allow_html=True)
    ds = info["dataset"]
    st.markdown('<div class="section-kicker">Network at a glance</div>', unsafe_allow_html=True)
    cards = st.columns(4)
    with cards[0]: metric_card("RAW CHARGING SESSIONS", f"{ds['raw_rows']:,}", "Records in source dataset")
    with cards[1]: metric_card("USABLE SESSIONS", f"{ds['clean_sessions']:,}", "After data preparation")
    with cards[2]: metric_card("CHARGING STATIONS", f"{ds['stations']:,}", "Unique charger IDs")
    with cards[3]: metric_card("HOURLY RECORDS", f"{ds['hourly_records']:,}", "Charger-hour observations")
    best_metrics = info["metrics"][info["best_model"]]
    cards2 = st.columns(2)
    with cards2[0]: metric_card("BEST PERFORMING MODEL", info["best_model"], "Selected using lowest test MAE")
    with cards2[1]: metric_card("TEST MEAN ABSOLUTE ERROR", f"{best_metrics['MAE']:.2f} kWh", "Average absolute prediction error")

    st.markdown('<div class="section-kicker">Demand patterns</div>', unsafe_allow_html=True)
    trend = hourly.groupby("timestamp", as_index=False)["demand_kwh"].sum()
    fig = px.line(trend, x="timestamp", y="demand_kwh", labels={"timestamp":"Date and hour", "demand_kwh":"Energy demand (kWh)"}, title="Total hourly energy demand across charger locations")
    fig.update_traces(line=dict(color=CYAN, width=1.5), fill="tozeroy", fillcolor="rgba(192,132,252,.14)")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.plotly_chart(style_chart(fig, 430), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    by_hour = hourly.groupby("hour", as_index=False)["demand_kwh"].mean()
    fig_hour = px.bar(by_hour, x="hour", y="demand_kwh", labels={"hour":"Hour of day", "demand_kwh":"Average kWh per charger-hour"}, title="Average demand by hour")
    fig_hour.update_traces(marker_color=BLUE, marker_line_width=0, opacity=.9)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.plotly_chart(style_chart(fig_hour, 350), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    by_location = hourly.groupby("location", as_index=False)["demand_kwh"].mean().sort_values("demand_kwh", ascending=False)
    fig_loc = px.bar(by_location, x="location", y="demand_kwh", labels={"location":"Location category", "demand_kwh":"Average kWh per charger-hour"}, title="Average demand by location category")
    fig_loc.update_traces(marker_color=GREEN, marker_line_width=0, opacity=.9)
    fig_loc.update_layout(xaxis_tickangle=-25)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.plotly_chart(style_chart(fig_loc, 350), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    # Additional visual analytics: weekday/hour heatmap and charging mix.
    st.markdown('<div class="section-kicker">Charging rhythm & network mix</div>', unsafe_allow_html=True)
    heat_col, mix_col = st.columns([1.25, .85])
    with heat_col:
        heat = hourly.pivot_table(index="day_of_week", columns="hour", values="demand_kwh", aggfunc="mean")
        heat = heat.reindex(index=range(7), columns=range(24))
        heat.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        heat_fig = go.Figure(data=go.Heatmap(
            z=heat.values, x=[f"{h:02d}:00" for h in heat.columns], y=heat.index,
            colorscale=[[0, "#21183A"], [.45, "#7C3AED"], [1, "#F0ABFC"]],
            colorbar=dict(title="kWh", tickfont=dict(color="#C5B5E4")),
            hovertemplate="%{y} · %{x}<br>Average demand: %{z:.2f} kWh<extra></extra>"
        ))
        heat_fig.update_layout(title="Demand intensity · day vs hour", xaxis_title="Hour of day", yaxis_title="Day of week")
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.plotly_chart(style_chart(heat_fig, 370), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with mix_col:
        mix = hourly.groupby("charger_type", dropna=False).size().reset_index(name="records")
        mix["charger_type"] = mix["charger_type"].fillna("Unknown").astype(str)
        mix_fig = px.pie(mix, names="charger_type", values="records", hole=.68,
                         title="Hourly records by charger type",
                         color_discrete_sequence=["#A78BFA", "#C084FC", "#E879F9", "#8B5CF6", "#6D28D9"])
        mix_fig.update_traces(textposition="outside", textfont_color="#EDE4FF", marker=dict(line=dict(color="#17112B", width=3)))
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.plotly_chart(style_chart(mix_fig, 370), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # A small visual dashboard strip makes the overview feel like a product workspace.
    st.markdown("""<div class="visual-strip">
      <div class="visual-copy"><div class="visual-kicker">SMARTER ENERGY INSIGHTS</div><div class="visual-heading">See the pulse of every charging hour.</div><div class="visual-caption">Explore peak periods, compare charger categories and use model estimates to support better capacity planning.</div></div>
      <svg class="station-art" viewBox="0 0 360 150" role="img" aria-label="Illustration of an electric vehicle connected to a charging station">
        <defs><linearGradient id="plug" x1="0" x2="1"><stop stop-color="#C084FC"/><stop offset="1" stop-color="#F0ABFC"/></linearGradient></defs>
        <circle cx="275" cy="72" r="62" fill="none" stroke="#A78BFA" stroke-opacity=".20" stroke-width="2"/><circle cx="275" cy="72" r="46" fill="none" stroke="#C084FC" stroke-opacity=".22" stroke-width="2"/>
        <rect x="244" y="22" width="43" height="91" rx="10" fill="#2B1B45" stroke="#C084FC" stroke-width="2"/><rect x="253" y="33" width="25" height="34" rx="4" fill="#130D23" stroke="#A78BFA"/><path d="M266 38l-7 14h7l-3 9 11-16h-7l3-7z" fill="url(#plug)"/><path d="M287 77c28 0 24 35 5 35h-9" fill="none" stroke="#C084FC" stroke-width="4" stroke-linecap="round"/>
        <path d="M35 105h195l-13-33c-3-8-10-13-19-13H91c-9 0-16 5-20 13l-13 33z" fill="#342052" stroke="#C4A7F5" stroke-width="2"/><path d="M79 73h113l10 25H68z" fill="#A78BFA" fill-opacity=".28"/><circle cx="85" cy="108" r="13" fill="#120D20" stroke="#D8B4FE" stroke-width="4"/><circle cx="190" cy="108" r="13" fill="#120D20" stroke="#D8B4FE" stroke-width="4"/><path d="M107 87h35" stroke="#F0ABFC" stroke-width="3" stroke-linecap="round"/><path d="M12 132h215" stroke="#A78BFA" stroke-opacity=".35" stroke-width="2" stroke-linecap="round"/>
      </svg></div>""", unsafe_allow_html=True)

    st.info("This project estimates energy demand from historical sessions. It does not measure live charger occupancy, queue length or real-time availability.")

elif page == "3D Demand View":
    st.markdown('<div class="hero"><div class="eyebrow">Immersive analytics · 3D workspace</div><div class="hero-title">Explore Demand in Three Dimensions</div><div class="hero-sub">Rotate, zoom and inspect how hourly charging demand changes across days and charger categories.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">3D demand landscape</div>', unsafe_allow_html=True)
    surface_data = hourly.pivot_table(index="day_of_week", columns="hour", values="demand_kwh", aggfunc="mean")
    surface_data = surface_data.reindex(index=range(7), columns=range(24))
    surface_data = surface_data.interpolate(axis=0, limit_direction="both").interpolate(axis=1, limit_direction="both").fillna(0)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    surface = go.Figure(data=[go.Surface(
        x=list(range(24)), y=day_names, z=surface_data.values,
        colorscale=[[0, "#21183A"], [.25, "#6D28D9"], [.58, "#A855F7"], [.82, "#D8B4FE"], [1, "#F5D0FE"]],
        colorbar=dict(title=dict(text="kWh", font=dict(color="#D8CDEB")), tickfont=dict(color="#D8CDEB")),
        contours={"z": {"show": True, "usecolormap": True, "project_z": True}},
        hovertemplate="Day: %{y}<br>Hour: %{x}:00<br>Average demand: %{z:.2f} kWh<extra></extra>"
    )])
    surface.update_layout(
        template="plotly_dark", height=610,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#EDE4FF"),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Hour of day", backgroundcolor="#17112B", gridcolor="#493365", zerolinecolor="#7C3AED", tickmode="linear", dtick=2),
            yaxis=dict(title="Day of week", backgroundcolor="#17112B", gridcolor="#493365", zerolinecolor="#7C3AED"),
            zaxis=dict(title="Average demand (kWh)", backgroundcolor="#17112B", gridcolor="#493365", zerolinecolor="#7C3AED"),
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.05)),
            aspectratio=dict(x=1.7, y=1, z=.72)
        ), margin=dict(l=0, r=0, t=28, b=0)
    )
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.plotly_chart(surface, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})
    st.markdown('</div>', unsafe_allow_html=True)
    st.caption("Tip: drag to rotate the surface, scroll to zoom, and hover over the surface to inspect hourly average demand.")

    st.markdown('<div class="section-kicker">3D charging-session pattern cloud</div>', unsafe_allow_html=True)
    scatter_data = hourly.copy()
    if len(scatter_data) > 2500:
        scatter_data = scatter_data.sample(2500, random_state=42)
    scatter_data["charger_type"] = scatter_data["charger_type"].fillna("Unknown").astype(str)
    scatter = px.scatter_3d(
        scatter_data, x="hour", y="day_of_week", z="demand_kwh", color="charger_type",
        hover_data={"location": True, "timestamp": True}, opacity=.76,
        color_discrete_sequence=["#C084FC", "#E879F9", "#8B5CF6", "#F0ABFC", "#A78BFA"],
        labels={"hour":"Hour of day", "day_of_week":"Day of week (0=Mon)", "demand_kwh":"Energy demand (kWh)", "charger_type":"Charger type"},
        title="Each point represents one charger-hour observation"
    )
    scatter.update_traces(marker=dict(size=3.5, line=dict(width=0)))
    scatter.update_layout(
        template="plotly_dark", height=590,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#EDE4FF"),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Hour", backgroundcolor="#17112B", gridcolor="#493365"),
            yaxis=dict(title="Day", backgroundcolor="#17112B", gridcolor="#493365"),
            zaxis=dict(title="Demand (kWh)", backgroundcolor="#17112B", gridcolor="#493365"),
            camera=dict(eye=dict(x=1.6, y=1.45, z=1.0)),
            aspectratio=dict(x=1.35, y=1, z=.85)
        ), margin=dict(l=0, r=0, t=55, b=0), legend=dict(bgcolor="rgba(20,10,35,.55)")
    )
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.plotly_chart(scatter, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})
    st.markdown('</div>', unsafe_allow_html=True)
    st.info("These are interactive 3D analytical views of the historical dataset. They do not represent live station locations or real-time charger occupancy.")

elif page == "Demand Prediction":
    st.markdown('<div class="hero"><div class="eyebrow">Machine learning · Forecast workspace</div><div class="hero-title">Predict Charging Demand</div><div class="hero-sub">Configure a charger and time period to estimate hourly energy demand in kWh.</div></div>', unsafe_allow_html=True)
    ds = info["dataset"]
    locations = ds.get("locations") or sorted(hourly["location"].dropna().unique().tolist())
    charger_types = ds.get("charger_types") or sorted(hourly["charger_type"].dropna().unique().tolist())
    acdc_types = ds.get("ac_dc_types") or sorted(hourly["ac_dc"].dropna().unique().tolist())
    st.markdown('<div class="section-kicker">Prediction inputs</div>', unsafe_allow_html=True)
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        date_value = col1.date_input("Prediction date", value=pd.Timestamp.today().date())
        hour = col2.selectbox("Hour of day", list(range(24)), index=18, format_func=lambda x: f"{x:02d}:00")
        location = col3.selectbox("Charger location", locations)
        col4, col5, col6 = st.columns(3)
        charger_type = col4.selectbox("Charger type", charger_types)
        ac_dc = col5.selectbox("Power type", acdc_types)
        default_capacity = float(ds.get("median_capacity", 7.0))
        capacity = col6.number_input("Charger capacity (kW)", min_value=1.0, max_value=500.0, value=max(1.0, min(500.0, default_capacity)), step=1.0)
        submitted = st.form_submit_button("⚡  Generate demand estimate", type="primary", use_container_width=True)
    if submitted:
        prediction = predict_demand(model, date_value, hour, location, charger_type, ac_dc, capacity)
        st.markdown('<div class="section-kicker">Prediction result</div>', unsafe_allow_html=True)
        metric_card("ESTIMATED HOURLY ENERGY DEMAND", f"{prediction:.2f} kWh", f"{date_value} · {hour:02d}:00 · {location}")
        st.caption("Model estimate for one charger-hour, based on historical patterns in the selected dataset.")
        subset = hourly[hourly["location"].astype(str) == str(location)]
        if not subset.empty:
            benchmark = subset[subset["hour"] == int(hour)]["demand_kwh"]
            if not benchmark.empty:
                st.metric("Historical average for this location and hour", f"{benchmark.mean():.2f} kWh")
        if prediction <= 0:
            st.warning("The model returned zero demand. This can occur for sparse categories or low-activity periods.")

elif page == "Model Evaluation":
    st.markdown('<div class="hero"><div class="eyebrow">Model performance</div><div class="hero-title">Model Evaluation Centre</div><div class="hero-sub">Regression performance plus a high-demand classification view derived from the model predictions.</div></div>', unsafe_allow_html=True)

    best = info["best_model"]
    best_metrics = info["metrics"][best]

    st.markdown('<div class="section-kicker">Regression performance</div>', unsafe_allow_html=True)
    reg_cols = st.columns(3)
    with reg_cols[0]:
        metric_card("MEAN ABSOLUTE ERROR", f"{best_metrics['MAE']:.3f} kWh", "Lower is better")
    with reg_cols[1]:
        metric_card("ROOT MEAN SQUARED ERROR", f"{best_metrics['RMSE']:.3f} kWh", "Lower is better")
    with reg_cols[2]:
        metric_card("R² SCORE", f"{best_metrics['R2']:.3f}", "Variance explained")

    comparison = pd.DataFrame(info["metrics"]).T.reset_index(names="Model")
    st.dataframe(comparison.style.format({"MAE":"{:.3f}", "RMSE":"{:.3f}", "R2":"{:.3f}"}), use_container_width=True, hide_index=True)
    chart = px.bar(comparison, x="Model", y="MAE", title="Mean Absolute Error · lower is better",
                   labels={"MAE":"MAE (kWh)"}, text_auto=".2f", color="Model",
                   color_discrete_sequence=[CYAN, BLUE, PURPLE])
    chart.update_traces(textfont_color="#FBF8FF")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.plotly_chart(style_chart(chart, 350), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-kicker">High-demand classification metrics</div>', unsafe_allow_html=True)
    cls = info.get("classification_metrics")
    if not cls:
        st.warning("Classification metrics are not available yet. Retrain the models using the updated training script.")
    else:
        st.caption(
            f"High demand is defined as hourly demand at or above the training-set 75th percentile "
            f"({cls['demand_threshold_kwh']:.2f} kWh). The regression model's predicted kWh is used "
            f"as the continuous score for identifying high-demand hours."
        )
        values = [
            ("ACCURACY", cls.get("accuracy")),
            ("PRECISION", cls.get("precision")),
            ("RECALL / SENSITIVITY", cls.get("recall")),
            ("SPECIFICITY", cls.get("specificity")),
            ("F1 SCORE", cls.get("f1_score")),
            ("ROC AUC", cls.get("roc_auc")),
        ]
        metric_cols = st.columns(3)
        for idx, (label, value) in enumerate(values):
            with metric_cols[idx % 3]:
                shown = "N/A" if value is None else f"{value * 100:.2f}%"
                metric_card(label, shown, "Test-set score")

        left, right = st.columns([1, 1.15])
        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Confusion matrix**")
            cm = cls["confusion_matrix"]
            matrix = go.Figure(data=go.Heatmap(
                z=cm, x=["Predicted normal", "Predicted high"],
                y=["Actual normal", "Actual high"],
                colorscale=[[0, "#21183A"], [0.5, "#7C3AED"], [1, "#E879F9"]],
                text=cm, texttemplate="%{text}", textfont={"size": 18, "color": "#FBF8FF"},
                showscale=False
            ))
            matrix.update_layout(
                template="plotly_dark", height=340,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font={"family":"DM Sans", "color":"#EEE7FF"},
                margin=dict(l=12, r=12, t=20, b=20)
            )
            st.plotly_chart(matrix, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**ROC curve**")
            roc = cls.get("roc_curve")
            if roc and cls.get("roc_auc") is not None:
                roc_fig = go.Figure()
                roc_fig.add_trace(go.Scatter(
                    x=roc["fpr"], y=roc["tpr"], mode="lines",
                    name=f"Model (AUC = {cls['roc_auc']:.3f})",
                    line=dict(color=CYAN, width=3), fill="tozeroy",
                    fillcolor="rgba(192,132,252,.14)"
                ))
                roc_fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                    line=dict(color="#A99ABD", width=1.5, dash="dash")
                ))
                roc_fig.update_layout(
                    template="plotly_dark", height=340,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"family":"DM Sans", "color":"#EEE7FF"},
                    xaxis_title="False positive rate", yaxis_title="True positive rate",
                    xaxis=dict(range=[0, 1], gridcolor=GRID),
                    yaxis=dict(range=[0, 1], gridcolor=GRID),
                    margin=dict(l=18, r=18, t=20, b=30),
                    legend=dict(bgcolor="rgba(0,0,0,0)")
                )
                st.plotly_chart(roc_fig, use_container_width=True)
            else:
                st.info("ROC AUC cannot be calculated because the test set contains only one class.")
            st.markdown('</div>', unsafe_allow_html=True)

        st.caption(
            f"Test classification counts — TN: {cls['confusion_matrix'][0][0]}, "
            f"FP: {cls['confusion_matrix'][0][1]}, "
            f"FN: {cls['confusion_matrix'][1][0]}, "
            f"TP: {cls['confusion_matrix'][1][1]}."
        )
        st.info(
            "Interpretation: these classification metrics evaluate whether the model can flag high-demand "
            "charger-hours. They are additional threshold-based metrics; the underlying project remains a "
            "regression task that predicts energy demand in kWh."
        )

    st.markdown('<div class="section-kicker">Evaluation setup</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Training rows", f"{info['train_rows']:,}")
    b.metric("Test rows", f"{info['test_rows']:,}")
    c.metric("Selected model", best)
    st.caption(f"Chronological test period: {info['test_start']} to {info['test_end']}")

elif page == "Dataset Explorer":
    st.markdown('<div class="hero"><div class="eyebrow">Data workspace</div><div class="hero-title">Explore the Prepared Dataset</div><div class="hero-sub">Filter charger-hour observations and export the processed data for further analysis.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Dataset filters</div>', unsafe_allow_html=True)
    locations = ["All"] + sorted(hourly["location"].dropna().astype(str).unique().tolist())
    selected = st.selectbox("Filter by location category", locations)
    view = hourly if selected == "All" else hourly[hourly["location"].astype(str) == selected]
    st.metric("Rows in current view", f"{len(view):,}")
    st.dataframe(view.head(500), use_container_width=True, hide_index=True)
    st.download_button("⬇  Download prepared hourly CSV", data=view.to_csv(index=False).encode("utf-8"), file_name="hourly_demand_export.csv", mime="text/csv")

st.markdown('<div class="footer">VOLTView · EV CHARGING DEMAND PREDICTION · POWERED BY PYTHON & SCIKIT-LEARN</div>', unsafe_allow_html=True)
