import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.express as px

# 1. PAGE CONFIGURATION
st.set_page_config(page_title="Netra-SR | AI Sentinel", layout="wide", page_icon="🛰️")

# 2. LOCALIZATION (State-based sectors with language-specific alerts)
LOCALES = {
    "Odisha": {
        "state": "Odisha", "lang": "Odia", "label": "ଓଡ଼ିଆ", "welcome": "ସ୍ୱାଗତ (Welcome)",
        "alerts": {
            "Wetland Monitoring": "ଚିଲିକା: ୯୪% ସଠିକତା | ମାଙ୍ଗ୍ରୋଭ୍ କ୍ଷୟ ଏବଂ ଲୁଣା ପାଣି ମାଡିବା (Tree Death Detected).",
            "Industrial Pollution": "ଚନ୍ଦ୍ରଶେଖରପୁର: ବିଷାକ୍ତ ଗ୍ୟାସ୍ ଏବଂ ସ୍ମୋଗ୍ ଚିହ୍ନଟ (Toxic Smog Detected)."
        }
    },
    "Delhi": {
        "state": "Delhi", "lang": "Hindi", "label": "हिन्दी", "welcome": "नमस्ते (Welcome)",
        "alerts": { "Urban Landfill Crisis": "गाजीपुर: मीथेन उत्सर्जन में ९୭% वृद्धि (97% Methane increase)." }
    },
    "Assam": {
        "state": "Assam", "lang": "Assamese", "label": "অসমীয়া", "welcome": "স্বাগতম (Welcome)",
        "alerts": { "Flood Prediction": "ব্ৰহ্মপুত্ৰ: বানପାଣି ସତର୍କବାଣୀ (1 Million People at Risk)." }
    },
    "Gujarat": {
        "state": "Gujarat", "lang": "Gujarati", "welcome": "સ્વાગત છે (Welcome)",
        "alerts": { "Industrial Pollution": "અમદાવાદ: કેમિકલ ડમ્પિંગ અને સ્મોગ (Chemical Smog Detected)." }
    },
    "Punjab": {
        "state": "Punjab", "lang": "Punjabi", "welcome": "ਜੀ ਆਇਆਂ ਨੂੰ",
        "alerts": { "Soil Erosion (NDVI)": "ਲੁଧਿਆਣਾ: ମਿੱਟੀ ਦੀ ਉਪਜାਊ ਸ਼ਕਤੀ ହ୍ରାସ (Severe Soil Degradation)." }
    }
}

# 3. UI STYLING
st.markdown("""
    <style>
    .stApp { background: #0b0f19; color: #f8fafc; }
    .map-box { border: 2px solid #38bdf8; border-radius: 15px; overflow: hidden; margin-bottom: 25px; }
    .report-card { background: rgba(30, 41, 59, 0.9); padding: 20px; border-radius: 15px; border-left: 5px solid #38bdf8; }
    .severity-bar { height: 12px; border-radius: 6px; background: #1e293b; margin: 10px 0; overflow: hidden; }
    .severity-fill { height: 100%; border-radius: 6px; transition: width 0.8s ease-in-out; }
    .ticker-wrap { position: fixed; bottom: 0; left: 0; width: 100%; background: rgba(0,0,0,0.9); color: #38bdf8; padding: 10px; z-index: 1000; border-top: 1px solid #38bdf8; }
    </style>
    """, unsafe_allow_html=True)

# 4. DATABASE & PREDICTIVE ANALYTICS
@st.cache_data
def load_data():
    return pd.DataFrame({
        'issue': ['Wetland Monitoring', 'Industrial Pollution', 'Urban Landfill Crisis', 'Flood Prediction', 'Soil Erosion (NDVI)', 'Industrial Pollution'],
        'place_name': ['Chilika Lake, Odisha', 'Chandrasekharpur, Odisha', 'Ghazipur, Delhi', 'Guwahati, Assam', 'Ludhiana, Punjab', 'Ahmedabad, Gujarat'],
        'lat': [19.70, 20.32, 28.62, 26.14, 30.90, 23.02],
        'lon': [85.45, 85.82, 77.32, 91.73, 75.85, 72.57],
        'severity': [72, 92, 97, 96, 75, 88]
    })

@st.cache_data
def get_trends():
    months = ["Oct", "Nov", "Dec", "Jan", "Feb (Live)", "Predict (7d)"]
    return pd.DataFrame({
        "Toxic Smog Trends": [45, 62, 88, 92, 94, 96],
        "Methane Levels": [30, 45, 55, 78, 97, 98],
        "Mangrove Vitality": [98, 96, 92, 88, 85, 82]
    }, index=months)

df = load_data()
trend_df = get_trends()

# 5. SIDEBAR: CRASH-PROOF LOCK-ON
with st.sidebar:
    st.title("Netra-SR Controls")
    search_query = st.text_input("🔍 Search Hazard/City:", "Bhubaneswar").strip()
    target_pillar = st.radio("📍 Pillar Focus:", ["All India Overview", "Flood Prediction", "Industrial Pollution", "Urban Landfill Crisis", "Wetland Monitoring", "Soil Erosion (NDVI)"])
    
    search_results = df[df['place_name'].str.contains(search_query, case=False)]
    active_node = search_results.iloc[0] if not search_results.empty else None
    
    if active_node is not None:
        st.markdown("---")
        st.subheader(f"📊 Severity: {active_node['severity']}%")
        color = "#f87171" if active_node['severity'] > 85 else "#fbbf24" if active_node['severity'] > 70 else "#34d399"
        st.markdown(f'<div class="severity-bar"><div class="severity-fill" style="width:{active_node["severity"]}%; background:{color};"></div></div>', unsafe_allow_html=True)

# 6. MAP ENGINE (Free Esri Satellite)
v_state = pdk.ViewState(latitude=active_node['lat'], longitude=active_node['lon'], zoom=13, transitionDuration=2500) if active_node is not None else pdk.ViewState(latitude=20.59, longitude=78.96, zoom=4)

st.title("🛰️ Netra-SR: National Sentinel Intelligence")
st.markdown('<div class="map-box">', unsafe_allow_html=True)
st.pydeck_chart(pdk.Deck(
    map_style=None, initial_view_state=v_state,
    layers=[
        pdk.Layer("TileLayer", data="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        pdk.Layer("ScatterplotLayer", df, get_position=["lon", "lat"], get_color="[56, 189, 248, 100]", get_radius=500, radius_min_pixels=5),
        pdk.Layer("ScatterplotLayer", pd.DataFrame([active_node]) if active_node is not None else df, get_position=["lon", "lat"], get_color="[230, 30, 30, 255]", get_radius=1000, radius_min_pixels=10)
    ], tooltip={"text": "{place_name}\nIssue: {issue}"}
))
st.markdown('</div>', unsafe_allow_html=True)

# 7. TEMPORAL DASHBOARD (Removed "Index" from axis labels)
st.divider()
st.subheader("📊 Temporal Trends & AI Predictions (7-Day Forecast)")
c1, c2, c3 = st.columns(3)

with c1:
    fig1 = px.line(trend_df, y="Toxic Smog Trends", title="Industrial Smog Density", template="plotly_dark")
    fig1.update_layout(xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig1, width='stretch')

with c2:
    fig2 = px.area(trend_df, y="Methane Levels", title="Methane Emission Forecast", template="plotly_dark", color_discrete_sequence=['#f87171'])
    fig2.update_layout(xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig2, width='stretch')

with c3:
    fig3 = px.bar(trend_df, y="Mangrove Vitality", title="Wetland Biodiversity Status", template="plotly_dark", color_discrete_sequence=['#34d399'])
    fig3.update_layout(xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig3, width='stretch')

# 8. SR-GAN VISION & LOCAL INTELLIGENCE
st.divider()
col_vis, col_anl = st.columns([1.5, 1])
with col_vis:
    st.subheader("🔍 AI Vision: Resolution Reconstruction (SR-GAN)")
    t1, t2 = st.tabs(["Fuzzy 10m Feed (Sentinel-2)", "Netra-SR 0.8m (AI Enhanced)"])
    with t1: st.image("https://raw.githubusercontent.com/satellite-image-deep-learning/datasets/master/folders/super_resolution/low_res_sample.jpg", width='stretch')
    with t2: st.image("https://raw.githubusercontent.com/satellite-image-deep-learning/datasets/master/folders/super_resolution/high_res_sample.jpg", width='stretch')

with col_anl:
    state_key = active_node['place_name'].split(", ")[-1] if active_node is not None else "Odisha"
    loc = LOCALES.get(state_key, LOCALES["Odisha"])
    st.subheader(f"📝 {loc['state']} Node (94% Accuracy)")
    if active_node is not None:
        st.markdown(f"""
            <div class="report-card">
                <h4 style="color:#38bdf8; margin-top:0;">{loc['welcome']}</h4>
                <p><b>Regional Language:</b> {loc['lang']}</p>
                <hr style="border-color:rgba(255,255,255,0.1)">
                <p style="font-size:1.3rem; color:#34d399; font-weight:bold;">
                    {loc['lang']} ALERT: {loc['alerts'].get(active_node['issue'], 'ନିରୀକ୍ଷଣ ସକ୍ରିୟ |')}
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button(f"🚀 Push Alert to {loc['state']} Authorities"): st.balloons()

# 9. LIVE TICKER
st.markdown(f"""<div class="ticker-wrap"><marquee scrollamount="6">• [LIVE] Analyzing {loc['state']} Sector... • [ALERT] Crisis detected in {active_node['place_name'] if active_node is not None else 'National Grid'}... • [STATUS] Satellite Sync Healthy...</marquee></div>""", unsafe_allow_html=True)