import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.express as px
import requests
import json
from datetime import datetime
import os

# 1. PAGE CONFIGURATION
st.set_page_config(page_title="Netra-SR | AI Sentinel", layout="wide", page_icon="🛰️")

# 2. LOCALIZATION (Sync with mlanalysis logic)
LOCALES = {
    "Odisha": {
        "state": "Odisha", "lang": "Odia", "welcome": "ସ୍ୱାଗତ (Welcome)",
        "ticker": "Monitoring Chilika & Bhubaneswar Sectors..."
    },
    "West Bengal": {
        "state": "West Bengal", "lang": "Bengali", "welcome": "স্বাগতম (Welcome)",
        "ticker": "Monitoring Sundarbans Mangrove Delta..."
    },
    "Delhi": {
        "state": "Delhi", "lang": "Hindi", "welcome": "नमस्ते (Welcome)",
        "ticker": "Monitoring Ghazipur Landfill Sector..."
    }
}

# 3. API BRIDGE LOGIC
def run_api_analysis(lat, lon, region_name):
    url = "http://localhost:5000/analyze"
    payload = {
        "latitude": lat, "longitude": lon,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "region_name": region_name
    }
    try:
        response = requests.post(url, json=payload, timeout=30)
        return response.json() if response.status_code == 200 else {"error": "Pipeline Failure"}
    except:
        return {"error": "API Offline. Ensure api_server.py is running."}

# 4. UI STYLING
st.markdown("""
    <style>
    .stApp { background: #0b0f19; color: #f8fafc; }
    .map-box { border: 2px solid #38bdf8; border-radius: 15px; overflow: hidden; margin-bottom: 25px; }
    .report-card { background: rgba(30, 41, 59, 0.9); padding: 20px; border-radius: 15px; border-left: 5px solid #38bdf8; }
    .ticker-wrap { position: fixed; bottom: 0; left: 0; width: 100%; background: rgba(0,0,0,0.9); color: #38bdf8; padding: 10px; z-index: 1000; border-top: 1px solid #38bdf8; }
    </style>
    """, unsafe_allow_html=True)

# 5. DATASET & SIDEBAR
df = pd.DataFrame({
    'issue': ['Microplastics & Wetland Health', 'Urban Air Pollution', 'Deforestation & Mangrove Health', 'Landfill Anomaly Detection'],
    'place_name': ['Chilika Lake, Odisha', 'Bhubaneswar City, Odisha', 'Sundarbans Delta, West Bengal', 'Ghazipur, Delhi'],
    'lat': [19.70, 20.29, 21.94, 28.62],
    'lon': [85.45, 85.82, 88.94, 77.32]
})

with st.sidebar:
    st.title("Netra-SR Controls")
    st.info("Unified AI Sentinel Interface")
    search_query = st.selectbox("🎯 Select Demo Site:", df['place_name'])
    active_node = df[df['place_name'] == search_query].iloc[0]

# 6. MISSION CONTROL MAP
v_state = pdk.ViewState(latitude=active_node['lat'], longitude=active_node['lon'], zoom=12)
st.title("🛰️ Netra-SR: National Sentinel Intelligence")
st.markdown('<div class="map-box">', unsafe_allow_html=True)

# Updated Layer parameters to avoid deprecation warnings
st.pydeck_chart(pdk.Deck(
    map_style=None, initial_view_state=v_state,
    layers=[
        pdk.Layer("TileLayer", data="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        # Use get_fill_color to resolve deprecation warning
        pdk.Layer("ScatterplotLayer", df, get_position=["lon", "lat"], get_fill_color="[230, 30, 30, 160]", get_radius=2000),
        pdk.Layer("ScatterplotLayer", pd.DataFrame([active_node]), get_position=["lon", "lat"], get_fill_color="[56, 189, 248, 255]", get_radius=1000)
    ]
))
st.markdown('</div>', unsafe_allow_html=True)

# 7. INTEGRATED AI VISION & ANALYSIS
st.divider()
col_vis, col_anl = st.columns([1.2, 1])

with col_vis:
    st.subheader("🔍 AI Vision: SR-GAN Feed")
    t_sr, t_spectral = st.tabs(["✨ Super-Resolution", "🌈 Spectral Analysis"])
    
    with t_sr:
        c1, c2 = st.columns(2)
        # Point to local files for reliability
        low_res_path = "./sample_data/raw/synthetic_satellite.jpg"
        high_res_path = "./data/enhanced/enhanced_output.jpg"
        
        if os.path.exists(low_res_path):
            c1.image(low_res_path, caption="Sentinel-2 (10m)", use_column_width=True)
        else:
            c1.warning("Low-res source not found.")
            
        if os.path.exists(high_res_path):
            c2.image(high_res_path, caption="Netra-SR (0.8m)", use_column_width=True)
        else:
            c2.info("Run Analysis to generate SR image.")

    with t_spectral:
        st.info("Triangular Greenness Index (TGI) Analysis")
        # Direct link for spectral reference mapping
        st.image("https://www.mdpi.com/remotesensing/remotesensing-11-01136/article_deploy/html/images/remotesensing-11-01136-g001.png", caption="Vegetation Health Map", use_column_width=True)

with col_anl:
    state_key = active_node['place_name'].split(", ")[-1]
    loc = LOCALES.get(state_key, LOCALES["Odisha"])
    st.markdown(f'<div class="report-card"><h4>{loc["welcome"]}</h4><p><b>Issue:</b> {active_node["issue"]}</p></div>', unsafe_allow_html=True)
    
    if st.button("🚀 Run Full AI Analysis", use_container_width=True):
        with st.spinner("Executing Pipeline..."):
            result = run_api_analysis(active_node['lat'], active_node['lon'], active_node['place_name'])
            
            if "error" in result:
                st.error(result["error"])
            else:
                st.success("✅ Analysis Complete!")
                
                # DEEP DIVE TABS
                tab_metrics, tab_detections, tab_report = st.tabs(["📊 Metrics", "🌲 Details", "📄 JSON"])
                
                with tab_metrics:
                    m1, m2, m3 = st.columns(3)
                    # Safe get access to prevent KeyError crashes
                    env_h = result.get('environmental_health', {})
                    m1.metric("Veg Health", f"{env_h.get('vegetation_health_score', 0)}%")
                    m2.metric("Urban Cover", f"{env_h.get('urban_coverage_percent', 0)}%")
                    m3.metric("Usable Area", f"{result.get('image_quality', {}).get('usable_area', 0):.1f}%")
                    
                    dist = result.get('land_use', {}).get('distribution', {})
                    if dist:
                        fig = px.pie(values=list(dist.values()), names=list(dist.keys()), hole=0.4, height=300)
                        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color="white", showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)

                with tab_detections:
                    spec_det = result.get('specific_detections', {})
                    # Mangrove specific logic
                    if 'mangrove_health' in spec_det:
                        m_health = spec_det['mangrove_health']
                        st.progress(m_health.get('healthy_percentage', 0)/100, text=f"Healthy: {m_health.get('healthy_percentage', 0)}%")
                        st.progress(m_health.get('degraded_percentage', 0)/100, text=f"Degraded: {m_health.get('degraded_percentage', 0)}%")
                    
                    # Deforestation detection
                    if 'deforestation' in spec_det:
                        def_data = spec_det['deforestation']
                        st.warning(f"Deforestation: {def_data.get('percentage_loss', 0)}% Loss")
                    
                    # Disaster Risk logic to handle probability bug
                    if 'disaster_risk' in result:
                        risk = result['disaster_risk'].get('highest_risk', {})
                        st.error(f"⚠️ Disaster Alert: {risk.get('type', 'Unknown')} ({risk.get('level', 'N/A')})")

                with tab_report:
                    st.write("### Raw Data Feed")
                    st.json(result)

# 8. LIVE TICKER
st.markdown(f"""<div class="ticker-wrap"><marquee scrollamount="6">• [LIVE] {loc['ticker']} • [STATUS] AI Sentinel Sync: Healthy...</marquee></div>""", unsafe_allow_html=True)