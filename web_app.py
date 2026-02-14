"""
EcoSharp AI - Streamlit Web Interface
Interactive web application for environmental analysis
"""

import streamlit as st
from complete_integration import EcoSharpComplete
import json
from datetime import datetime, date
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="🌍 EcoSharp AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🌍 EcoSharp AI</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Environmental Monitoring for India</p>', unsafe_allow_html=True)

# Initialize session state
if 'analysis_result' not in st.session_state:
    st.session_state.analysis_result = None
if 'ecosharp' not in st.session_state:
    st.session_state.ecosharp = None

# Sidebar - Input Form
st.sidebar.header("📍 Analysis Configuration")

# Preset regions
preset_regions = {
    "Custom Location": {"lat": 20.0, "lon": 85.0},
    "Sundarbans Mangroves": {"lat": 21.9, "lon": 89.0},
    "Chilika Lake": {"lat": 19.7, "lon": 85.3},
    "Bhubaneswar City": {"lat": 20.27, "lon": 85.84},
    "Puri Beach": {"lat": 19.8, "lon": 85.85}
}

region_choice = st.sidebar.selectbox(
    "Select Region",
    list(preset_regions.keys())
)

# Location inputs
if region_choice == "Custom Location":
    latitude = st.sidebar.number_input("Latitude", value=20.0, min_value=-90.0, max_value=90.0, format="%.4f")
    longitude = st.sidebar.number_input("Longitude", value=85.0, min_value=-180.0, max_value=180.0, format="%.4f")
    region_name = st.sidebar.text_input("Region Name", "Custom Region")
else:
    latitude = preset_regions[region_choice]["lat"]
    longitude = preset_regions[region_choice]["lon"]
    region_name = region_choice
    st.sidebar.info(f"📍 Lat: {latitude}, Lon: {longitude}")

# Date input
analysis_date = st.sidebar.date_input(
    "Analysis Date",
    value=date(2026, 2, 1),
    min_value=date(2020, 1, 1),
    max_value=date(2030, 12, 31)
)

# Analysis types
st.sidebar.subheader("🔍 Analysis Types")
analysis_types = []
if st.sidebar.checkbox("Deforestation Detection", value=True):
    analysis_types.append("deforestation")
if st.sidebar.checkbox("Water Pollution", value=True):
    analysis_types.append("water_pollution")
if st.sidebar.checkbox("Microplastics", value=False):
    analysis_types.append("microplastics")
if st.sidebar.checkbox("Disaster Risk", value=True):
    analysis_types.append("disaster_risk")

if not analysis_types:
    analysis_types = ["all"]

# Cloud tolerance
cloud_tolerance = st.sidebar.slider("Cloud Tolerance (%)", 0, 100, 30)

# Analyze button
analyze_button = st.sidebar.button("🚀 Run Analysis", type="primary", use_container_width=True)

# Main content area
if analyze_button:
    # Create request
    request_data = {
        "latitude": latitude,
        "longitude": longitude,
        "date": analysis_date.strftime('%Y-%m-%d'),
        "region_name": region_name,
        "analysis_type": analysis_types,
        "cloud_tolerance": cloud_tolerance
    }
    
    # Show progress
    with st.spinner(f"🔄 Analyzing {region_name}... This may take 10-20 seconds..."):
        try:
            # Initialize EcoSharp AI
            if st.session_state.ecosharp is None:
                st.session_state.ecosharp = EcoSharpComplete()
            
            # Run analysis
            result = st.session_state.ecosharp.analyze_from_json(json.dumps(request_data))
            st.session_state.analysis_result = result
            
            st.success("✅ Analysis Complete!")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.stop()

# Display results
if st.session_state.analysis_result:
    result = st.session_state.analysis_result
    
    st.markdown("---")
    
    # Key Metrics Row
    st.subheader("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        alert_color = {
            "LOW": "🟢",
            "MEDIUM": "🟡",
            "HIGH": "🟠",
            "CRITICAL": "🔴"
        }
        st.metric(
            "Alert Level",
            result['alert']['level'],
            delta=alert_color.get(result['alert']['level'], ""),
            delta_color="inverse"
        )
    
    with col2:
        health_score = result['environmental_health']['overall_score']
        st.metric(
            "Environmental Health",
            f"{health_score:.1f}/100",
            delta=f"{health_score - 60:.1f}" if health_score > 60 else f"{health_score - 60:.1f}",
            delta_color="normal"
        )
    
    with col3:
        disaster_level = result['disaster_assessment']['highest_risk']['level']
        st.metric(
            "Highest Disaster Risk",
            result['disaster_assessment']['highest_risk']['type'].upper(),
            delta=disaster_level,
            delta_color="inverse"
        )
    
    with col4:
        change_pct = result['change_detection']['area_changed_percent']
        st.metric(
            "Area Changed",
            f"{change_pct:.1f}%",
            delta="Detected" if result['change_detection']['changes_detected'] else "None"
        )
    
    # Detailed Results
    st.markdown("---")
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌱 Environmental Health",
        "🌲 Specific Detections",
        "⚠️ Disaster Assessment",
        "💡 Recommendations",
        "📄 Full Report"
    ])
    
    with tab1:
        st.subheader("Environmental Health Breakdown")
        
        health_data = result['environmental_health']
        
        # Create dataframe for bar chart
        health_df = pd.DataFrame({
            'Metric': ['Vegetation', 'Water Coverage', 'Urban Coverage'],
            'Percentage': [
                health_data['vegetation_health'],
                health_data['water_coverage'],
                health_data['urban_coverage']
            ]
        })
        
        st.bar_chart(health_df.set_index('Metric'))
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**NDVI Mean:** {health_data['ndvi_mean']:.3f}")
        with col2:
            st.info(f"**Overall Score:** {health_data['overall_score']:.1f}/100")
    
    with tab2:
        st.subheader("Specific Environmental Detections")
        
        detections = result['specific_detections']
        
        # Deforestation
        if 'deforestation' in detections:
            with st.expander("🌲 Deforestation Analysis", expanded=True):
                deforest = detections['deforestation']
                if deforest['detected']:
                    st.warning(f"⚠️ Deforestation Detected!")
                    st.write(f"**Area Lost:** {deforest['total_area_hectares']} hectares")
                    st.write(f"**Percentage:** {deforest['percentage_loss']}%")
                    st.write(f"**Severity:** {deforest['severity']}")
                    st.write(f"**Zones:** {deforest['num_zones']}")
                else:
                    st.success("✅ No deforestation detected")
        
        # Water Pollution
        if 'water_pollution' in detections:
            with st.expander("💧 Water Pollution Analysis", expanded=True):
                pollution = detections['water_pollution']
                if pollution['detected']:
                    st.warning(f"⚠️ Pollution Level: {pollution['severity']}")
                    st.write(f"**Pollution Score:** {pollution['pollution_score']}/100")
                    st.write(f"**Turbidity:** {pollution['turbidity_index']:.1f}")
                    st.write(f"**Chlorophyll:** {pollution['chlorophyll_level']:.1f}")
                else:
                    st.success("✅ Water quality normal")
        
        # Microplastics
        if 'microplastics' in detections:
            with st.expander("🔬 Microplastics Detection"):
                micro = detections['microplastics']
                if micro['detected']:
                    st.warning(f"⚠️ {micro['num_zones']} potential zones detected")
                    st.write(f"**Confidence:** {micro['confidence']}")
                else:
                    st.success("✅ No microplastics zones detected")
        
        # Mangrove Health
        if 'mangrove_health' in detections:
            with st.expander("🌿 Mangrove Health", expanded=True):
                mangrove = detections['mangrove_health']
                st.write(f"**Health Score:** {mangrove['health_score']}/100")
                
                # Progress bars
                st.progress(mangrove['healthy_percentage'] / 100, text=f"Healthy: {mangrove['healthy_percentage']:.1f}%")
                st.progress(mangrove['stressed_percentage'] / 100, text=f"Stressed: {mangrove['stressed_percentage']:.1f}%")
                st.progress(mangrove['degraded_percentage'] / 100, text=f"Degraded: {mangrove['degraded_percentage']:.1f}%")
    
    with tab3:
        st.subheader("Disaster Risk Assessment")
        
        disaster = result['disaster_assessment']
        
        # Highest risk
        st.error(f"**Highest Risk:** {disaster['highest_risk']['type'].upper()}")
        st.write(f"**Level:** {disaster['highest_risk']['level']}")
        st.write(f"**Probability:** {disaster['highest_risk']['probability']}")
        
        # All risks table
        st.markdown("#### All Risk Levels")
        risk_data = []
        for risk_type, risk_info in disaster['all_risks'].items():
            risk_data.append({
                'Disaster Type': risk_type.upper(),
                'Risk Level': risk_info['level'],
                'Score': f"{risk_info['score']}/100"
            })
        
        st.table(pd.DataFrame(risk_data))
        
        # Early warning
        if disaster['early_warning_required']:
            st.error("🚨 **EARLY WARNING ACTIVE** - Immediate action recommended!")
    
    with tab4:
        st.subheader("Recommendations")
        
        recs = result['recommendations']
        
        st.markdown("#### 🚨 Immediate Actions (24-48 hours)")
        for i, action in enumerate(recs['immediate_actions'], 1):
            st.warning(f"{i}. {action}")
        
        if recs.get('short_term_30days'):
            st.markdown("#### 📅 Short-term Actions (30 days)")
            for i, action in enumerate(recs['short_term_30days'], 1):
                st.info(f"{i}. {action}")
        
        if recs.get('long_term_1year'):
            st.markdown("#### 📈 Long-term Goals (1 year)")
            for i, action in enumerate(recs['long_term_1year'], 1):
                st.success(f"{i}. {action}")
        
        if recs.get('estimated_cost'):
            st.markdown(f"**💰 Estimated Cost:** {recs['estimated_cost']}")
        
        if recs.get('stakeholders_to_contact'):
            st.markdown("**📞 Stakeholders to Contact:**")
            for stakeholder in recs['stakeholders_to_contact']:
                st.write(f"• {stakeholder}")
    
    with tab5:
        st.subheader("Complete Analysis Report")
        
        # Summary
        st.markdown("#### 📝 Executive Summary")
        st.info(result['summary'])
        
        # Download button
        report_json = json.dumps(result, indent=2, default=str)
        st.download_button(
            label="📥 Download Full Report (JSON)",
            data=report_json,
            file_name=f"ecosharp_report_{region_name.replace(' ', '_')}_{analysis_date}.json",
            mime="application/json"
        )
        
        # Raw JSON
        with st.expander("View Raw JSON"):
            st.json(result)

else:
    # Welcome message when no analysis run yet
    st.info("👈 Configure your analysis parameters in the sidebar and click 'Run Analysis' to begin!")
    
    st.markdown("### 🌟 Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 🌲 Deforestation")
        st.write("Track forest loss with AI-enhanced satellite imagery")
    
    with col2:
        st.markdown("#### 💧 Water Quality")
        st.write("Monitor pollution, turbidity, and microplastics")
    
    with col3:
        st.markdown("#### ⚠️ Disaster Prediction")
        st.write("Predict floods, cyclones, droughts, and landslides")

# Footer
st.markdown("---")
st.markdown("""
<p style="text-align: center; color: #666;">
🌍 EcoSharp AI - Democratizing Environmental Monitoring for India<br>
Built with ❤️ for Trithon 2026
</p>
""", unsafe_allow_html=True)
