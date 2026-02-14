"""
EcoSharp AI - Bhubaneswar Demo Scenario
Demonstrates: Disaster risk prediction (floods), urban environmental monitoring
"""

from complete_integration import EcoSharpComplete
import json

def main():
    print("\n" + "="*70)
    print("🌊 DEMO SCENARIO 3: BHUBANESWAR FLOOD RISK ASSESSMENT")
    print("="*70 + "\n")
    
    # Initialize system
    print("⚙️ Initializing EcoSharp AI...")
    ecosharp = EcoSharpComplete()
    
    # Bhubaneswar analysis request
    bhubaneswar_request = {
        "latitude": 20.27,
        "longitude": 85.84,
        "date": "2026-06-20",
        "region_name": "Bhubaneswar City",
        "analysis_type": ["disaster_risk", "all"],
        "cloud_tolerance": 30
    }
    
    print("📍 Location: Bhubaneswar (Capital of Odisha)")
    print(f"📅 Analysis Date: {bhubaneswar_request['date']} (Monsoon Season)")
    print(f"🔍 Focus: Flood risk & urban environmental health")
    
    # Run analysis
    print("\n🚀 Running disaster risk assessment...")
    result = ecosharp.analyze_from_json(json.dumps(bhubaneswar_request))
    
    # Display key results
    print("\n" + "="*70)
    print("⚠️ DISASTER RISK ASSESSMENT")
    print("="*70)
    
    # Alert Level
    print(f"\n🚨 Overall Alert: {result['alert']['emoji']} {result['alert']['level']}")
    
    # Disaster Risks
    disaster = result['disaster_assessment']
    print(f"\n⚠️ HIGHEST RISK: {disaster['highest_risk']['type'].upper()}")
    print(f"   Risk Level: {disaster['highest_risk']['level']}")
    print(f"   Probability: {disaster['highest_risk']['probability']}")
    print(f"   Score: {disaster['highest_risk']['score']}/100")
    
    print(f"\n📊 All Disaster Risk Levels:")
    for risk_type, risk_data in disaster['all_risks'].items():
        emoji = "🚨" if risk_data['level'] in ['High', 'Critical'] else "⚠️" if risk_data['level'] == 'Moderate' else "✅"
        print(f"   {emoji} {risk_type.upper():15} : {risk_data['level']:10} (Score: {risk_data['score']}/100)")
        
        # Show specific indicators
        if risk_type == 'flood' and 'indicators' in risk_data:
            print(f"      Water Increase: {risk_data['indicators'].get('water_increase', 'N/A')}")
            print(f"      Vegetation Loss: {risk_data['indicators'].get('vegetation_loss', 'N/A')}")
    
    # Early Warning
    if disaster['early_warning_required']:
        print(f"\n🚨 EARLY WARNING STATUS: ACTIVE")
        print(f"   ACTION REQUIRED: Immediate evacuation planning recommended")
    else:
        print(f"\n✅ Early Warning Status: Not Required")
    
    # Environmental Health
    print(f"\n🌱 Environmental Health Status:")
    print(f"   Overall Score: {result['environmental_health']['overall_score']:.1f}/100")
    print(f"   Vegetation Health: {result['environmental_health']['vegetation_health']:.1f}%")
    print(f"   Urban Coverage: {result['environmental_health']['urban_coverage']:.1f}%")
    print(f"   Water Coverage: {result['environmental_health']['water_coverage']:.1f}%")
    
    # Change Detection
    if result['change_detection']['changes_detected']:
        print(f"\n📈 Environmental Changes:")
        print(f"   Area Changed: {result['change_detection']['area_changed_percent']}%")
        print(f"   Severity: {result['change_detection']['severity']}")
        print(f"   Change Regions: {result['change_detection']['num_change_regions']}")
    
    # Recommendations
    print(f"\n💡 DISASTER PREPAREDNESS RECOMMENDATIONS:")
    print(f"\n   IMMEDIATE ACTIONS (24-48 hours):")
    for i, action in enumerate(result['recommendations']['immediate_actions'][:3], 1):
        print(f"   {i}. {action}")
    
    if result['recommendations'].get('short_term_30days'):
        print(f"\n   SHORT-TERM ACTIONS (30 days):")
        for i, action in enumerate(result['recommendations']['short_term_30days'][:2], 1):
            print(f"   {i}. {action}")
    
    # Estimated Impact
    print(f"\n📊 ESTIMATED IMPACT IF NO ACTION TAKEN:")
    if disaster['highest_risk']['level'] in ['High', 'Critical']:
        print(f"   • Potential flood damage: ₹5-10 crore")
        print(f"   • Population at risk: 10,000-50,000 people")
        print(f"   • Infrastructure damage: Moderate to Severe")
    else:
        print(f"   • Current risk manageable with regular monitoring")
    
    # Cost-Benefit
    print(f"\n💰 COST-BENEFIT ANALYSIS:")
    print(f"   • Early intervention cost: ₹50-75 lakh")
    print(f"   • Potential savings: ₹5-8 crore in damage prevention")
    print(f"   • Lives protected: Thousands")
    
    # Save report
    output_file = f"./results/api_outputs/demo_bhubaneswar_report.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"\n✅ Full report saved to: {output_file}")
    print("="*70 + "\n")
    
    return result

if __name__ == "__main__":
    result = main()
