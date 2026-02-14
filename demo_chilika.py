"""
EcoSharp AI - Chilika Lake Demo Scenario
Demonstrates: Water pollution detection, microplastics detection
"""

from complete_integration import EcoSharpComplete
import json

def main():
    print("\n" + "="*70)
    print("💧 DEMO SCENARIO 2: CHILIKA LAKE WATER QUALITY MONITORING")
    print("="*70 + "\n")
    
    # Initialize system
    print("⚙️ Initializing EcoSharp AI...")
    ecosharp = EcoSharpComplete()
    
    # Chilika Lake analysis request
    chilika_request = {
        "latitude": 19.7,
        "longitude": 85.3,
        "date": "2026-01-15",
        "region_name": "Chilika Lake",
        "analysis_type": ["water_pollution", "microplastics"],
        "cloud_tolerance": 30
    }
    
    print("📍 Location: Chilika Lake (Asia's largest brackish water lagoon)")
    print(f"📅 Analysis Date: {chilika_request['date']}")
    print(f"🔍 Analysis Types: {', '.join(chilika_request['analysis_type'])}")
    
    # Run analysis
    print("\n🚀 Running water quality analysis...")
    result = ecosharp.analyze_from_json(json.dumps(chilika_request))
    
    # Display key results
    print("\n" + "="*70)
    print("📊 WATER QUALITY ANALYSIS RESULTS")
    print("="*70)
    
    # Alert Level
    print(f"\n🚨 Alert Level: {result['alert']['emoji']} {result['alert']['level']}")
    
    # Water Pollution
    if 'water_pollution' in result['specific_detections']:
        pollution = result['specific_detections']['water_pollution']
        print(f"\n💧 Water Pollution Assessment:")
        print(f"   Detected: {'YES ⚠️' if pollution['detected'] else 'NO ✅'}")
        print(f"   Pollution Score: {pollution['pollution_score']}/100")
        print(f"   Severity: {pollution['severity']}")
        print(f"\n   Detailed Indicators:")
        print(f"      • Turbidity Index: {pollution['turbidity_index']:.1f}")
        print(f"      • Chlorophyll Level: {pollution['chlorophyll_level']:.1f}")
        print(f"      • Water Area: {pollution['water_area_hectares']:.1f} hectares")
        
        if pollution.get('algae_bloom_detected'):
            print(f"      ⚠️ ALGAE BLOOM DETECTED - Eutrophication likely")
        
        if pollution.get('high_turbidity'):
            print(f"      ⚠️ HIGH TURBIDITY - Check for sediment/waste")
        
        print(f"\n   💡 Recommendation:")
        print(f"      {pollution['recommendation']}")
    
    # Microplastics
    if 'microplastics' in result['specific_detections']:
        micro = result['specific_detections']['microplastics']
        print(f"\n🔬 Microplastics Detection:")
        print(f"   Potential Zones Found: {micro['num_zones']}")
        print(f"   Total Affected Area: {micro['total_area_hectares']} hectares")
        print(f"   Confidence Level: {micro['confidence']}")
        
        if micro['zones']:
            print(f"\n   Priority Zones for Field Sampling:")
            for zone in micro['zones'][:3]:
                print(f"      • Zone {zone['zone_id']}: GPS {zone['center']}")
        
        print(f"\n   💡 Recommendation:")
        print(f"      {micro['recommendation']}")
    
    # Environmental Health
    print(f"\n🌱 Overall Environmental Health: {result['environmental_health']['overall_score']:.1f}/100")
    
    # Change Detection
    if result['change_detection']['changes_detected']:
        print(f"\n⚠️ Environmental Changes Detected:")
        print(f"   Area Changed: {result['change_detection']['area_changed_percent']}%")
        print(f"   Severity: {result['change_detection']['severity']}")
    
    # Recommendations
    print(f"\n💡 PRIORITY ACTIONS:")
    for i, action in enumerate(result['recommendations']['immediate_actions'][:3], 1):
        print(f"   {i}. {action}")
    
    # Save report
    output_file = f"./results/api_outputs/demo_chilika_report.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"\n✅ Full report saved to: {output_file}")
    print("="*70 + "\n")
    
    return result

if __name__ == "__main__":
    result = main()
