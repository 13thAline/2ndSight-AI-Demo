"""
EcoSharp AI - Sundarbans Demo Scenario
Demonstrates: Deforestation detection, mangrove health, disaster prediction
"""

from complete_integration import EcoSharpComplete
import json

def main():
    print("\n" + "="*70)
    print("🌿 DEMO SCENARIO 1: SUNDARBANS MANGROVE MONITORING")
    print("="*70 + "\n")
    
    # Initialize system
    print("⚙️ Initializing EcoSharp AI...")
    ecosharp = EcoSharpComplete()
    
    # Sundarbans analysis request
    sundarbans_request = {
        "latitude": 21.9,
        "longitude": 89.0,
        "date": "2026-02-01",
        "region_name": "Sundarbans Mangroves",
        "analysis_type": ["deforestation", "mangrove_health", "disaster_risk"],
        "cloud_tolerance": 30
    }
    
    print("📍 Location: Sundarbans National Park")
    print(f"📅 Analysis Date: {sundarbans_request['date']}")
    print(f"🔍 Analysis Types: {', '.join(sundarbans_request['analysis_type'])}")
    
    # Run analysis
    print("\n🚀 Running complete environmental analysis...")
    result = ecosharp.analyze_from_json(json.dumps(sundarbans_request))
    
    # Display key results
    print("\n" + "="*70)
    print("📊 KEY RESULTS")
    print("="*70)
    
    # Alert Level
    print(f"\n🚨 Alert Level: {result['alert']['emoji']} {result['alert']['level']}")
    print(f"   Score: {result['alert']['score']}/10")
    
    # Environmental Health
    print(f"\n🌱 Environmental Health: {result['environmental_health']['overall_score']:.1f}/100")
    print(f"   Vegetation: {result['environmental_health']['vegetation_health']:.1f}%")
    print(f"   Water Coverage: {result['environmental_health']['water_coverage']:.1f}%")
    
    # Deforestation
    if 'deforestation' in result['specific_detections']:
        deforest = result['specific_detections']['deforestation']
        print(f"\n🌲 Deforestation:")
        print(f"   Detected: {'YES ⚠️' if deforest['detected'] else 'NO ✅'}")
        if deforest['detected']:
            print(f"   Area Lost: {deforest['total_area_hectares']} hectares")
            print(f"   Percentage: {deforest['percentage_loss']}%")
            print(f"   Severity: {deforest['severity']}")
    
    # Mangrove Health
    if 'mangrove_health' in result['specific_detections']:
        mangrove = result['specific_detections']['mangrove_health']
        print(f"\n🌿 Mangrove Health Score: {mangrove['health_score']}/100")
        print(f"   Healthy: {mangrove['healthy_percentage']}%")
        print(f"   Stressed: {mangrove['stressed_percentage']}%")
        print(f"   Degraded: {mangrove['degraded_percentage']}%")
        
        if mangrove['plantation_zones']:
            print(f"\n   Priority Plantation Zones: {len(mangrove['plantation_zones'])}")
            for zone in mangrove['plantation_zones'][:3]:
                print(f"      • Zone {zone['zone_id']}: {zone['area_hectares']:.1f} ha ({zone['priority']} priority)")
    
    # Disaster Risk
    disaster = result['disaster_assessment']
    print(f"\n⚠️ Highest Disaster Risk: {disaster['highest_risk']['type'].upper()}")
    print(f"   Level: {disaster['highest_risk']['level']}")
    print(f"   Probability: {disaster['highest_risk']['probability']}")
    
    # Recommendations
    print(f"\n💡 PRIORITY RECOMMENDATIONS:")
    for i, action in enumerate(result['recommendations']['immediate_actions'][:3], 1):
        print(f"   {i}. {action}")
    
    # Summary
    print(f"\n📝 SUMMARY:")
    print(f"   {result['summary']}")
    
    # Save report
    output_file = f"./results/api_outputs/demo_sundarbans_report.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"\n✅ Full report saved to: {output_file}")
    print("="*70 + "\n")
    
    return result

if __name__ == "__main__":
    result = main()
