"""
EcoSharp AI - Complete Integration API
Full end-to-end system with JSON input handling
"""

import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Any

from utils.user_request_handler import UserRequestHandler
from engines.data_pipeline import SatelliteDataPipeline
from engines.super_resolution import SuperResolutionEngine
from cloud_handler import CloudHandler
from detectors.specific_detectors import (
    DeforestationDetector,
    WaterPollutionDetector,
    MicroplasticsDetector,
    MangroveHealthDetector
)
from engines.disaster_predictor import DisasterPredictor, RegionSpecificRecommendations
from detectors.ml_analysis import EnvironmentalAnalyzer


class EcoSharpComplete:
    """
    Complete EcoSharp AI system with advanced features
    
    Usage:
    >>> ecosharp = EcoSharpComplete()
    >>> result = ecosharp.analyze_from_json('''
    ... {
    ...     "latitude": 21.9,
    ...     "longitude": 89.0,
    ...     "date": "2026-02-01",
    ...     "region_name": "Sundarbans"
    ... }
    ... ''')
    """
    
    def __init__(self):
        print("🚀 Initializing Complete EcoSharp AI System...")
        
        # Initialize all modules
        self.request_handler = UserRequestHandler()
        self.pipeline = SatelliteDataPipeline()
        self.sr_engine = SuperResolutionEngine(model_type='auto', scale=4)
        self.cloud_handler = CloudHandler()
        self.env_analyzer = EnvironmentalAnalyzer()
        
        # Specific detectors
        self.deforest_detector = DeforestationDetector()
        self.pollution_detector = WaterPollutionDetector()
        self.micro_detector = MicroplasticsDetector()
        self.mangrove_detector = MangroveHealthDetector()
        
        # Prediction and recommendations
        self.disaster_predictor = DisasterPredictor()
        self.rec_engine = RegionSpecificRecommendations()
        
        print("✅ All modules loaded successfully!\n")
    
    def analyze_from_json(self, json_input: str) -> Dict[str, Any]:
        """
        Main API function - accepts JSON, returns complete analysis
        
        Args:
            json_input: JSON string with user request
        
        Returns:
            Complete analysis results dictionary
        """
        print("="*70)
        print("🌍 ECOSHARP AI - COMPLETE ENVIRONMENTAL ANALYSIS")
        print("="*70)
        
        # STEP 1: Parse user request
        print("\n📥 STEP 1: Parsing User Request...")
        request = self.request_handler.parse_user_request(json_input)
        
        # STEP 2: Fetch satellite images
        print("\n📡 STEP 2: Fetching Satellite Images...")
        image_data = self.request_handler.fetch_satellite_images(request)
        
        # Load images
        current_img = self.pipeline.load_local_image(image_data['current']['path'])
        historical_img = self.pipeline.load_local_image(image_data['historical']['path'])
        
        if current_img is None or historical_img is None:
            return {'error': 'Failed to load satellite images'}
        
        # STEP 3: Handle clouds
        print("\n☁️ STEP 3: Cloud Detection & Removal...")
        cloud_result_current = self.cloud_handler.detect_clouds_advanced(current_img)
        cloud_result_historical = self.cloud_handler.detect_clouds_advanced(historical_img)
        
        # If too many clouds, use multi-temporal removal
        if cloud_result_current['cloud_percentage'] > 30:
            print("   High cloud coverage detected - applying multi-temporal removal...")
            # In production, fetch multiple dates
            # For demo, use what we have
            current_img_clean = current_img
        else:
            current_img_clean = current_img
        
        # STEP 4: Preprocess images
        print("\n🔧 STEP 4: Preprocessing Images...")
        current_processed = self.pipeline.preprocess_image(current_img_clean)
        historical_processed = self.pipeline.preprocess_image(historical_img)
        
        # Create low-res versions
        current_lowres = self.pipeline.create_low_res_version(current_processed, scale_factor=4)
        historical_lowres = self.pipeline.create_low_res_version(historical_processed, scale_factor=4)
        
        # STEP 5: Super-Resolution Enhancement
        print("\n✨ STEP 5: AI Super-Resolution Enhancement...")
        current_enhanced = self.sr_engine.enhance(current_lowres)
        historical_enhanced = self.sr_engine.enhance(historical_lowres)
        
        quality_metrics = self.sr_engine.calculate_quality_metrics(
            current_lowres, current_enhanced
        )
        
        # STEP 6: Run Specific Detections
        print("\n🔬 STEP 6: Running Specific Environmental Detections...")
        
        analysis_results = {}
        analysis_types = request.get('analysis_type', ['all'])
        
        # Deforestation Detection
        if 'all' in analysis_types or 'deforestation' in analysis_types:
            print("\n   🌲 Deforestation Detection...")
            analysis_results['deforestation'] = self.deforest_detector.detect_deforestation(
                current_enhanced, historical_enhanced
            )
        
        # Water Pollution Detection
        if 'all' in analysis_types or 'water_pollution' in analysis_types:
            print("\n   💧 Water Pollution Detection...")
            analysis_results['water_pollution'] = self.pollution_detector.detect_pollution(
                current_enhanced
            )
        
        # Microplastics Detection
        if 'all' in analysis_types or 'microplastics' in analysis_types:
            print("\n   🔬 Microplastics Detection...")
            analysis_results['microplastics'] = self.micro_detector.detect_microplastics(
                current_enhanced
            )
        
        # Mangrove Health (Sundarbans specific)
        if 'sundarbans' in request['region_name'].lower() or 'mangrove' in request['region_name'].lower():
            print("\n   🌿 Mangrove Health Assessment...")
            analysis_results['mangrove_health'] = self.mangrove_detector.assess_mangrove_health(
                current_enhanced
            )
        
        # STEP 7: General Environmental Analysis
        print("\n📊 STEP 7: General Environmental Analysis...")
        
        # Calculate indices
        indices = self.env_analyzer.calculate_environmental_indices(current_enhanced)
        
        # Change detection
        change_results = self.env_analyzer.detect_changes(
            current_enhanced, historical_enhanced, threshold=0.12
        )
        
        # Anomaly detection
        anomaly_results = self.env_analyzer.detect_anomalies(current_enhanced)
        
        # Land use classification
        land_use = self.env_analyzer.classify_land_use(current_enhanced)
        
        # Alert level
        alert = self.env_analyzer.generate_alert_level(
            change_results, anomaly_results, indices
        )
        
        # STEP 8: Disaster Risk Prediction
        print("\n⚠️ STEP 8: Disaster Risk Assessment...")
        disaster_risks = self.disaster_predictor.predict_disaster_risk(
            current_enhanced,
            historical_enhanced,
            region_name=request['region_name'],
            season='monsoon'  # Could be auto-detected from date
        )
        
        # STEP 9: Generate Recommendations
        print("\n💡 STEP 9: Generating Region-Specific Recommendations...")
        
        # Combine all results for recommendation engine
        combined_results = {
            'alert_level': alert['level'],
            'mangrove_health_score': analysis_results.get('mangrove_health', {}).get('health_score', 100),
            'pollution_score': analysis_results.get('water_pollution', {}).get('pollution_score', 0),
            'deforestation_pct': analysis_results.get('deforestation', {}).get('percentage_loss', 0),
            'disaster_risk': disaster_risks
        }
        
        recommendations = self.rec_engine.get_recommendations(
            request['region_name'],
            combined_results
        )
        
        # STEP 10: Compile Final Report
        print("\n📋 STEP 10: Compiling Final Report...")
        
        final_report = {
            'metadata': {
                'analysis_id': f"{request['region_name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'region_name': request['region_name'],
                'coordinates': {
                    'latitude': request['latitude'],
                    'longitude': request['longitude']
                },
                'analysis_date': datetime.now().isoformat(),
                'target_date': request['date'],
                'analysis_types_run': list(analysis_results.keys())
            },
            
            'image_quality': {
                'current_cloud_coverage': cloud_result_current['cloud_percentage'],
                'historical_cloud_coverage': cloud_result_historical['cloud_percentage'],
                'usable_area': cloud_result_current['usable_area_pct'],
                'enhancement_quality': {
                    'psnr_db': quality_metrics['psnr'],
                    'ssim_score': quality_metrics['ssim'],
                    'sharpness_improvement': quality_metrics['sharpness']
                }
            },
            
            'environmental_health': {
                'overall_score': indices['overall_health_score'],
                'vegetation_health': indices['vegetation_health_score'],
                'water_coverage': indices['water_coverage_percent'],
                'urban_coverage': indices['urban_coverage_percent'],
                'ndvi_mean': indices['ndvi_mean']
            },
            
            'change_detection': {
                'changes_detected': change_results['change_detected'],
                'area_changed_percent': change_results['change_percentage'],
                'severity': change_results.get('severity', 'N/A'),
                'num_change_regions': change_results.get('num_change_regions', 0)
            },
            
            'specific_detections': analysis_results,
            
            'disaster_assessment': {
                'highest_risk': disaster_risks['highest_risk'],
                'all_risks': disaster_risks['risks'],
                'early_warning_required': disaster_risks['early_warning']
            },
            
            'alert': alert,
            
            'recommendations': recommendations,
            
            'summary': self._generate_summary(
                request['region_name'],
                analysis_results,
                alert,
                disaster_risks,
                recommendations
            )
        }
        
        # Print summary
        self._print_executive_summary(final_report)
        
        return final_report
    
    def _generate_summary(self, region: str, detections: Dict[str, Any], 
                         alert: Dict[str, Any], disasters: Dict[str, Any], 
                         recs: Dict[str, Any]) -> str:
        """Generate natural language summary"""
        summary_parts = []
        
        # Opening
        summary_parts.append(
            f"Environmental analysis of {region} completed on {datetime.now().strftime('%Y-%m-%d')}. "
        )
        
        # Alert status
        summary_parts.append(
            f"Overall alert level: {alert['emoji']} {alert['level']} (score: {alert['score']}/10). "
        )
        
        # Key findings
        if detections.get('deforestation', {}).get('detected'):
            deforest = detections['deforestation']
            summary_parts.append(
                f"Deforestation detected across {deforest['total_area_hectares']} hectares "
                f"({deforest['percentage_loss']}% of area), classified as {deforest['severity']}. "
            )
        
        if detections.get('water_pollution', {}).get('detected'):
            pollution = detections['water_pollution']
            summary_parts.append(
                f"Water pollution level: {pollution['severity']} "
                f"(score: {pollution['pollution_score']}/100). "
            )
        
        # Disaster risks
        highest_risk = disasters['highest_risk']
        if highest_risk['level'] in ['High', 'Critical']:
            summary_parts.append(
                f"⚠️ {highest_risk['type'].upper()} RISK: {highest_risk['level']} "
                f"({highest_risk['probability']} probability). "
            )
        
        # Recommendations
        if recs['immediate_actions']:
            summary_parts.append(
                f"Immediate action required: {recs['immediate_actions'][0]}"
            )
        
        return " ".join(summary_parts)
    
    def _print_executive_summary(self, report: Dict[str, Any]) -> None:
        """Print executive summary"""
        print("\n" + "="*70)
        print("📊 EXECUTIVE SUMMARY")
        print("="*70)
        
        print(f"\n📍 Region: {report['metadata']['region_name']}")
        print(f"📅 Analysis Date: {report['metadata']['analysis_date']}")
        print(f"\n{report['alert']['message']}")
        
        print(f"\n🌱 Environmental Health: {report['environmental_health']['overall_score']:.1f}/100")
        
        if report['change_detection']['changes_detected']:
            print(f"⚠️ Changes Detected: {report['change_detection']['area_changed_percent']}% of area")
        
        print(f"\n🎯 Highest Disaster Risk: {report['disaster_assessment']['highest_risk']['type'].upper()}")
        print(f"   Level: {report['disaster_assessment']['highest_risk']['level']}")
        print(f"   Probability: {report['disaster_assessment']['highest_risk']['probability']}")
        
        print(f"\n💡 Priority Actions:")
        for i, action in enumerate(report['recommendations']['immediate_actions'][:3], 1):
            print(f"   {i}. {action}")
        
        print(f"\n📝 Summary:")
        print(f"   {report['summary']}")
        
        print("\n" + "="*70)


def demo_complete_system():
    """Demonstrate complete system with JSON input"""
    print("\n" + "🌍"*35)
    print("\n  ECOSHARP AI - COMPLETE SYSTEM DEMONSTRATION")
    print("  Full JSON API with All Features")
    print("\n" + "🌍"*35)
    
    # Initialize system
    ecosharp = EcoSharpComplete()
    
    # Example 1: Sundarbans Analysis
    sundarbans_request = '''
    {
        "latitude": 21.9,
        "longitude": 89.0,
        "date": "2026-02-01",
        "region_name": "Sundarbans Mangroves",
        "analysis_type": ["deforestation", "mangrove_health", "disaster_risk"],
        "cloud_tolerance": 30
    }
    '''
    
    print("\n🔬 ANALYZING: Sundarbans Mangroves")
    result = ecosharp.analyze_from_json(sundarbans_request)
    
    # Save result
    import json as json_lib
    import os
    os.makedirs('./results/api_outputs', exist_ok=True)
    
    with open('./results/api_outputs/sundarbans_analysis.json', 'w') as f:
        json_lib.dump(result, f, indent=2, default=str)
    
    print(f"\n✅ Complete analysis saved to ./results/api_outputs/sundarbans_analysis.json")
    
    return result


if __name__ == "__main__":
    result = demo_complete_system()
