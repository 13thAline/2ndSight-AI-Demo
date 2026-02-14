"""
EcoSharp AI - Disaster Prediction & Region-Specific Recommendations
Predicts environmental disasters and provides location-specific guidance
"""

import numpy as np
from typing import Dict, List, Any
from datetime import datetime


class DisasterPredictor:
    """
    Predict environmental disasters based on satellite analysis
    """
    
    def __init__(self):
        self.risk_factors = {
            'flood': ['water_coverage', 'rainfall_proxy', 'vegetation_loss'],
            'cyclone': ['water_temperature_proxy', 'cloud_cover'],
            'drought': ['vegetation_health', 'water_depletion'],
            'landslide': ['slope_proxy', 'vegetation_loss', 'rainfall_proxy']
        }
    
    def predict_disaster_risk(self, image_current: np.ndarray, 
                             image_historical: np.ndarray,
                             region_name: str,
                             season: str = None) -> Dict[str, Any]:
        """
        Predict disaster risks based on environmental indicators
        
        Args:
            image_current: Recent satellite image
            image_historical: Image from same season, previous year
            region_name: Location name for region-specific analysis
            season: Season (monsoon, winter, summer) - auto-detected if None
        
        Returns:
            Disaster risk assessment
        """
        print("\n⚠️ Analyzing Disaster Risks...")
        
        # Calculate risk indicators
        indicators = self._calculate_risk_indicators(image_current, image_historical)
        
        # Assess each disaster type
        risks = {}
        
        # Flood Risk
        flood_risk = self._assess_flood_risk(indicators, region_name)
        risks['flood'] = flood_risk
        
        # Cyclone Risk (coastal regions only)
        if self._is_coastal_region(region_name):
            cyclone_risk = self._assess_cyclone_risk(indicators, region_name, season)
            risks['cyclone'] = cyclone_risk
        
        # Drought Risk
        drought_risk = self._assess_drought_risk(indicators)
        risks['drought'] = drought_risk
        
        # Landslide Risk (hilly regions)
        if self._is_hilly_region(region_name):
            landslide_risk = self._assess_landslide_risk(indicators)
            risks['landslide'] = landslide_risk
        
        # Determine highest risk
        highest_risk = max(risks.items(), key=lambda x: x[1]['score'])
        
        print(f"\n   Highest Risk: {highest_risk[0].upper()} ({highest_risk[1]['level']})")
        
        return {
            'risks': risks,
            'highest_risk': {
                'type': highest_risk[0],
                'level': highest_risk[1]['level'],
                'score': highest_risk[1]['score'],
                'probability': highest_risk[1]['probability']
            },
            'recommendations': self._get_disaster_recommendations(risks, region_name),
            'early_warning': bool(self._should_issue_warning(risks)) 
        }
    
    def _calculate_risk_indicators(self, current: np.ndarray, historical: np.ndarray) -> Dict[str, Any]:
        """Calculate various risk indicators"""
        if current.max() > 1.0:
            current = current / 255.0
        if historical.max() > 1.0:
            historical = historical / 255.0
        
        # NDVI (vegetation health)
        r_curr, g_curr = current[:,:,0], current[:,:,1]
        ndvi_current = (g_curr - r_curr) / (g_curr + r_curr + 1e-10)
        
        r_hist, g_hist = historical[:,:,0], historical[:,:,1]
        ndvi_historical = (g_hist - r_hist) / (g_hist + r_hist + 1e-10)
        
        # Water index
        b_curr = current[:,:,2]
        water_curr = (g_curr - b_curr) / (g_curr + b_curr + 1e-10)
        water_hist = (g_hist - historical[:,:,2]) / (g_hist + historical[:,:,2] + 1e-10)
        
        # Calculate changes
        indicators = {
            'ndvi_mean': float(ndvi_current.mean()),
            'ndvi_change': float(ndvi_current.mean() - ndvi_historical.mean()),
            'water_coverage_pct': float(((water_curr > 0.1).sum() / water_curr.size) * 100),
            'water_change_pct': float((((water_curr > 0.1).sum() - (water_hist > 0.1).sum()) / water_curr.size) * 100),
            'brightness_change': float(current.mean() - historical.mean()),
            'vegetation_loss_pct': float(((ndvi_historical > 0.3) & (ndvi_current < 0.2)).sum() / ndvi_current.size * 100)
        }
        
        return indicators
    
    def _assess_flood_risk(self, indicators: Dict[str, Any], region: str) -> Dict[str, Any]:
        """Assess flood risk"""
        score = 0
        
        # High water coverage increase
        if indicators['water_change_pct'] > 15:
            score += 40
        elif indicators['water_change_pct'] > 10:
            score += 25
        elif indicators['water_change_pct'] > 5:
            score += 10
        
        # Vegetation loss (reduces water absorption)
        if indicators['vegetation_loss_pct'] > 10:
            score += 30
        elif indicators['vegetation_loss_pct'] > 5:
            score += 15
        
        # Current water coverage
        if indicators['water_coverage_pct'] > 40:
            score += 20
        elif indicators['water_coverage_pct'] > 25:
            score += 10
        
        # Region-specific multiplier
        flood_prone_regions = ['bhubaneswar', 'puri', 'cuttack', 'brahmaputra']
        if any(prone in region.lower() for prone in flood_prone_regions):
            score *= 1.2
        
        score = min(score, 100)
        
        # Classify risk level
        if score > 70:
            level = "Critical"
            probability = ">80%"
        elif score > 50:
            level = "High"
            probability = "60-80%"
        elif score > 30:
            level = "Moderate"
            probability = "30-60%"
        else:
            level = "Low"
            probability = "<30%"
        
        return {
            'score': round(score, 2),
            'level': level,
            'probability': probability,
            'indicators': {
                'water_increase': f"+{indicators['water_change_pct']:.1f}%",
                'vegetation_loss': f"{indicators['vegetation_loss_pct']:.1f}%"
            }
        }
    
    def _assess_cyclone_risk(self, indicators: Dict[str, Any], region: str, season: str) -> Dict[str, Any]:
        """Assess cyclone risk (coastal regions)"""
        score = 0
        
        # Season factor (monsoon = higher risk)
        if season and 'monsoon' in season.lower():
            score += 30
        
        # Water temperature proxy (brightness in water)
        if indicators['water_coverage_pct'] > 20:
            score += 25
        
        # Coastal vulnerability
        high_risk_coastal = ['sundarbans', 'puri', 'paradip', 'gopalpur']
        if any(area in region.lower() for area in high_risk_coastal):
            score += 35
        
        score = min(score, 100)
        
        if score > 60:
            level = "High"
            probability = ">70%"
        elif score > 40:
            level = "Moderate"
            probability = "40-70%"
        else:
            level = "Low"
            probability = "<40%"
        
        return {
            'score': round(score, 2),
            'level': level,
            'probability': probability,
            'coastal_vulnerability': 'High' if score > 60 else 'Moderate'
        }
    
    def _assess_drought_risk(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """Assess drought risk"""
        score = 0
        
        # Low NDVI
        if indicators['ndvi_mean'] < 0.2:
            score += 40
        elif indicators['ndvi_mean'] < 0.3:
            score += 25
        
        # Decreasing water
        if indicators['water_change_pct'] < -10:
            score += 35
        elif indicators['water_change_pct'] < -5:
            score += 20
        
        # Low current water coverage
        if indicators['water_coverage_pct'] < 5:
            score += 25
        
        score = min(score, 100)
        
        if score > 60:
            level = "High"
        elif score > 35:
            level = "Moderate"
        else:
            level = "Low"
        
        return {
    'score': round(score, 2),
    'level': level,
    'probability': ">60%" if score > 60 else "Moderate" if score > 35 else "Low", # ADD THIS
    'water_depletion': f"{indicators['water_change_pct']:.1f}%"
}
    
    def _assess_landslide_risk(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """Assess landslide risk"""
        score = 0
        
        # Vegetation loss on slopes
        if indicators['vegetation_loss_pct'] > 15:
            score += 50
        elif indicators['vegetation_loss_pct'] > 8:
            score += 30
        
        # Brightness change (soil exposure)
        if abs(indicators['brightness_change']) > 0.2:
            score += 30
        
        score = min(score, 100)
        
        level = "High" if score > 50 else "Moderate" if score > 30 else "Low"
        
        return {
    'score': round(score, 2),
    'level': level,
    'probability': "High" if score > 50 else "Moderate" if score > 30 else "Low" # ADD THIS
}
    
    def _is_coastal_region(self, region: str) -> bool:
        """Check if region is coastal"""
        coastal = ['sundarbans', 'puri', 'paradip', 'chilika', 'gopalpur', 'coastal']
        return any(c in region.lower() for c in coastal)
    
    def _is_hilly_region(self, region: str) -> bool:
        """Check if region is hilly"""
        hilly = ['hill', 'mountain', 'ghat', 'koraput', 'rayagada']
        return any(h in region.lower() for h in hilly)
    
    def _get_disaster_recommendations(self, risks: Dict[str, Any], region: str) -> List[str]:
        """Generate disaster preparedness recommendations"""
        recommendations = []
        
        for disaster_type, risk_data in risks.items():
            if risk_data['level'] in ['High', 'Critical']:
                if disaster_type == 'flood':
                    recommendations.append(
                        f"FLOOD WARNING: {risk_data['probability']} probability. "
                        "1) Issue evacuation advisory for low-lying areas. "
                        "2) Prepare relief materials. "
                        "3) Alert NDRF teams. "
                        "4) Open emergency shelters."
                    )
                elif disaster_type == 'cyclone':
                    recommendations.append(
                        f"CYCLONE ALERT: {risk_data['probability']} probability. "
                        "1) Evacuate coastal villages. "
                        "2) Secure boats and equipment. "
                        "3) Stock food/water for 72 hours. "
                        "4) Activate cyclone shelters."
                    )
                elif disaster_type == 'drought':
                    recommendations.append(
                        "DROUGHT RISK: "
                        "1) Implement water conservation measures. "
                        "2) Provide tanker water to affected areas. "
                        "3) Support farmers with drought-resistant crops."
                    )
        
        if not recommendations:
            recommendations.append("No immediate disaster threats. Continue monitoring.")
        
        return recommendations
    
    def _should_issue_warning(self, risks: Dict[str, Any]) -> bool:
        """Determine if early warning should be issued"""
        for risk_data in risks.values():
            if risk_data['level'] in ['Critical', 'High'] and risk_data['score'] > 65:
                return True
        return False


class RegionSpecificRecommendations:
    """
    Generate location-specific environmental recommendations
    """
    
    def __init__(self):
        # Region-specific knowledge base
        self.region_profiles = {
            'sundarbans': {
                'primary_concern': 'mangrove_conservation',
                'native_species': ['Sundari tree', 'Gewa', 'Golpata'],
                'threats': ['cyclones', 'sea_level_rise', 'tiger_habitat_loss'],
                'interventions': ['mangrove_plantation', 'eco_tourism', 'tiger_conservation']
            },
            'chilika': {
                'primary_concern': 'wetland_health',
                'native_species': ['migratory_birds', 'Irrawaddy_dolphin'],
                'threats': ['pollution', 'siltation', 'encroachment'],
                'interventions': ['dredging', 'pollution_control', 'bird_sanctuaries']
            },
            'bhubaneswar': {
                'primary_concern': 'urban_green_cover',
                'threats': ['urbanization', 'air_pollution', 'water_depletion'],
                'interventions': ['urban_forests', 'rooftop_gardens', 'water_harvesting']
            }
        }
    
    def get_recommendations(self, region_name: str, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive region-specific recommendations
        
        Args:
            region_name: Name of the region
            analysis_results: Combined results from all analyses
        
        Returns:
            Detailed recommendations
        """
        print(f"\n📋 Generating Recommendations for {region_name}...")
        
        # Get region profile
        region_key = self._match_region(region_name)
        profile = self.region_profiles.get(region_key, {})
        
        recommendations = {
            'immediate_actions': [],
            'short_term_30days': [],
            'long_term_1year': [],
            'stakeholders_to_contact': [],
            'estimated_cost': None,
            'expected_impact': None
        }
        
        # Immediate actions (based on severity)
        if analysis_results.get('alert_level') in ['Critical', 'High']:
            recommendations['immediate_actions'].append(
                f"URGENT: Deploy field teams to {region_name} within 24 hours"
            )
            recommendations['stakeholders_to_contact'].extend([
                'Odisha Forest Department',
                'District Collector',
                'NDRF (if disaster risk)'
            ])
        
        # Region-specific recommendations
        if region_key == 'sundarbans':
            recommendations.update(self._sundarbans_recommendations(analysis_results))
        elif region_key == 'chilika':
            recommendations.update(self._chilika_recommendations(analysis_results))
        elif region_key == 'bhubaneswar':
            recommendations.update(self._bhubaneswar_recommendations(analysis_results))
        else:
            recommendations.update(self._generic_recommendations(analysis_results))
        
        print(f"   Generated {len(recommendations['immediate_actions'])} immediate actions")
        print(f"   {len(recommendations['stakeholders_to_contact'])} stakeholders identified")
        
        return recommendations
    
    def _sundarbans_recommendations(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Sundarbans-specific recommendations"""
        recs = {
            'immediate_actions': [],
            'short_term_30days': [],
            'long_term_1year': []
        }
        
        if results.get('mangrove_health_score', 100) < 60:
            recs['immediate_actions'].append(
                "Plant 5,000 Sundari tree saplings in degraded zones"
            )
            recs['short_term_30days'].append(
                "Engage local communities in mangrove nursery management"
            )
            recs['estimated_cost'] = "₹12-15 lakh for plantation"
        
        if results.get('disaster_risk', {}).get('cyclone', {}).get('level') == 'High':
            recs['immediate_actions'].append(
                "Reinforce cyclone shelters in 5 vulnerable villages"
            )
        
        recs['long_term_1year'] = [
            "Establish community-based mangrove monitoring program",
            "Create buffer zones around tiger reserves",
            "Install 10 early warning systems for storm surges"
        ]
        
        return recs
    
    def _chilika_recommendations(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Chilika Lake-specific recommendations"""
        recs = {
            'immediate_actions': [],
            'short_term_30days': [],
            'long_term_1year': []
        }
        
        if results.get('pollution_score', 0) > 50:
            recs['immediate_actions'].append(
                "Conduct water sampling at 10 polluted zones"
            )
            recs['short_term_30days'].append(
                "Install 5 wastewater treatment checkpoints"
            )
            recs['estimated_cost'] = "₹25-30 lakh for treatment systems"
        
        recs['long_term_1year'] = [
            "Dredge silted areas (priority: 5000 hectares)",
            "Create eco-tourism circuit to fund conservation",
            "Establish dolphin protection zones"
        ]
        
        return recs
    
    def _bhubaneswar_recommendations(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Bhubaneswar city-specific recommendations"""
        recs = {
            'immediate_actions': [],
            'short_term_30days': [],
            'long_term_1year': []
        }
        
        if results.get('urban_expansion_pct', 0) > 15:
            recs['short_term_30days'].append(
                "Designate 500 acres as green belt (no construction)"
            )
        
        recs['long_term_1year'] = [
            "Plant 100,000 trees in urban areas",
            "Create 20 rainwater harvesting systems in government buildings",
            "Establish 10 urban biodiversity parks"
        ]
        recs['estimated_cost'] = "₹2-3 crore for green infrastructure"
        
        return recs
    
    def _generic_recommendations(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generic recommendations for unspecified regions"""
        return {
            'immediate_actions': ["Conduct detailed field survey"],
            'short_term_30days': ["Establish baseline monitoring"],
            'long_term_1year': ["Develop conservation action plan"]
        }
    
    def _match_region(self, region_name: str) -> str:
        """Match region name to profile key"""
        region_lower = region_name.lower()
        for key in self.region_profiles.keys():
            if key in region_lower:
                return key
        return 'generic'


# Demo function
def demo_disaster_and_recommendations():
    """Demonstrate disaster prediction and recommendations"""
    from engines.data_pipeline import SatelliteDataPipeline, create_dummy_satellite_data
    import os
    
    print("\n" + "="*60)
    print("⚠️ DISASTER PREDICTION & RECOMMENDATIONS DEMO")
    print("="*60)
    
    # Create test data
    if not os.path.exists("./sample_data/raw/synthetic_satellite.jpg"):
        create_dummy_satellite_data()
    
    pipeline = SatelliteDataPipeline()
    
    # Load images
    current = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg") / 255.0
    historical = current.copy()
    historical[100:200, 100:200] *= 0.7  # Simulate change
    
    # Test 1: Disaster Prediction
    print("\n1️⃣ DISASTER RISK PREDICTION")
    predictor = DisasterPredictor()
    disaster_results = predictor.predict_disaster_risk(
        current, historical,
        region_name="Bhubaneswar",
        season="monsoon"
    )
    
    # Test 2: Region-Specific Recommendations
    print("\n2️⃣ REGION-SPECIFIC RECOMMENDATIONS")
    rec_engine = RegionSpecificRecommendations()
    
    # Simulate combined analysis results
    analysis_results = {
        'alert_level': 'High',
        'mangrove_health_score': 55,
        'pollution_score': 65,
        'disaster_risk': disaster_results
    }
    
    recommendations = rec_engine.get_recommendations(
        "Sundarbans Mangroves",
        analysis_results
    )
    
    print("\n📋 Recommendations Summary:")
    print(f"   Immediate Actions: {len(recommendations['immediate_actions'])}")
    for action in recommendations['immediate_actions']:
        print(f"   • {action}")
    
    return disaster_results, recommendations


if __name__ == "__main__":
    disaster_results, recommendations = demo_disaster_and_recommendations()
