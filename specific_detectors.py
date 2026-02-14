"""
EcoSharp AI - Specific Environmental Detection Module
Advanced detectors for:
- Deforestation
- Water Pollution  
- Microplastics
- Mangrove Health (Sundarbans specific)
- Disaster Risk Assessment
"""

import numpy as np
import cv2
from typing import Dict, List, Any
from scipy import ndimage


class DeforestationDetector:
    """
    Detect deforestation using NDVI time-series analysis
    """
    
    def detect_deforestation(self, image_current: np.ndarray, 
                            image_past: np.ndarray,
                            threshold_change: float = -0.2) -> Dict[str, Any]:
        """
        Detect forest loss by comparing NDVI between time periods
        
        Args:
            image_current: Recent satellite image
            image_past: Historical image (same season, previous year)
            threshold_change: NDVI decrease threshold (default: -0.2)
        
        Returns:
            Deforestation analysis results
        """
        print("\n🌲 Detecting Deforestation...")
        
        # Calculate NDVI for both images
        ndvi_current = self._calculate_ndvi(image_current)
        ndvi_past = self._calculate_ndvi(image_past)
        
        # Calculate NDVI change
        ndvi_change = ndvi_current - ndvi_past
        
        # Identify deforestation (significant NDVI decrease)
        deforestation_mask = (ndvi_change < threshold_change).astype(np.uint8)
        
        # Filter out small patches (noise)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        deforestation_mask = cv2.morphologyEx(deforestation_mask, cv2.MORPH_OPEN, kernel)
        
        # Find deforestation zones
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            deforestation_mask, connectivity=8
        )
        
        # Analyze zones (ignore background = 0)
        deforestation_zones = []
        total_area_pixels = 0
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 50:  # Minimum 50 pixels (~ 0.5 hectares at 10m resolution)
                x, y = int(centroids[i][0]), int(centroids[i][1])
                deforestation_zones.append({
                    'zone_id': i,
                    'area_pixels': area,
                    'area_hectares': area * 0.01,  # 10m pixel = 0.01 ha
                    'center': (x, y),
                    'severity': self._classify_severity(ndvi_change[y, x])
                })
                total_area_pixels += area
        
        total_area_hectares = total_area_pixels * 0.01
        image_area_hectares = image_current.shape[0] * image_current.shape[1] * 0.01
        deforestation_pct = (total_area_hectares / image_area_hectares) * 100
        
        # Classify overall severity
        if deforestation_pct < 1:
            severity = "Minor"
        elif deforestation_pct < 5:
            severity = "Moderate"
        elif deforestation_pct < 10:
            severity = "Severe"
        else:
            severity = "Critical"
        
        print(f"   Deforestation Detected: {deforestation_pct:.2f}% of area")
        print(f"   Total Loss: {total_area_hectares:.1f} hectares")
        print(f"   Number of Zones: {len(deforestation_zones)}")
        print(f"   Severity: {severity}")
        
        return {
            'detected': len(deforestation_zones) > 0,
            'total_area_hectares': round(total_area_hectares, 2),
            'percentage_loss': round(deforestation_pct, 2),
            'num_zones': len(deforestation_zones),
            'zones': deforestation_zones[:10],  # Top 10 zones
            'severity': severity,
            'deforestation_mask': deforestation_mask,
            'ndvi_change': ndvi_change,
            'recommendation': self._get_deforestation_recommendation(
                deforestation_pct, len(deforestation_zones)
            )
        }
    
    def _calculate_ndvi(self, image: np.ndarray) -> np.ndarray:
        """Calculate NDVI (using green as NIR proxy for RGB images)"""
        if image.max() > 1.0:
            image = image / 255.0
        
        r, g = image[:,:,0], image[:,:,1]
        ndvi = (g - r) / (g + r + 1e-10)
        return np.clip(ndvi, -1, 1)
    
    def _classify_severity(self, ndvi_change: float) -> str:
        """Classify severity of NDVI change"""
        if ndvi_change < -0.4:
            return "Critical"
        elif ndvi_change < -0.3:
            return "Severe"
        elif ndvi_change < -0.2:
            return "Moderate"
        else:
            return "Minor"
    
    def _get_deforestation_recommendation(self, pct: float, num_zones: int) -> str:
        """Generate action recommendation"""
        if pct > 10:
            return ("URGENT: Deploy ground teams immediately. "
                   f"Investigate {num_zones} deforestation sites. "
                   "Alert Forest Department and local authorities.")
        elif pct > 5:
            return (f"HIGH PRIORITY: Conduct field survey of {num_zones} affected areas. "
                   "Initiate reforestation program within 30 days.")
        elif pct > 1:
            return (f"Monitor {num_zones} affected zones closely. "
                   "Plan tree plantation for next season.")
        else:
            return "Continue regular monitoring. No immediate action required."


class WaterPollutionDetector:
    """
    Detect water pollution using spectral analysis
    """
    
    def detect_pollution(self, image: np.ndarray, water_mask: np.ndarray = None) -> Dict[str, Any]:
        """
        Detect water pollution indicators
        
        Args:
            image: Satellite image
            water_mask: Optional mask of water bodies (if None, auto-detected)
        
        Returns:
            Water pollution analysis
        """
        print("\n💧 Detecting Water Pollution...")
        
        if water_mask is None:
            water_mask = self._detect_water_bodies(image)
        
        if water_mask.sum() == 0:
            return {'detected': False, 'message': 'No water bodies found'}
        
        # Extract water pixels
        water_pixels = image[water_mask.astype(bool)]
        
        # Calculate water quality indices
        turbidity = self._calculate_turbidity(water_pixels)
        chlorophyll = self._calculate_chlorophyll(water_pixels)
        pollution_score = self._calculate_pollution_score(image, water_mask)
        
        # Detect specific pollution types
        algae_bloom = chlorophyll > 50  # High chlorophyll indicates algae
        high_turbidity = turbidity > 30  # Sediment/waste
        
        # Pollution severity
        if pollution_score > 70:
            severity = "Critical"
        elif pollution_score > 50:
            severity = "High"
        elif pollution_score > 30:
            severity = "Moderate"
        else:
            severity = "Low"
        
        print(f"   Turbidity Index: {turbidity:.1f}")
        print(f"   Chlorophyll Level: {chlorophyll:.1f}")
        print(f"   Pollution Score: {pollution_score:.1f}/100")
        print(f"   Severity: {severity}")
        
        return {
            'detected': pollution_score > 30,
            'turbidity_index': round(turbidity, 2),
            'chlorophyll_level': round(chlorophyll, 2),
            'pollution_score': round(pollution_score, 2),
            'severity': severity,
            'algae_bloom_detected': algae_bloom,
            'high_turbidity': high_turbidity,
            'water_area_hectares': (water_mask.sum() * 0.01),
            'recommendation': self._get_pollution_recommendation(
                pollution_score, algae_bloom, high_turbidity
            )
        }
    
    def _detect_water_bodies(self, image: np.ndarray) -> np.ndarray:
        """Auto-detect water bodies using NDWI"""
        if image.max() > 1.0:
            image = image / 255.0
        
        g, b = image[:,:,1], image[:,:,2]
        ndwi = (g - b) / (g + b + 1e-10)
        water_mask = (ndwi > 0.1).astype(np.uint8)
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)
        
        return water_mask
    
    def _calculate_turbidity(self, water_pixels: np.ndarray) -> float:
        """Estimate turbidity from pixel brightness"""
        # Higher brightness in water = more suspended particles
        turbidity = water_pixels.mean() * 100
        return turbidity
    
    def _calculate_chlorophyll(self, water_pixels: np.ndarray) -> float:
        """Estimate chlorophyll from green channel"""
        # High green = algae/phytoplankton
        green_intensity = water_pixels[:, 1].mean() * 100
        return green_intensity
    
    def _calculate_pollution_score(self, image: np.ndarray, water_mask: np.ndarray) -> float:
        """Overall pollution score (0-100)"""
        water_pixels = image[water_mask.astype(bool)]
        
        # Factors
        brightness = water_pixels.mean() * 100
        color_deviation = water_pixels.std() * 100
        green_ratio = water_pixels[:, 1].mean() / (water_pixels.mean() + 1e-10)
        
        # Weighted score
        score = (brightness * 0.4 + color_deviation * 0.3 + green_ratio * 100 * 0.3)
        return min(score, 100)
    
    def _get_pollution_recommendation(self, score: float, algae: bool, turbidity: bool) -> str:
        """Generate action recommendation"""
        recommendations = []
        
        if score > 70:
            recommendations.append("CRITICAL: Immediate water sampling required")
            recommendations.append("Alert local water authorities")
        elif score > 50:
            recommendations.append("Schedule water quality testing within 7 days")
        
        if algae:
            recommendations.append("Algae bloom detected - check for nutrient pollution")
        
        if turbidity:
            recommendations.append("High turbidity - investigate sediment/waste sources")
        
        return " | ".join(recommendations) if recommendations else "Monitor regularly"


class MicroplasticsDetector:
    """
    Detect microplastics accumulation zones
    """
    
    def detect_microplastics(self, image: np.ndarray, water_mask: np.ndarray = None) -> Dict[str, Any]:
        """
        Detect potential microplastics accumulation
        
        Note: Direct microplastics detection requires hyperspectral data.
        This uses proxy indicators from RGB satellite imagery.
        """
        print("\n🔬 Detecting Microplastics Indicators...")
        
        if water_mask is None:
            detector = WaterPollutionDetector()
            water_mask = detector._detect_water_bodies(image)
        
        # Microplastics appear as bright spots in water
        water_region = image.copy()
        water_region[~water_mask.astype(bool)] = 0
        
        # Convert to grayscale for analysis
        gray_water = cv2.cvtColor(water_region, cv2.COLOR_RGB2GRAY)
        
        # Detect bright anomalies (potential plastic accumulation)
        _, bright_spots = cv2.threshold(gray_water, 180, 255, cv2.THRESH_BINARY)
        
        # Find accumulation zones
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            bright_spots, connectivity=8
        )
        
        accumulation_zones = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 20:  # Minimum size threshold
                x, y = int(centroids[i][0]), int(centroids[i][1])
                accumulation_zones.append({
                    'zone_id': i,
                    'area_pixels': area,
                    'center': (x, y),
                    'confidence': 'Medium'  # RGB alone = medium confidence
                })
        
        total_area = sum(z['area_pixels'] for z in accumulation_zones) * 0.01  # hectares
        
        print(f"   Potential Accumulation Zones: {len(accumulation_zones)}")
        print(f"   Total Affected Area: {total_area:.2f} hectares")
        
        return {
            'detected': len(accumulation_zones) > 0,
            'num_zones': len(accumulation_zones),
            'zones': accumulation_zones[:5],
            'total_area_hectares': round(total_area, 2),
            'confidence': 'Medium - RGB proxy indicators',
            'recommendation': (
                "High confidence detection requires hyperspectral satellite data. "
                "Conduct water sampling at detected zones for confirmation. "
                f"Priority zones: {[z['center'] for z in accumulation_zones[:3]]}"
            )
        }


class MangroveHealthDetector:
    """
    Specific detector for Sundarbans mangrove forests
    """
    
    def assess_mangrove_health(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Assess mangrove forest health using vegetation indices
        """
        print("\n🌿 Assessing Mangrove Health (Sundarbans)...")
        
        # Calculate NDVI
        if image.max() > 1.0:
            image = image / 255.0
        
        r, g = image[:,:,0], image[:,:,1]
        ndvi = (g - r) / (g + r + 1e-10)
        ndvi = np.clip(ndvi, -1, 1)
        
        # Mangrove-specific thresholds
        healthy_mangrove = (ndvi > 0.4).astype(np.uint8)
        stressed_mangrove = ((ndvi > 0.2) & (ndvi <= 0.4)).astype(np.uint8)
        degraded = (ndvi <= 0.2).astype(np.uint8)
        
        # Calculate areas
        total_pixels = image.shape[0] * image.shape[1]
        healthy_pct = (healthy_mangrove.sum() / total_pixels) * 100
        stressed_pct = (stressed_mangrove.sum() / total_pixels) * 100
        degraded_pct = (degraded.sum() / total_pixels) * 100
        
        # Overall health score
        health_score = (healthy_pct * 1.0 + stressed_pct * 0.5) / (healthy_pct + stressed_pct + degraded_pct + 1e-10) * 100
        
        # Determine plantation priority zones
        plantation_needed = self._identify_plantation_zones(image, degraded)
        
        print(f"   Healthy Mangroves: {healthy_pct:.1f}%")
        print(f"   Stressed Mangroves: {stressed_pct:.1f}%")
        print(f"   Degraded Areas: {degraded_pct:.1f}%")
        print(f"   Overall Health Score: {health_score:.1f}/100")
        
        return {
            'health_score': round(health_score, 2),
            'healthy_percentage': round(healthy_pct, 2),
            'stressed_percentage': round(stressed_pct, 2),
            'degraded_percentage': round(degraded_pct, 2),
            'plantation_zones': plantation_needed,
            'recommendation': self._get_mangrove_recommendation(health_score, degraded_pct)
        }
    
    def _identify_plantation_zones(self, image: np.ndarray, degraded_mask: np.ndarray) -> List:
        """Identify priority zones for mangrove plantation"""
        # Find connected degraded regions
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            degraded_mask, connectivity=8
        )
        
        zones = []
        for i in range(1, min(num_labels, 6)):  # Top 5 zones
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 100:  # Minimum 1 hectare
                x, y = int(centroids[i][0]), int(centroids[i][1])
                zones.append({
                    'zone_id': i,
                    'area_hectares': area * 0.01,
                    'center': (x, y),
                    'priority': 'High' if area > 500 else 'Medium'
                })
        
        return zones
    
    def _get_mangrove_recommendation(self, health_score: float, degraded_pct: float) -> str:
        """Generate mangrove-specific recommendations"""
        if health_score < 40:
            return (f"CRITICAL: {degraded_pct:.1f}% area degraded. "
                   "Immediate restoration required. Plant 10,000+ saplings. "
                   "Engage local communities in Sundarbans conservation.")
        elif health_score < 60:
            return (f"Plant mangrove saplings in {degraded_pct:.1f}% degraded areas. "
                   "Focus on priority zones. Estimated 5,000 saplings needed.")
        else:
            return "Mangrove health is good. Continue monitoring and protection."


# Demo function
def demo_specific_detections():
    """Demonstrate all specific detectors"""
    from data_pipeline import SatelliteDataPipeline, create_dummy_satellite_data
    import os
    
    print("\n" + "="*60)
    print("🔬 SPECIFIC ENVIRONMENTAL DETECTION DEMO")
    print("="*60)
    
    # Create test data if needed
    if not os.path.exists("./sample_data/raw/synthetic_satellite.jpg"):
        create_dummy_satellite_data()
    
    pipeline = SatelliteDataPipeline()
    
    # Load images
    current_img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
    current_img = current_img / 255.0
    
    # Create "past" image with some changes
    past_img = current_img.copy()
    past_img[100:200, 100:200, 1] += 0.2  # Simulate deforestation
    past_img = np.clip(past_img, 0, 1)
    
    # Test 1: Deforestation
    print("\n1️⃣ DEFORESTATION DETECTION")
    deforest_detector = DeforestationDetector()
    deforest_results = deforest_detector.detect_deforestation(current_img, past_img)
    
    # Test 2: Water Pollution
    print("\n2️⃣ WATER POLLUTION DETECTION")
    pollution_detector = WaterPollutionDetector()
    pollution_results = pollution_detector.detect_pollution(current_img)
    
    # Test 3: Microplastics
    print("\n3️⃣ MICROPLASTICS DETECTION")
    micro_detector = MicroplasticsDetector()
    micro_results = micro_detector.detect_microplastics(current_img)
    
    # Test 4: Mangrove Health
    print("\n4️⃣ MANGROVE HEALTH ASSESSMENT")
    mangrove_detector = MangroveHealthDetector()
    mangrove_results = mangrove_detector.assess_mangrove_health(current_img)
    
    print("\n✅ All specific detections complete!")
    
    return {
        'deforestation': deforest_results,
        'pollution': pollution_results,
        'microplastics': micro_results,
        'mangrove': mangrove_results
    }


if __name__ == "__main__":
    results = demo_specific_detections()
