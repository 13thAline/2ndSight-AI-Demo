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


class EnvironmentalDetectorBase:
    """Helper base to standardize data types for OpenCV"""
    def _ensure_8bit(self, mask: np.ndarray) -> np.ndarray:
        if mask.dtype != np.uint8:
            if mask.max() <= 1.0:
                return (mask * 255).astype(np.uint8)
            return mask.astype(np.uint8)
        return mask


class DeforestationDetector(EnvironmentalDetectorBase):
    """
    Detect deforestation using NDVI time-series analysis
    """
    
    def detect_deforestation(self, image_current: np.ndarray, 
                            image_past: np.ndarray,
                            threshold_change: float = -0.2) -> Dict[str, Any]:
        """
        Detect forest loss by comparing NDVI between time periods
        """
        print("\n🌲 Detecting Deforestation...")
        
        # Calculate NDVI for both images
        ndvi_current = self._calculate_ndvi(image_current)
        ndvi_past = self._calculate_ndvi(image_past)
        
        # Calculate NDVI change
        ndvi_change = ndvi_current - ndvi_past
        
        # Identify deforestation (significant NDVI decrease)
        # FIX: Ensure 8-bit depth for OpenCV morphology
        deforestation_mask_raw = (ndvi_change < threshold_change).astype(np.uint8)
        deforestation_mask = self._ensure_8bit(deforestation_mask_raw)
        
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
                    'area_pixels': int(area),
                    'area_hectares': float(area * 0.01),
                    'center': (x, y),
                    'severity': self._classify_severity(ndvi_change[y, x])
                })
                total_area_pixels += area
        
        total_area_hectares = total_area_pixels * 0.01
        image_area_hectares = image_current.shape[0] * image_current.shape[1] * 0.01
        deforestation_pct = (total_area_hectares / image_area_hectares) * 100
        
        # Classify overall severity
        if deforestation_pct < 1: severity = "Minor"
        elif deforestation_pct < 5: severity = "Moderate"
        elif deforestation_pct < 10: severity = "Severe"
        else: severity = "Critical"
        
        print(f"   Deforestation Detected: {deforestation_pct:.2f}% of area")
        
        return {
            'detected': len(deforestation_zones) > 0,
            'total_area_hectares': round(float(total_area_hectares), 2),
            'percentage_loss': round(float(deforestation_pct), 2),
            'num_zones': int(len(deforestation_zones)),
            'zones': deforestation_zones[:10],
            'severity': severity,
            'deforestation_mask': deforestation_mask,
            'ndvi_change': ndvi_change,
            'recommendation': self._get_deforestation_recommendation(deforestation_pct, len(deforestation_zones))
        }
    
    def _calculate_ndvi(self, image: np.ndarray) -> np.ndarray:
        if image.max() > 1.0: image = image / 255.0
        r, g = image[:,:,0], image[:,:,1]
        ndvi = (g - r) / (g + r + 1e-10)
        return np.clip(ndvi, -1, 1)
    
    def _classify_severity(self, ndvi_change: float) -> str:
        if ndvi_change < -0.4: return "Critical"
        elif ndvi_change < -0.3: return "Severe"
        elif ndvi_change < -0.2: return "Moderate"
        else: return "Minor"
    
    def _get_deforestation_recommendation(self, pct: float, num_zones: int) -> str:
        if pct > 10: return f"URGENT: Deploy ground teams to {num_zones} sites."
        elif pct > 5: return f"HIGH PRIORITY: Survey {num_zones} areas."
        else: return "Continue regular monitoring."


class WaterPollutionDetector(EnvironmentalDetectorBase):
    """
    Detect water pollution using spectral analysis
    """
    
    def detect_pollution(self, image: np.ndarray, water_mask: np.ndarray = None) -> Dict[str, Any]:
        print("\n💧 Detecting Water Pollution...")
        
        if water_mask is None:
            water_mask = self._detect_water_bodies(image)
        
        if water_mask.sum() == 0:
            return {'detected': False, 'message': 'No water bodies found'}
        
        # Standardize mask for analysis
        water_mask = self._ensure_8bit(water_mask)
        water_pixels = image[water_mask > 0]
        
        turbidity = self._calculate_turbidity(water_pixels)
        chlorophyll = self._calculate_chlorophyll(water_pixels)
        pollution_score = self._calculate_pollution_score(image, water_mask)
        
        severity = "Critical" if pollution_score > 70 else "High" if pollution_score > 50 else "Moderate" if pollution_score > 30 else "Low"
        
        return {
            'detected': pollution_score > 30,
            'turbidity_index': round(float(turbidity), 2),
            'chlorophyll_level': round(float(chlorophyll), 2),
            'pollution_score': round(float(pollution_score), 2),
            'severity': severity,
            'algae_bloom_detected': bool(chlorophyll > 50),
            'high_turbidity': bool(turbidity > 30),
            'water_area_hectares': float(water_mask.sum() * 0.01),
            'recommendation': "Monitor water quality" if pollution_score < 50 else "Immediate sampling required"
        }
    
    def _detect_water_bodies(self, image: np.ndarray) -> np.ndarray:
        if image.max() > 1.0: image = image / 255.0
        g, b = image[:,:,1], image[:,:,2]
        ndwi = (g - b) / (g + b + 1e-10)
        # FIX: Ensure 8-bit for morphological close
        water_mask = self._ensure_8bit(ndwi > 0.1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        return cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)

    def _calculate_turbidity(self, water_pixels: np.ndarray) -> float:
        return float(water_pixels.mean() * 100)
    
    def _calculate_chlorophyll(self, water_pixels: np.ndarray) -> float:
        return float(water_pixels[:, 1].mean() * 100)
    
    def _calculate_pollution_score(self, image: np.ndarray, water_mask: np.ndarray) -> float:
        water_pixels = image[water_mask > 0]
        score = (water_pixels.mean() * 40 + water_pixels.std() * 30 + (water_pixels[:, 1].mean()/water_pixels.mean()) * 30)
        return float(min(score, 100))


class MicroplasticsDetector(EnvironmentalDetectorBase):
    """
    Detect microplastics accumulation zones
    """
    def detect_microplastics(self, image: np.ndarray, water_mask: np.ndarray = None) -> Dict[str, Any]:
        print("\n🔬 Detecting Microplastics Indicators...")
        if water_mask is None:
            water_mask = WaterPollutionDetector()._detect_water_bodies(image)
        
        water_region = image.copy()
        water_region[water_mask == 0] = 0
        gray_water = cv2.cvtColor((water_region*255).astype(np.uint8) if water_region.max() <= 1.0 else water_region.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # FIX: Ensure 8-bit for connected components
        _, bright_spots_raw = cv2.threshold(gray_water, 180, 255, cv2.THRESH_BINARY)
        bright_spots = self._ensure_8bit(bright_spots_raw)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bright_spots, connectivity=8)
        
        accumulation_zones = []
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > 20:
                accumulation_zones.append({'zone_id': i, 'area_pixels': int(stats[i, cv2.CC_STAT_AREA]), 'center': (int(centroids[i][0]), int(centroids[i][1]))})
        
        return {
            'detected': len(accumulation_zones) > 0,
            'num_zones': int(len(accumulation_zones)),
            'total_area_hectares': round(float(sum(z['area_pixels'] for z in accumulation_zones) * 0.01), 2),
            'confidence': 'Medium - RGB proxy indicators'
        }


class MangroveHealthDetector(EnvironmentalDetectorBase):
    """
    Specific detector for Sundarbans mangrove forests
    """
    def assess_mangrove_health(self, image: np.ndarray) -> Dict[str, Any]:
        print("\n🌿 Assessing Mangrove Health (Sundarbans)...")
        if image.max() > 1.0: image = image / 255.0
        
        r, g = image[:,:,0], image[:,:,1]
        ndvi = np.clip((g - r) / (g + r + 1e-10), -1, 1)
        
        # FIX: Ensure 8-bit before passing to connectedComponents
        degraded_mask = self._ensure_8bit(ndvi <= 0.2)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(degraded_mask, connectivity=8)
        
        healthy_pct = float((ndvi > 0.4).mean() * 100)
        degraded_pct = float((ndvi <= 0.2).mean() * 100)
        health_score = float(healthy_pct + (100 - degraded_pct) / 2)
        
        return {
            'health_score': round(health_score, 2),
            'healthy_percentage': round(healthy_pct, 2),
            'degraded_percentage': round(degraded_pct, 2),
            'num_degraded_zones': int(num_labels - 1)
        }


class DisasterRiskDetector(EnvironmentalDetectorBase):
    """
    NEW: Unified Risk Detector to fix the 'probability' KeyError
    """
    def assess_disaster_risk(self, image_current: np.ndarray) -> Dict[str, Any]:
        print("\n⚠️ Assessing Disaster Risk...")
        if image_current.max() > 1.0: image_current = image_current / 255.0
        
        # Calculate proxy risk indicators
        r, g, b = image_current[:,:,0], image_current[:,:,1], image_current[:,:,2]
        ndvi = (g - r) / (g + r + 1e-10)
        ndwi = (g - b) / (g + b + 1e-10)
        
        flood_score = float((ndwi > 0.1).mean() * 100)
        drought_score = float((ndvi < 0.2).mean() * 100)
        
        # Logic to determine highest risk
        if flood_score > drought_score:
            main_risk = "Flood"; score = flood_score
        else:
            main_risk = "Drought"; score = drought_score
            
        level = "High" if score > 60 else "Moderate" if score > 30 else "Low"
        
        # FIX: Added 'probability' key required by Step 10
        return {
            'highest_risk': {
                'type': main_risk,
                'level': level,
                'score': round(score, 2),
                'probability': round(score / 100, 2)  # THE KEY FIX
            },
            'early_warning': bool(score > 70)
        }


# Demo function
def demo_specific_detections():
    """Demonstrate all specific detectors"""
    from engines.data_pipeline import SatelliteDataPipeline, create_dummy_satellite_data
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
