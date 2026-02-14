"""
EcoSharp AI - ML Analysis Module
Detects changes, anomalies, and environmental patterns
"""

import numpy as np
import cv2
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import DBSCAN
from scipy import ndimage
import matplotlib.pyplot as plt
from datetime import datetime
import os


class EnvironmentalAnalyzer:
    """
    ML-powered environmental analysis
    Features:
    - Change detection (temporal comparison)
    - Anomaly detection (spatial outliers)
    - Trend prediction
    - Environmental index calculation
    """
    
    def __init__(self):
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        print("🔬 Environmental Analyzer initialized")

    def _ensure_8bit(self, mask: np.ndarray) -> np.ndarray:
        """FIX: Standardizes mask depth to prevent OpenCV crashes"""
        if mask.dtype != np.uint8:
            if mask.max() <= 1.0:
                return (mask * 255).astype(np.uint8)
            return mask.astype(np.uint8)
        return mask
    
    def detect_changes(self, image_current, image_past, threshold=0.15):
        """
        Detect changes between two time periods
        
        Args:
            image_current: Recent image (H, W, C) normalized [0,1]
            image_past: Historical image (same size)
            threshold: Change sensitivity (0-1), lower = more sensitive
        
        Returns:
            dict with change map, percentage, and classification
        """
        # Ensure same size
        if image_current.shape != image_past.shape:
            image_past = cv2.resize(image_past, 
                                   (image_current.shape[1], image_current.shape[0]))
        
        # Calculate difference
        diff = np.abs(image_current - image_past)
        
        # Multi-channel difference (consider all RGB)
        change_magnitude = np.mean(diff, axis=2)
        
        # Threshold to binary change map
        # FIX: Ensure 8-bit unsigned integer before passing to connectedComponents
        change_map_raw = (change_magnitude > threshold).astype(np.uint8)
        change_map = self._ensure_8bit(change_map_raw)
        
        # Calculate statistics
        change_percentage = (change_map.sum() / (change_map.size * 255 if change_map.max() > 1 else change_map.size)) * 100
        
        # Classify change severity
        if change_percentage < 5:
            severity = "Minimal"
            color = "green"
        elif change_percentage < 15:
            severity = "Moderate"
            color = "yellow"
        else:
            severity = "Significant"
            color = "red"
        
        # Identify change regions (connected components)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            change_map, connectivity=8
        )
        
        # Filter out small noise (< 50 pixels)
        major_changes = stats[1:, cv2.CC_STAT_AREA] > 50 if num_labels > 1 else []
        num_major_changes = np.sum(major_changes)
        
        results = {
            'change_detected': change_percentage > 5,
            'change_percentage': round(float(change_percentage), 2),
            'severity': severity,
            'severity_color': color,
            'change_map': change_map,
            'change_magnitude': change_magnitude,
            'num_change_regions': int(num_major_changes),
            'largest_change_area': int(stats[1:, cv2.CC_STAT_AREA].max()) if num_labels > 1 else 0
        }
        
        print(f"📊 Change Detection Results:")
        print(f"   Status: {'✅ Changes detected' if results['change_detected'] else '✅ No significant changes'}")
        print(f"   Area affected: {change_percentage:.2f}%")
        print(f"   Severity: {severity}")
        print(f"   Change regions: {num_major_changes}")
        
        return results
    
    def detect_anomalies(self, image, contamination=0.1):
        """
        Detect spatial anomalies (unusual patterns)
        """
        h, w, c = image.shape
        
        # Extract features from image patches
        patch_size = 16
        features = []
        positions = []
        
        for i in range(0, h - patch_size, patch_size):
            for j in range(0, w - patch_size, patch_size):
                patch = image[i:i+patch_size, j:j+patch_size]
                
                # Feature: mean color, std, texture
                feature_vec = [
                    patch.mean(),           # Overall brightness
                    patch.std(),            # Variation
                    patch[:,:,0].mean(),    # Red channel
                    patch[:,:,1].mean(),    # Green channel  
                    patch[:,:,2].mean(),    # Blue channel
                ]
                
                features.append(feature_vec)
                positions.append((i, j))
        
        features = np.array(features)
        
        # Train anomaly detector
        self.anomaly_detector.fit(features)
        predictions = self.anomaly_detector.predict(features)
        
        # Create anomaly map (FIX: Use 255 for standard 8-bit visual)
        anomaly_map = np.zeros((h, w), dtype=np.uint8)
        anomaly_locations = []
        
        for idx, pred in enumerate(predictions):
            if pred == -1:  # Anomaly
                i, j = positions[idx]
                anomaly_map[i:i+patch_size, j:j+patch_size] = 255
                anomaly_locations.append((i, j))
        
        anomaly_percentage = (anomaly_map.sum() / (anomaly_map.size * 255)) * 100
        
        results = {
            'anomalies_detected': len(anomaly_locations) > 0,
            'anomaly_percentage': round(float(anomaly_percentage), 2),
            'num_anomalies': len(anomaly_locations),
            'anomaly_map': anomaly_map,
            'anomaly_locations': anomaly_locations[:10]  # Top 10
        }
        
        print(f"🔍 Anomaly Detection Results:")
        print(f"   Anomalies found: {len(anomaly_locations)}")
        print(f"   Area affected: {anomaly_percentage:.2f}%")
        
        return results
    
    def calculate_environmental_indices(self, image):
        """
        Calculate various environmental health indices
        """
        # NDVI (using green as NIR proxy for RGB images)
        r = image[:, :, 0]
        g = image[:, :, 1]
        b = image[:, :, 2]
        
        # NDVI approximation
        ndvi = (g - r) / (g + r + 1e-10)
        ndvi = np.clip(ndvi, -1, 1)
        
        # Water Index (NDWI approximation)
        water_index = (b - g) / (b + g + 1e-10)
        
        # Urbanization Index (bright pixels, low vegetation)
        brightness = image.mean(axis=2)
        urban_index = brightness * (1 - ndvi)
        
        # Calculate scores
        vegetation_health = ((ndvi > 0.2).sum() / ndvi.size) * 100
        water_coverage = ((water_index > 0.1).sum() / water_index.size) * 100
        urban_coverage = ((urban_index > 0.5).sum() / urban_index.size) * 100
        
        indices = {
            'ndvi_mean': float(ndvi.mean()),
            'ndvi_map': ndvi,
            'vegetation_health_score': round(float(vegetation_health), 2),
            'water_coverage_percent': round(float(water_coverage), 2),
            'urban_coverage_percent': round(float(urban_coverage), 2),
            'water_index_map': water_index,
            'overall_health_score': round(float((vegetation_health + (100 - urban_coverage)) / 2), 2)
        }
        
        print(f"🌱 Environmental Indices:")
        print(f"   Vegetation Health: {vegetation_health:.1f}%")
        print(f"   Water Coverage: {water_coverage:.1f}%")
        print(f"   Urban Coverage: {urban_coverage:.1f}%")
        print(f"   Overall Health Score: {indices['overall_health_score']:.1f}/100")
        
        return indices
    
    def predict_trend(self, time_series_images, forecast_steps=3):
        """
        Predict future environmental changes based on historical data
        """
        # Extract NDVI over time
        ndvi_series = []
        for img in time_series_images:
            ndvi = self.calculate_environmental_indices(img)['ndvi_mean']
            ndvi_series.append(ndvi)
        
        ndvi_series = np.array(ndvi_series)
        
        # Simple linear trend
        time_points = np.arange(len(ndvi_series))
        coeffs = np.polyfit(time_points, ndvi_series, deg=1)
        
        # Predict future
        future_time = np.arange(len(ndvi_series), len(ndvi_series) + forecast_steps)
        predictions = np.polyval(coeffs, future_time)
        
        # Determine trend direction
        slope = coeffs[0]
        if slope > 0.01:
            trend = "Improving"
            trend_icon = "📈"
        elif slope < -0.01:
            trend = "Degrading"
            trend_icon = "📉"
        else:
            trend = "Stable"
            trend_icon = "➡️"
        
        results = {
            'trend': trend,
            'trend_icon': trend_icon,
            'slope': float(slope),
            'current_value': float(ndvi_series[-1]),
            'predicted_values': predictions.tolist(),
            'historical_values': ndvi_series.tolist()
        }
        
        print(f"📊 Trend Analysis:")
        print(f"   Trend: {trend_icon} {trend}")
        print(f"   Current NDVI: {ndvi_series[-1]:.3f}")
        print(f"   Predicted (next period): {predictions[0]:.3f}")
        
        return results
    
    def classify_land_use(self, image):
        """
        Classify land use types
        Categories: Forest, Water, Urban, Barren
        """
        # Feature extraction
        r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
        
        # Simple rule-based classification
        land_use_map = np.zeros(image.shape[:2], dtype=np.uint8)
        
        # Water (high blue, low red/green)
        water_mask = (b > 0.5) & (r < 0.3) & (g < 0.4)
        land_use_map[water_mask] = 1
        
        # Forest/vegetation (high green)
        veg_mask = (g > r) & (g > b) & (g > 0.4)
        land_use_map[veg_mask] = 2
        
        # Urban (high brightness, low vegetation)
        brightness = image.mean(axis=2)
        urban_mask = (brightness > 0.6) & ~veg_mask
        land_use_map[urban_mask] = 3
        
        # Barren (remaining)
        land_use_map[(land_use_map == 0)] = 4
        
        # Calculate percentages
        categories = {1: 'Water', 2: 'Vegetation', 3: 'Urban', 4: 'Barren'}
        
        distribution = {}
        for code, name in categories.items():
            percentage = ((land_use_map == code).sum() / land_use_map.size) * 100
            distribution[name] = round(float(percentage), 2)
        
        results = {
            'land_use_map': land_use_map,
            'distribution': distribution,
            'categories': categories
        }
        
        print(f"🗺️ Land Use Classification:")
        for name, percent in distribution.items():
            print(f"   {name}: {percent}%")
        
        return results
    
    def generate_alert_level(self, change_results, anomaly_results, indices):
        """
        Generate overall alert level based on all analyses
        """
        score = 0
        
        # Change detection score
        if change_results['change_percentage'] > 20: score += 3
        elif change_results['change_percentage'] > 10: score += 2
        elif change_results['change_percentage'] > 5: score += 1
        
        # Anomaly score
        if anomaly_results['anomaly_percentage'] > 10: score += 3
        elif anomaly_results['anomaly_percentage'] > 5: score += 2
        
        # Environmental health score
        if indices['overall_health_score'] < 40: score += 3
        elif indices['overall_health_score'] < 60: score += 2
        elif indices['overall_health_score'] < 75: score += 1
        
        # Determine alert level
        if score >= 7:
            alert = "CRITICAL"; color = "red"; emoji = "🚨"
        elif score >= 5:
            alert = "HIGH"; color = "orange"; emoji = "⚠️"
        elif score >= 3:
            alert = "MEDIUM"; color = "yellow"; emoji = "⚡"
        else:
            alert = "LOW"; color = "green"; emoji = "✅"
        
        return {
            'level': alert,
            'score': int(score),
            'color': color,
            'emoji': emoji,
            'message': f"{emoji} Alert Level: {alert} (Score: {score}/10)"
        }

def visualize_analysis_results(current, past, change_res, anomaly_res, 
                               indices, land_use, alert):
    """Create comprehensive visualization (original full code)"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'EcoSharp AI Analysis Results - {alert["message"]}', 
                fontsize=14, fontweight='bold')
    
    axes[0, 0].imshow(past); axes[0, 0].set_title('Past Image'); axes[0, 0].axis('off')
    axes[0, 1].imshow(current); axes[0, 1].set_title('Current Image'); axes[0, 1].axis('off')
    
    axes[0, 2].imshow(change_res['change_magnitude'], cmap='hot')
    axes[0, 2].set_title(f'Change Map ({change_res["change_percentage"]}%)'); axes[0, 2].axis('off')
    
    axes[1, 0].imshow(anomaly_res['anomaly_map'], cmap='Reds')
    axes[1, 0].set_title(f'Anomalies ({anomaly_res["num_anomalies"]} found)'); axes[1, 0].axis('off')
    
    ndvi = indices['ndvi_map']
    im = axes[1, 1].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[1, 1].set_title(f'NDVI (Health: {indices["vegetation_health_score"]:.1f}%)')
    axes[1, 1].axis('off'); plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
    
    land_use_colored = np.zeros((*land_use['land_use_map'].shape, 3))
    colors = {1: [0, 0, 1], 2: [0, 1, 0], 3: [0.5, 0.5, 0.5], 4: [0.8, 0.6, 0.4]}
    for code, color in colors.items():
        land_use_colored[land_use['land_use_map'] == code] = color
    
    axes[1, 2].imshow(land_use_colored); axes[1, 2].set_title('Land Use Classification'); axes[1, 2].axis('off')
    
    os.makedirs('./data/analysis', exist_ok=True)
    plt.savefig('./data/analysis/ml_analysis_results.jpg', dpi=150, bbox_inches='tight')
    plt.close()

def demo_ml_analysis():
    """Test full ML analysis module logic"""
    analyzer = EnvironmentalAnalyzer()
    # Dummy data for demo if needed
    current_img = np.random.rand(512, 512, 3)
    past_img = current_img.copy()
    past_img[100:200, 100:200, 1] += 0.2
    
    change_res = analyzer.detect_changes(current_img, past_img)
    anomaly_res = analyzer.detect_anomalies(current_img)
    indices = analyzer.calculate_environmental_indices(current_img)
    land_use = analyzer.classify_land_use(current_img)
    alert = analyzer.generate_alert_level(change_res, anomaly_res, indices)
    
    visualize_analysis_results(current_img, past_img, change_res, anomaly_res, indices, land_use, alert)
    return analyzer, change_res, anomaly_res, indices

if __name__ == "__main__":
    demo_ml_analysis()