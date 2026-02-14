"""
EcoSharp AI - Main Integration Module
Orchestrates the entire pipeline: Data → SR → Analysis → Output
"""

import numpy as np
import os
import cv2
from datetime import datetime
import json

from data_pipeline import SatelliteDataPipeline
from super_resolution import SuperResolutionEngine
from ml_analysis import EnvironmentalAnalyzer


class EcoSharpAI:
    """
    Main EcoSharp AI system
    One-stop solution for satellite image enhancement and analysis
    """
    
    def __init__(self, model_type='auto', scale=4):
        """Initialize all modules"""
        print("🚀 Initializing EcoSharp AI System...")
        
        self.pipeline = SatelliteDataPipeline()
        self.sr_engine = SuperResolutionEngine(model_type=model_type, scale=scale)
        self.analyzer = EnvironmentalAnalyzer()
        
        self.results_dir = "./results"
        os.makedirs(self.results_dir, exist_ok=True)
        
        print("✅ EcoSharp AI Ready!\n")
    
    def process_region(self, image_path_current, image_path_past=None, 
                      region_name="Unknown Region"):
        """
        Complete end-to-end processing
        
        Args:
            image_path_current: Path to current satellite image
            image_path_past: Path to historical image (optional)
            region_name: Name for reporting (e.g., "Chilika Lake")
        
        Returns:
            Complete analysis report dictionary
        """
        print(f"\n{'='*60}")
        print(f"🌍 Processing: {region_name}")
        print(f"{'='*60}\n")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{region_name.replace(' ', '_')}_{timestamp}"
        
        # ============ STEP 1: Load & Preprocess ============
        print("📥 STEP 1: Loading images...")
        current_img = self.pipeline.load_local_image(image_path_current)
        if current_img is None:
            print("❌ Failed to load current image")
            return None
        
        current_preprocessed = self.pipeline.preprocess_image(current_img)
        
        # Create low-res version for demo (simulating free satellite data)
        low_res_current = self.pipeline.create_low_res_version(
            current_preprocessed, scale_factor=4
        )
        
        # Load past image if provided
        if image_path_past:
            past_img = self.pipeline.load_local_image(image_path_past)
            past_preprocessed = self.pipeline.preprocess_image(past_img)
        else:
            past_preprocessed = None
        
        # ============ STEP 2: Super-Resolution Enhancement ============
        print("\n✨ STEP 2: Enhancing resolution with AI...")
        enhanced_current = self.sr_engine.enhance(low_res_current)
        
        # Calculate quality improvement
        quality_metrics = self.sr_engine.calculate_quality_metrics(
            low_res_current, enhanced_current
        )
        
        # ============ STEP 3: ML Analysis ============
        print("\n🔬 STEP 3: Running ML analysis...")
        
        # Environmental indices
        indices = self.analyzer.calculate_environmental_indices(enhanced_current)
        
        # Land use classification
        land_use = self.analyzer.classify_land_use(enhanced_current)
        
        # Change detection (if past image available)
        if past_preprocessed is not None:
            # Enhance past image too
            low_res_past = self.pipeline.create_low_res_version(
                past_preprocessed, scale_factor=4
            )
            enhanced_past = self.sr_engine.enhance(low_res_past)
            
            change_results = self.analyzer.detect_changes(
                enhanced_current, enhanced_past, threshold=0.12
            )
        else:
            change_results = {
                'change_detected': False,
                'change_percentage': 0,
                'message': 'No historical data provided'
            }
        
        # Anomaly detection
        anomaly_results = self.analyzer.detect_anomalies(enhanced_current)
        
        # Generate alert level
        alert = self.analyzer.generate_alert_level(
            change_results, anomaly_results, indices
        )
        
        # ============ STEP 4: Compile Results ============
        print("\n📊 STEP 4: Compiling report...")
        
        report = {
            'metadata': {
                'region_name': region_name,
                'processing_date': datetime.now().isoformat(),
                'session_id': session_id,
                'model_type': self.sr_engine.model_type,
                'enhancement_scale': f"{self.sr_engine.scale}x"
            },
            'quality_metrics': {
                'psnr_db': round(quality_metrics['psnr'], 2),
                'ssim_score': round(quality_metrics['ssim'], 4),
                'sharpness_improvement': round(quality_metrics['sharpness'], 2)
            },
            'environmental_health': {
                'overall_score': indices['overall_health_score'],
                'vegetation_health': indices['vegetation_health_score'],
                'water_coverage': indices['water_coverage_percent'],
                'urban_coverage': indices['urban_coverage_percent']
            },
            'change_detection': {
                'changes_found': change_results['change_detected'],
                'area_changed_percent': change_results.get('change_percentage', 0),
                'severity': change_results.get('severity', 'N/A')
            },
            'anomalies': {
                'anomalies_detected': anomaly_results['anomalies_detected'],
                'num_anomalies': anomaly_results['num_anomalies'],
                'area_affected_percent': anomaly_results['anomaly_percentage']
            },
            'land_use': land_use['distribution'],
            'alert': alert,
            'recommendations': self._generate_recommendations(
                change_results, anomaly_results, indices, alert
            )
        }
        
        # ============ STEP 5: Save Everything ============
        print("\n💾 STEP 5: Saving outputs...")
        self._save_results(session_id, report, {
            'low_res': low_res_current,
            'enhanced': enhanced_current,
            'past': enhanced_past if past_preprocessed is not None else None
        }, change_results, anomaly_results, indices)
        
        # ============ STEP 6: Print Summary ============
        self._print_summary(report)
        
        return report
    
    def _generate_recommendations(self, change_res, anomaly_res, indices, alert):
        """Generate actionable recommendations"""
        recommendations = []
        
        # Based on alert level
        if alert['level'] in ['CRITICAL', 'HIGH']:
            recommendations.append({
                'priority': 'URGENT',
                'action': 'Deploy ground verification teams immediately',
                'reason': f"Alert level {alert['level']} detected"
            })
        
        # Based on vegetation health
        if indices['vegetation_health_score'] < 50:
            recommendations.append({
                'priority': 'HIGH',
                'action': 'Initiate reforestation program',
                'reason': f"Low vegetation health ({indices['vegetation_health_score']:.1f}%)"
            })
        
        # Based on changes
        if change_res.get('change_percentage', 0) > 15:
            recommendations.append({
                'priority': 'HIGH',
                'action': 'Investigate cause of land cover changes',
                'reason': f"{change_res['change_percentage']:.1f}% area changed"
            })
        
        # Based on anomalies
        if anomaly_res['num_anomalies'] > 5:
            recommendations.append({
                'priority': 'MEDIUM',
                'action': 'Inspect anomaly locations for illegal activities',
                'reason': f"{anomaly_res['num_anomalies']} unusual patterns detected"
            })
        
        # Default recommendation
        if not recommendations:
            recommendations.append({
                'priority': 'LOW',
                'action': 'Continue regular monitoring',
                'reason': 'No critical issues detected'
            })
        
        return recommendations
    
    def _save_results(self, session_id, report, images, change_res, 
                     anomaly_res, indices):
        """Save all outputs"""
        session_dir = f"{self.results_dir}/{session_id}"
        os.makedirs(session_dir, exist_ok=True)
        
        # Save JSON report
        with open(f"{session_dir}/report.json", 'w') as f:
            # json.dump(report, f, indent=2)
            json.dump(report, f, indent=2, default=self._json_serializer)
             # Save images
        import cv2
        for name, img in images.items():
            if img is not None:
                img_uint8 = (img * 255).astype(np.uint8)
                cv2.imwrite(
                    f"{session_dir}/{name}.jpg",
                    cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
                )
        
        # Save visualizations
        self._create_visualizations(session_dir, images, change_res, 
                                   anomaly_res, indices, report['alert'])
        
        print(f"✅ All results saved to: {session_dir}")
    def _json_serializer(self, obj):
    
    
        if isinstance(obj, (np.integer, np.floating, np.ndarray)):
            return obj.item()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, bytes):
            return obj.decode('utf-8')
        elif isinstance(obj, dict):
            return {k: self._json_serializer(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._json_serializer(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(self._json_serializer(v) for v in obj)

    
    
    
        # # Save images
        # import cv2
        # for name, img in images.items():
        #     if img is not None:
        #         img_uint8 = (img * 255).astype(np.uint8)
        #         cv2.imwrite(
        #             f"{session_dir}/{name}.jpg",
        #             cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        #         )
        
        # # Save visualizations
        # self._create_visualizations(session_dir, images, change_res, 
        #                            anomaly_res, indices, report['alert'])
        
        # print(f"✅ All results saved to: {session_dir}")
    
    def _create_visualizations(self, session_dir, images, change_res, 
                              anomaly_res, indices, alert):
        """Create visual outputs"""
        import matplotlib.pyplot as plt
        
        # Main comparison figure
        fig = plt.figure(figsize=(16, 10))
        
        # Title
        fig.suptitle(f'EcoSharp AI Analysis - {alert["message"]}',
                    fontsize=16, fontweight='bold')
        
        # Layout: 3 rows, 3 columns
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Row 1: Before → After comparison
        ax1 = fig.add_subplot(gs[0, 0])
        h, w = images['enhanced'].shape[:2]
        low_res_display = cv2.resize(images['low_res'], (w, h), 
                                    interpolation=cv2.INTER_CUBIC)
        ax1.imshow(low_res_display)
        ax1.set_title('Input (Low-Res 10m)', fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(images['enhanced'])
        ax2.set_title('Enhanced (AI 2.5m)', fontweight='bold')
        ax2.axis('off')
        
        # Quality metrics box
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axis('off')
        metrics_text = (
            f"ENHANCEMENT QUALITY\n"
            f"{'─'*25}\n"
            f"Resolution: 4x improved\n"
            f"Sharpness: +{change_res.get('change_percentage', 0):.0f}%\n"
            f"Model: {self.sr_engine.model_type.upper()}\n"
        )
        ax3.text(0.1, 0.5, metrics_text, transform=ax3.transAxes,
                fontsize=11, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Row 2: Analysis maps
        ax4 = fig.add_subplot(gs[1, 0])
        if 'change_magnitude' in change_res:
            im = ax4.imshow(change_res['change_magnitude'], cmap='hot')
            plt.colorbar(im, ax=ax4, fraction=0.046)
        ax4.set_title(f'Change Map ({change_res.get("change_percentage", 0):.1f}%)')
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 1])
        im = ax5.imshow(indices['ndvi_map'], cmap='RdYlGn', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax5, fraction=0.046)
        ax5.set_title(f'Vegetation Health (NDVI)')
        ax5.axis('off')
        
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.imshow(anomaly_res['anomaly_map'], cmap='Reds')
        ax6.set_title(f'Anomalies ({anomaly_res["num_anomalies"]} found)')
        ax6.axis('off')
        
        # Row 3: Stats and recommendations
        ax7 = fig.add_subplot(gs[2, :])
        ax7.axis('off')
        
        summary_text = (
            f"ENVIRONMENTAL HEALTH SUMMARY\n"
            f"{'═'*80}\n"
            f"Overall Health Score: {indices['overall_health_score']:.1f}/100  |  "
            f"Vegetation: {indices['vegetation_health_score']:.1f}%  |  "
            f"Water: {indices['water_coverage_percent']:.1f}%  |  "
            f"Urban: {indices['urban_coverage_percent']:.1f}%\n"
            f"Alert: {alert['emoji']} {alert['level']}  |  "
            f"Changes: {change_res.get('change_percentage', 0):.1f}%  |  "
            f"Anomalies: {anomaly_res['num_anomalies']}\n"
        )
        
        ax7.text(0.05, 0.5, summary_text, transform=ax7.transAxes,
                fontsize=12, verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        plt.savefig(f"{session_dir}/analysis_dashboard.jpg", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    def _print_summary(self, report):
        """Print human-readable summary"""
        print("\n" + "="*60)
        print("📋 ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"\n🌍 Region: {report['metadata']['region_name']}")
        print(f"📅 Date: {report['metadata']['processing_date']}")
        
        print(f"\n✨ Enhancement Quality:")
        print(f"   PSNR: {report['quality_metrics']['psnr_db']} dB")
        print(f"   SSIM: {report['quality_metrics']['ssim_score']}")
        
        print(f"\n🌱 Environmental Health:")
        print(f"   Overall Score: {report['environmental_health']['overall_score']}/100")
        print(f"   Vegetation: {report['environmental_health']['vegetation_health']}%")
        
        print(f"\n{report['alert']['emoji']} Alert: {report['alert']['level']}")
        
        print(f"\n💡 Recommendations:")
        for rec in report['recommendations']:
            print(f"   [{rec['priority']}] {rec['action']}")
            print(f"        → {rec['reason']}")
        
        print("\n" + "="*60 + "\n")


# Quick demo function
def quick_demo():
    """Run a quick demonstration"""
    print("🎬 Running EcoSharp AI Quick Demo...\n")
    
    # Initialize system
    ecosharp = EcoSharpAI(model_type='auto', scale=4)
    
    # Create demo data if needed
    from data_pipeline import create_dummy_satellite_data
    import os
    
    if not os.path.exists("./sample_data/raw/synthetic_satellite.jpg"):
        create_dummy_satellite_data()
    
    # Process a region
    report = ecosharp.process_region(
        image_path_current="./sample_data/raw/synthetic_satellite.jpg",
        image_path_past=None,  # No historical data for demo
        region_name="Bhubaneswar Wetlands"
    )
    
    return ecosharp, report


if __name__ == "__main__":
    ecosharp, report = quick_demo()
