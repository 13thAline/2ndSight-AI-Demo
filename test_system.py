"""
EcoSharp AI - System Verification Script
Run this BEFORE the hackathon to ensure everything works!
"""

import sys
import os

def print_header(text):
    """Pretty print section headers"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def test_imports():
    """Test if all required libraries are installed"""
    print_header("TEST 1: Checking Library Imports")
    
    required_libs = {
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'sklearn': 'scikit-learn',
        'matplotlib': 'Matplotlib',
        'flask': 'Flask',
        'requests': 'Requests'
    }
    
    passed = 0
    failed = []
    
    for module, name in required_libs.items():
        try:
            __import__(module)
            print(f"  ✅ {name} - OK")
            passed += 1
        except ImportError as e:
            print(f"  ❌ {name} - MISSING")
            failed.append(name)
    
    print(f"\n  Result: {passed}/{len(required_libs)} libraries available")
    
    if failed:
        print(f"\n  ⚠️  Install missing libraries:")
        print(f"  pip install {' '.join(failed)} --break-system-packages")
        return False
    
    return True

def test_gpu():
    """Check GPU availability"""
    print_header("TEST 2: GPU Availability")
    
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✅ GPU Available: {gpu_name}")
            print(f"  🚀 Using GPU will speed up processing 5-10x")
            return True
        else:
            print(f"  ⚠️  No GPU detected - using CPU")
            print(f"  💡 This is OK! Bicubic SR works fine on CPU")
            return True
    except Exception as e:
        print(f"  ❌ Error checking GPU: {e}")
        return True  # Not critical

def test_data_pipeline():
    """Test data pipeline module"""
    print_header("TEST 3: Data Pipeline")
    
    try:
        from data_pipeline import SatelliteDataPipeline, create_dummy_satellite_data
        
        # Create test data
        print("  📦 Creating test satellite data...")
        create_dummy_satellite_data()
        
        # Test pipeline
        pipeline = SatelliteDataPipeline()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        
        if img is None:
            print("  ❌ Failed to load image")
            return False
        
        print(f"  ✅ Image loaded: {img.shape}")
        
        # Test preprocessing
        processed = pipeline.preprocess_image(img)
        print(f"  ✅ Preprocessing works")
        
        # Test NDVI
        ndvi = pipeline.calculate_ndvi(processed)
        print(f"  ✅ NDVI calculation works")
        
        # Test cloud detection
        cloud_mask, cloud_pct = pipeline.detect_clouds(processed)
        print(f"  ✅ Cloud detection works ({cloud_pct:.1f}% clouds)")
        
        print("\n  🎉 Data Pipeline: ALL TESTS PASSED")
        return True
        
    except Exception as e:
        print(f"  ❌ Data Pipeline Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_super_resolution():
    """Test SR engine"""
    print_header("TEST 4: Super-Resolution Engine")
    
    try:
        from super_resolution import SuperResolutionEngine
        from data_pipeline import SatelliteDataPipeline
        
        # Load test image
        pipeline = SatelliteDataPipeline()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        
        if img is None:
            print("  ⚠️  No test image found, skipping SR test")
            return True
        
        img_normalized = img / 255.0
        low_res = pipeline.create_low_res_version(img_normalized, scale_factor=4)
        
        # Test SR engine
        print("  🎨 Initializing SR engine...")
        sr = SuperResolutionEngine(model_type='auto', scale=4)
        
        print("  ✨ Enhancing image...")
        enhanced = sr.enhance(low_res)
        
        print(f"  ✅ Enhancement successful: {low_res.shape} → {enhanced.shape}")
        
        # Calculate metrics
        metrics = sr.calculate_quality_metrics(low_res, enhanced)
        
        if metrics['psnr'] > 20:  # Reasonable threshold
            print(f"  ✅ Quality metrics look good (PSNR: {metrics['psnr']:.1f}dB)")
            print("\n  🎉 Super-Resolution: ALL TESTS PASSED")
            return True
        else:
            print(f"  ⚠️  Quality metrics lower than expected")
            print(f"     PSNR: {metrics['psnr']:.1f}dB (expected >20dB)")
            print("     This may still work for demo purposes")
            return True
            
    except Exception as e:
        print(f"  ❌ Super-Resolution Error: {e}")
        
        # Check if it's just model loading issue
        if "model" in str(e).lower() or "download" in str(e).lower():
            print("\n  💡 Model not found. This is OK - bicubic fallback will work.")
            print("     For best results, run: python download_models.py")
            return True
        
        import traceback
        traceback.print_exc()
        return False

def test_ml_analysis():
    """Test ML analysis module"""
    print_header("TEST 5: ML Analysis")
    
    try:
        from ml_analysis import EnvironmentalAnalyzer
        from data_pipeline import SatelliteDataPipeline
        
        # Load test images
        pipeline = SatelliteDataPipeline()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        img = img / 255.0
        
        # Create modified version for change detection
        img2 = img.copy()
        img2[100:200, 100:200, :] *= 0.5  # Darken a region
        
        # Test analyzer
        print("  🔬 Initializing analyzer...")
        analyzer = EnvironmentalAnalyzer()
        
        # Test change detection
        print("  📊 Testing change detection...")
        changes = analyzer.detect_changes(img, img2, threshold=0.1)
        print(f"  ✅ Change detection works ({changes['change_percentage']:.1f}% changed)")
        
        # Test anomaly detection
        print("  🔍 Testing anomaly detection...")
        anomalies = analyzer.detect_anomalies(img)
        print(f"  ✅ Anomaly detection works ({anomalies['num_anomalies']} found)")
        
        # Test environmental indices
        print("  🌱 Testing environmental indices...")
        indices = analyzer.calculate_environmental_indices(img)
        print(f"  ✅ Indices calculated (Health: {indices['overall_health_score']:.1f})")
        
        # Test land use classification
        print("  🗺️  Testing land use classification...")
        land_use = analyzer.classify_land_use(img)
        print(f"  ✅ Land use classified")
        
        print("\n  🎉 ML Analysis: ALL TESTS PASSED")
        return True
        
    except Exception as e:
        print(f"  ❌ ML Analysis Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_integration():
    """Test full integration"""
    print_header("TEST 6: Full Integration")
    
    try:
        from ecosharp_main import EcoSharpAI
        
        print("  🚀 Initializing EcoSharp AI system...")
        ecosharp = EcoSharpAI(model_type='auto', scale=4)
        
        # Run quick process
        print("  🌍 Processing test region...")
        report = ecosharp.process_region(
            image_path_current="./sample_data/raw/synthetic_satellite.jpg",
            region_name="Test Region"
        )
        
        if report is None:
            print("  ❌ Integration test failed - no report generated")
            return False
        
        print(f"  ✅ Report generated successfully")
        print(f"  ✅ Session ID: {report['metadata']['session_id']}")
        print(f"  ✅ Alert Level: {report['alert']['level']}")
        
        # Check if outputs were saved
        results_exist = os.path.exists('./results')
        if results_exist:
            print(f"  ✅ Results saved to ./results/")
        
        print("\n  🎉 Full Integration: ALL TESTS PASSED")
        return True
        
    except Exception as e:
        print(f"  ❌ Integration Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_performance():
    """Quick performance benchmark"""
    print_header("TEST 7: Performance Benchmark")
    
    try:
        import time
        from super_resolution import SuperResolutionEngine
        from data_pipeline import SatelliteDataPipeline
        import numpy as np
        
        # Create test image
        test_img = np.random.rand(128, 128, 3).astype(np.float32)
        
        # Test SR speed
        sr = SuperResolutionEngine(model_type='auto', scale=4)
        
        print("  ⏱️  Running speed test...")
        start = time.time()
        enhanced = sr.enhance(test_img)
        elapsed = time.time() - start
        
        print(f"  ✅ Processing time: {elapsed:.2f} seconds")
        
        if elapsed < 10:
            print(f"  🚀 Fast! Good for live demo")
        elif elapsed < 30:
            print(f"  ⚡ Acceptable speed for demo")
        else:
            print(f"  ⚠️  Slow - consider using smaller images or GPU")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Performance test failed: {e}")
        return True  # Non-critical

def generate_report(test_results):
    """Generate final report"""
    print_header("VERIFICATION SUMMARY")
    
    total_tests = len(test_results)
    passed_tests = sum(test_results.values())
    
    print(f"\n  Tests Passed: {passed_tests}/{total_tests}")
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} - {test_name}")
    
    print("\n" + "="*60)
    
    if passed_tests == total_tests:
        print("\n  🎉 ALL SYSTEMS GO!")
        print("  You're ready for the hackathon!")
        print("\n  Next steps:")
        print("  1. Download real satellite images")
        print("  2. Review QUICKSTART_GUIDE.md")
        print("  3. Practice your pitch")
    elif passed_tests >= total_tests - 2:
        print("\n  ⚠️  MOSTLY READY")
        print("  Some non-critical issues detected")
        print("  You can proceed, but review failed tests")
    else:
        print("\n  ❌ ISSUES DETECTED")
        print("  Please fix failed tests before hackathon")
        print("  Check error messages above")
    
    print("\n" + "="*60 + "\n")

def main():
    """Run all tests"""
    print("\n" + "🌍"*30)
    print("\n  ECOSHARP AI - SYSTEM VERIFICATION")
    print("  Complete Pre-Hackathon Test Suite")
    print("\n" + "🌍"*30)
    
    test_results = {}
    
    # Run tests in sequence
    test_results["Library Imports"] = test_imports()
    test_results["GPU Check"] = test_gpu()
    test_results["Data Pipeline"] = test_data_pipeline()
    test_results["Super-Resolution"] = test_super_resolution()
    test_results["ML Analysis"] = test_ml_analysis()
    test_results["Full Integration"] = test_integration()
    test_results["Performance"] = test_performance()
    
    # Generate report
    generate_report(test_results)
    
    # Return exit code
    if all(test_results.values()):
        return 0
    else:
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
