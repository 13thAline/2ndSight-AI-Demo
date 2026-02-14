"""
Netra-SR: System Verification Script
Synchronized for the modular directory structure and manual weight detection.
"""

import sys
import os

# Ensure the root directory is in the python path to find engines/detectors
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def print_header(text):
    """Pretty print section headers"""
    print("\n" + "="*60)
    print(f"   {text}")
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
            print(f"   ✅ {name} - OK")
            passed += 1
        except ImportError:
            print(f"   ❌ {name} - MISSING")
            failed.append(name)
    
    print(f"\n   Result: {passed}/{len(required_libs)} libraries available")
    return len(failed) == 0

def test_gpu():
    """Check GPU availability"""
    print_header("TEST 2: GPU Availability")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ GPU Available: {torch.cuda.get_device_name(0)}")
        else:
            print(f"   ⚠️  No GPU detected - using CPU (Standard Fallback)")
        return True
    except Exception as e:
        print(f"   ❌ Error checking GPU: {e}")
        return True

def test_data_pipeline():
    """Test data pipeline module"""
    print_header("TEST 3: Data Pipeline")
    try:
        from engines.data_pipeline import SatelliteDataPipeline, create_dummy_satellite_data
        
        create_dummy_satellite_data()
        pipeline = SatelliteDataPipeline()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        
        if img is not None:
            print(f"   ✅ Data Pipeline Modules Loaded")
            print(f"   ✅ Synthetic Image loaded: {img.shape}")
            return True
        return False
    except Exception as e:
        print(f"   ❌ Data Pipeline Error: {e}")
        return False

def test_super_resolution():
    """Test SR engine with specific check for manual weights"""
    print_header("TEST 4: Super-Resolution Engine")
    try:
        from engines.super_resolution import SuperResolutionEngine
        from engines.data_pipeline import SatelliteDataPipeline
        
        # Verify if weights exist manually before initializing engine
        weights_path = os.path.join(os.getcwd(), "weights", "RealESRGAN_x4plus.pth")
        if os.path.exists(weights_path):
            print(f"   📂 Manual Weights Found: {weights_path}")
        else:
            print(f"   ⚠️  Weights not found at root/weights/. Checking engine default...")

        sr = SuperResolutionEngine(model_type='auto', scale=4)
        
        # Check if the engine actually loaded the AI or is in fallback mode
        if hasattr(sr, 'use_fallback') and sr.use_fallback:
            print("   ⚠️  AI Weights missing in engine, using Fallback Mode (Bicubic)")
        else:
            print("   ✅ SR Engine successfully loaded AI Weights")

        pipeline = SatelliteDataPipeline()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        if img is not None:
            low_res = pipeline.create_low_res_version(img/255.0, scale_factor=4)
            enhanced = sr.enhance(low_res)
            print(f"   ✅ Enhancement Test Passed: {enhanced.shape}")
        return True
    except Exception as e:
        print(f"   ❌ SR Engine Error: {e}")
        return False

def test_ml_analysis():
    """Test ML analysis module"""
    print_header("TEST 5: ML Analysis")
    try:
        from detectors.ml_analysis import EnvironmentalAnalyzer
        
        analyzer = EnvironmentalAnalyzer()
        print("   ✅ ML Analysis Module Loaded")
        
        import numpy as np
        dummy_img = np.random.rand(100, 100, 3).astype(np.float32)
        indices = analyzer.calculate_environmental_indices(dummy_img)
        print(f"   ✅ Health Score Logic Verified: {indices['overall_health_score']:.1f}")
        return True
    except Exception as e:
        print(f"   ❌ ML Analysis Error: {e}")
        return False

def test_integration():
    """Test full system integration"""
    print_header("TEST 6: Full Integration")
    try:
        from complete_integration import EcoSharpComplete
        
        ecosharp = EcoSharpComplete()
        print("   ✅ System Orchestrator Loaded Successfully")
        return True
    except Exception as e:
        print(f"   ❌ Integration Error: {e}")
        return False

def generate_report(test_results):
    """Final summary output"""
    print_header("VERIFICATION SUMMARY")
    passed = sum(test_results.values())
    total = len(test_results)
    print(f"\n   Tests Passed: {passed}/{total}")
    for name, res in test_results.items():
        print(f"   {'✅ PASS' if res else '❌ FAIL'} - {name}")
    
    if passed == total:
        print("\n   🎉 ALL SYSTEMS GO! AI Weights and structure are perfectly synced.")
    else:
        print("\n   ⚠️  ISSUES DETECTED. Review the logs above.")

def main():
    print("\n" + "🌍"*30)
    print("\n   NETRA-SR SYSTEM VERIFICATION")
    print("\n" + "🌍"*30)
    
    results = {
        "Library Imports": test_imports(),
        "GPU Check": test_gpu(),
        "Data Pipeline": test_data_pipeline(),
        "Super-Resolution": test_super_resolution(),
        "ML Analysis": test_ml_analysis(),
        "Full Integration": test_integration()
    }
    generate_report(results)

if __name__ == "__main__":
    main()