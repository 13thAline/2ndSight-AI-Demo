"""
Pre-download models to avoid internet issues during hackathon
Run this BEFORE the event starts!
"""

import torch
from huggingface_hub import hf_hub_download
import os

print("📥 Downloading models for EcoSharp AI...")

# Create models directory
os.makedirs("pretrained_models", exist_ok=True)

# Method 1: Real-ESRGAN (BEST for satellite imagery)
print("\n1. Downloading Real-ESRGAN...")
try:
    # Option A: Hugging Face (Corrected filename)
    model_path = hf_hub_download(
        repo_id="ai-forever/Real-ESRGAN",
        filename="RealESRGAN_x4plus.pth", 
        cache_dir="./pretrained_models"
    )
    print(f"✅ Real-ESRGAN downloaded to: {model_path}")
except Exception as e:
    print(f"⚠️ Hugging Face error: {e}")
    # Option B: Direct GitHub Download (If HF fails)
    import subprocess
    print("Trying direct GitHub download...")
    os.makedirs("./pretrained_models", exist_ok=True)
    github_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    output_path = "./pretrained_models/RealESRGAN_x4plus.pth"
    subprocess.run(["curl", "-L", github_url, "-o", output_path])
    print(f"✅ Real-ESRGAN downloaded to: {output_path}")

# Method 2: Lightweight SR model (backup)
print("\n2. Downloading SwinIR (backup option)...")
try:
    swinir_path = hf_hub_download(
        repo_id="caidas/swin2SR-classical-sr-x4-64",
        filename="pytorch_model.bin",
        cache_dir="./pretrained_models"
    )
    print(f"✅ SwinIR downloaded to: {swinir_path}")
except Exception as e:
    print(f"⚠️ SwinIR download failed: {e}")

# Method 3: Download sample satellite images
print("\n3. Downloading sample Sentinel-2 images...")
print("Manual step required:")
print("1. Go to: https://scihub.copernicus.eu/dhus/#/home")
print("2. Register free account")
print("3. Download 3-5 Sentinel-2 images of:")
print("   - Chilika Lake (19.7°N, 85.3°E)")
print("   - Bhubaneswar wetlands (20.2°N, 85.8°E)")
print("   - Sundarbans (21.9°N, 89.0°E)")
print("4. Save to ./sample_data/raw/")

# Alternative: Use Landsat (easier access)
print("\n4. Alternative: Download from USGS EarthExplorer")
print("   URL: https://earthexplorer.usgs.gov/")
print("   Search: Landsat 8/9, Odisha region, Cloud cover < 10%")

print("\n✅ Model download script complete!")
print("Next: Run 'python test_models.py' to verify")
