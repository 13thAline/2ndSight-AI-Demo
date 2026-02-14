"""
EcoSharp AI - Data Pipeline Module
Handles satellite image acquisition and preprocessing
"""

import numpy as np
import cv2
from PIL import Image
import os
import requests
from datetime import datetime, timedelta
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

class SatelliteDataPipeline:
    """Handle satellite image data from multiple sources"""
    
    def __init__(self, data_dir="./data"):
        self.data_dir = data_dir
        os.makedirs(f"{data_dir}/raw", exist_ok=True)
        os.makedirs(f"{data_dir}/processed", exist_ok=True)
        os.makedirs(f"{data_dir}/enhanced", exist_ok=True)
        
    def load_local_image(self, image_path):
        """
        Load satellite image from local file
        Supports: .tif, .jpg, .png
        """
        try:
            # For GeoTIFF (common satellite format)
            if image_path.endswith('.tif') or image_path.endswith('.tiff'):
                with rasterio.open(image_path) as src:
                    # Read RGB bands (assuming bands 4,3,2 for Sentinel-2)
                    image = src.read([1, 2, 3])  # Read first 3 bands
                    # Convert from (C, H, W) to (H, W, C)
                    image = np.transpose(image, (1, 2, 0))
            else:
                # For regular images
                image = cv2.imread(image_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            print(f"✅ Loaded image: {image.shape}")
            return image
            
        except Exception as e:
            print(f"❌ Error loading image: {e}")
            return None
    
    def preprocess_image(self, image, target_size=(512, 512)):
        """
        Clean and prepare image for super-resolution
        
        Steps:
        1. Resize to standard size
        2. Remove noise
        3. Normalize pixel values
        4. Handle cloud masks (if applicable)
        """
        # Step 1: Resize
        if image.shape[:2] != target_size:
            image = cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
        
        # Step 2: Denoise (critical for satellite images)
        image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        
        # Step 3: Enhance contrast (helps with cloudy/hazy images)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        image = cv2.merge([l, a, b])
        image = cv2.cvtColor(image, cv2.COLOR_LAB2RGB)
        
        # Step 4: Normalize to [0, 1]
        image_normalized = image.astype(np.float32) / 255.0
        
        print(f"✅ Preprocessed to: {image_normalized.shape}, range: [{image_normalized.min():.2f}, {image_normalized.max():.2f}]")
        return image_normalized
    
    def detect_clouds(self, image):
        """
        Simple cloud detection using brightness threshold
        Returns cloud mask (0 = clear, 1 = cloudy)
        """
        # Convert to grayscale
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # Cloud pixels are typically very bright
        _, cloud_mask = cv2.threshold(gray, 200, 1, cv2.THRESH_BINARY)
        
        cloud_percentage = (cloud_mask.sum() / cloud_mask.size) * 100
        print(f"☁️ Cloud coverage: {cloud_percentage:.1f}%")
        
        return cloud_mask, cloud_percentage
    
    def create_low_res_version(self, image, scale_factor=4):
        """
        Simulate low-resolution satellite image
        Useful for testing super-resolution
        """
        h, w = image.shape[:2]
        low_res = cv2.resize(image, (w // scale_factor, h // scale_factor), 
                            interpolation=cv2.INTER_CUBIC)
        
        print(f"📉 Created low-res: {low_res.shape} (downscaled by {scale_factor}x)")
        return low_res
    
    def calculate_ndvi(self, image):
        """
        Calculate NDVI (Normalized Difference Vegetation Index)
        NDVI = (NIR - Red) / (NIR + Red)
        
        For RGB images (when NIR not available):
        Use Green as proxy for NIR
        """
        # Extract channels (assuming RGB)
        r = image[:, :, 0]
        g = image[:, :, 1]
        # b = image[:, :, 2]
        
        # Use green as NIR proxy
        nir_proxy = g
        red = r
        
        # Calculate NDVI
        ndvi = (nir_proxy - red) / (nir_proxy + red + 1e-10)
        
        # Clip to valid range [-1, 1]
        ndvi = np.clip(ndvi, -1, 1)
        
        print(f"🌱 NDVI calculated: mean={ndvi.mean():.3f}, range=[{ndvi.min():.3f}, {ndvi.max():.3f}]")
        return ndvi
    
    def save_image(self, image, filename):
        """Save processed image"""
        filepath = f"{self.data_dir}/processed/{filename}"
        
        # Convert to uint8 if normalized
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        cv2.imwrite(filepath, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"💾 Saved to: {filepath}")
        return filepath


# Demo usage function
def demo_pipeline():
    """Test the pipeline with a sample image"""
    pipeline = SatelliteDataPipeline()
    
    print("\n" + "="*50)
    print("🚀 ECOSHARP AI - DATA PIPELINE DEMO")
    print("="*50 + "\n")
    
    # Option 1: Use a sample image (you'll need to provide this)
    # For hackathon demo, use any nature/satellite image
    sample_path = "./sample_data/raw/test_satellite.jpg"
    
    if os.path.exists(sample_path):
        # Load image
        image = pipeline.load_local_image(sample_path)
        
        if image is not None:
            # Preprocess
            processed = pipeline.preprocess_image(image)
            
            # Create low-res version for SR testing
            low_res = pipeline.create_low_res_version(processed, scale_factor=4)
            
            # Calculate vegetation health
            ndvi = pipeline.calculate_ndvi(processed)
            
            # Detect clouds
            cloud_mask, cloud_pct = pipeline.detect_clouds(processed)
            
            # Save outputs
            pipeline.save_image(processed, "preprocessed.jpg")
            pipeline.save_image(low_res, "low_res_input.jpg")
            pipeline.save_image(ndvi, "ndvi_map.jpg")
            
            print("\n✅ Pipeline test complete!")
            return processed, low_res, ndvi
    else:
        print(f"⚠️ Sample image not found at {sample_path}")
        print("Please add a test image or use the create_dummy_data() function")
        return None, None, None


def create_dummy_satellite_data():
    """
    Create synthetic satellite-like images for testing
    Useful if you don't have real satellite data yet
    """
    print("🎨 Creating synthetic satellite data...")
    
    # Create realistic-looking "satellite" image
    size = 512
    image = np.random.rand(size, size, 3) * 100  # Base random texture
    
    # Add features that look like land/water
    # Water (blue-ish)
    water_mask = np.random.rand(size, size) > 0.6
    image[water_mask, 2] += 100  # More blue
    image[water_mask, 0] -= 20   # Less red
    
    # Vegetation (green-ish)
    veg_mask = np.random.rand(size, size) > 0.7
    image[veg_mask, 1] += 80  # More green
    
    # Normalize
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    # Save
    os.makedirs("./sample_data/raw", exist_ok=True)
    cv2.imwrite("./sample_data/raw/synthetic_satellite.jpg", image)
    print("✅ Synthetic data created at ./sample_data/raw/synthetic_satellite.jpg")
    
    return image


if __name__ == "__main__":
    # Run demo
    processed, low_res, ndvi = demo_pipeline()
    
    # If no data exists, create synthetic data
    if processed is None:
        create_dummy_satellite_data()
        print("\n🔄 Run script again to test pipeline with synthetic data")
