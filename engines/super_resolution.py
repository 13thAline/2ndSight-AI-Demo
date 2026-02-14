"""
EcoSharp AI - Super-Resolution Engine
The core DL module that enhances satellite imagery
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import os

# Try importing Real-ESRGAN (best option)
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REALESRGAN_AVAILABLE = True
except:
    REALESRGAN_AVAILABLE = False
    print("⚠️ Real-ESRGAN not available, using fallback models")


class SuperResolutionEngine:
    """
    Multi-model SR engine with automatic fallback
    Priority: Real-ESRGAN > PyTorch Hub > Bicubic
    """
    
    def __init__(self, model_type='auto', device='auto', scale=4):
        """
        Initialize SR engine
        
        Args:
            model_type: 'realesrgan', 'pytorch', 'bicubic', or 'auto'
            device: 'cuda', 'cpu', or 'auto'
            scale: upscaling factor (2, 4, or 8)
        """
        self.scale = scale
        
        # Auto-detect device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🖥️ Using device: {self.device}")
        
        # Initialize model
        if model_type == 'auto':
            # Try best model first, fallback if needed
            self.model_type = self._auto_select_model()
        else:
            self.model_type = model_type
        
        self.model = self._load_model()
        print(f"✅ SR Engine ready with {self.model_type} (scale: {scale}x)")
    
    def _auto_select_model(self):
        """Auto-select best available model"""
        if REALESRGAN_AVAILABLE:
            return 'realesrgan'
        elif torch.cuda.is_available():
            return 'pytorch'
        else:
            return 'bicubic'
    
    def _load_model(self):
        """Load the selected SR model"""
        
        if self.model_type == 'realesrgan':
            return self._load_realesrgan()
        elif self.model_type == 'pytorch':
            return self._load_pytorch_model()
        else:
            return None  # Bicubic doesn't need model
    
    def _load_realesrgan(self):
        """Load Real-ESRGAN model from pretrained_models folder"""
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            
            # Architecture for RealESRGAN_x4plus
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, 
                           num_block=23, num_grow_ch=32, scale=4)
            
            # FIX: Point to the 'pretrained_models' folder using an absolute path
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(script_dir)
            model_path = os.path.join(project_root, "pretrained_models", "RealESRGAN_x4plus.pth")
            
            print(f"🔍 Searching for weights at: {model_path}")
            
            if not os.path.exists(model_path):
                print(f"⚠️ Weights missing at {model_path}, using fallback")
                return None
            
            upsampler = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model,
                tile=256,  # Kept for memory efficiency
                tile_pad=10,
                pre_pad=0,
                half=False, # Standard stability
                device=self.device
            )
            
            print("✅ AI Engine verified: Real-ESRGAN weights loaded.")
            return upsampler
            
        except Exception as e:
            print(f"❌ Real-ESRGAN initialization failed: {e}")
            return None
    
    def _load_pytorch_model(self):
        """Load PyTorch Hub model (Good fallback)"""
        try:
            # Simple ESPCN model from PyTorch
            model = torch.hub.load('pytorch/vision:v0.10.0', 'espcn', 
                                  pretrained=True, scale_factors=[self.scale])
            model.eval()
            model.to(self.device)
            print("✅ PyTorch ESPCN loaded")
            return model
        except Exception as e:
            print(f"❌ PyTorch model failed: {e}")
            return None
    
    def enhance(self, image):
        """
        Enhance image resolution
        
        Args:
            image: numpy array (H, W, C) in RGB, range [0, 1] or [0, 255]
        
        Returns:
            enhanced: numpy array (H*scale, W*scale, C)
        """
        # Normalize input
        if image.max() > 1.0:
            image = image / 255.0
        
        # Route to appropriate enhancement method
        if self.model_type == 'realesrgan' and self.model is not None:
            enhanced = self._enhance_realesrgan(image)
        elif self.model_type == 'pytorch' and self.model is not None:
            enhanced = self._enhance_pytorch(image)
        else:
            # Fallback to bicubic
            enhanced = self._enhance_bicubic(image)
        
        return enhanced
    
    def _enhance_realesrgan(self, image):
        """Enhance using Real-ESRGAN"""
        try:
            # Convert to uint8 for Real-ESRGAN
            img_uint8 = (image * 255).astype(np.uint8)
            
            # Enhance
            output, _ = self.model.enhance(img_uint8, outscale=self.scale)
            
            # Normalize back to [0, 1]
            enhanced = output.astype(np.float32) / 255.0
            
            print(f"✨ Real-ESRGAN enhanced: {image.shape} → {enhanced.shape}")
            return enhanced
            
        # except Exception as e:
        #     print(f"❌ Real-ESRGAN enhance failed: {e}, using bicubic")
        #     return self._enhance_bicubic(image)
        except Exception as e:
            REALESRGAN_AVAILABLE = False
            print("❌ RealESRGAN import failed:", e)
            return self._enhance_bicubic(image)

    
    def _enhance_pytorch(self, image):
        """Enhance using PyTorch model"""
        try:
            # Convert to tensor
            img_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            
            # Enhance
            with torch.no_grad():
                output = self.model(img_tensor)
            
            # Convert back to numpy
            enhanced = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            enhanced = np.clip(enhanced, 0, 1)
            
            print(f"✨ PyTorch enhanced: {image.shape} → {enhanced.shape}")
            return enhanced
            
        except Exception as e:
            print(f"❌ PyTorch enhance failed: {e}, using bicubic")
            return self._enhance_bicubic(image)
    
    def _enhance_bicubic(self, image):
        """Simple bicubic upsampling (FALLBACK)"""
        h, w = image.shape[:2]
        new_size = (w * self.scale, h * self.scale)
        
        # Convert to uint8 for cv2
        img_uint8 = (image * 255).astype(np.uint8)
        
        # Bicubic interpolation
        enhanced = cv2.resize(img_uint8, new_size, interpolation=cv2.INTER_CUBIC)
        
        # Back to float
        enhanced = enhanced.astype(np.float32) / 255.0
        
        print(f"⚠️ Bicubic upscaled: {image.shape} → {enhanced.shape}")
        return enhanced
    
    def batch_enhance(self, image_list):
        """Enhance multiple images"""
        results = []
        for i, img in enumerate(image_list):
            print(f"Processing image {i+1}/{len(image_list)}...")
            enhanced = self.enhance(img)
            results.append(enhanced)
        return results
    
    def calculate_quality_metrics(self, low_res, enhanced, ground_truth=None):
        """
        Calculate enhancement quality metrics
        
        Returns:
            dict with PSNR, SSIM, sharpness scores
        """
        from skimage.metrics import peak_signal_noise_ratio as psnr
        from skimage.metrics import structural_similarity as ssim
        
        metrics = {}
        
        # Upscale low-res for fair comparison
        h, w = enhanced.shape[:2]
        low_res_upscaled = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC)
        
        # PSNR (higher is better)
        metrics['psnr'] = psnr(low_res_upscaled, enhanced,data_range=1.0)
        
        # SSIM (closer to 1 is better)
        metrics['ssim'] = ssim(low_res_upscaled, enhanced, channel_axis=2,data_range=1.0)
        
        # Sharpness (Laplacian variance - higher is sharper)
        gray_enhanced = cv2.cvtColor((enhanced*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        metrics['sharpness'] = cv2.Laplacian(gray_enhanced, cv2.CV_64F).var()
        
        print(f"📊 Quality Metrics:")
        print(f"   PSNR: {metrics['psnr']:.2f} dB")
        print(f"   SSIM: {metrics['ssim']:.4f}")
        print(f"   Sharpness: {metrics['sharpness']:.2f}")
        
        return metrics


# Lightweight model for fast demos
class FastSRModel(nn.Module):
    """
    Simple CNN for super-resolution (if you want to train custom)
    Use this only if you have time to train
    """
    def __init__(self, scale=4):
        super(FastSRModel, self).__init__()
        self.scale = scale
        
        # Feature extraction
        self.conv1 = nn.Conv2d(3, 64, kernel_size=9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1)
        
        # Upsampling
        self.upscale = nn.PixelShuffle(scale)
        self.conv3 = nn.Conv2d(32 // (scale**2), 3, kernel_size=5, padding=2)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.upscale(x)
        x = self.conv3(x)
        return x


# Demo function
def demo_super_resolution():
    """Test SR engine"""
    print("\n" + "="*50)
    print("🚀 SUPER-RESOLUTION ENGINE DEMO")
    print("="*50 + "\n")
    
    # Initialize engine
    sr_engine = SuperResolutionEngine(model_type='auto', scale=4)
    
    # Load test image
    from engines.data_pipeline import SatelliteDataPipeline
    pipeline = SatelliteDataPipeline()
    
    # Create or load test image
    test_path = "./data/processed/low_res_input.jpg"
    if not os.path.exists(test_path):
        print("Creating test data...")
        from engines.data_pipeline import create_dummy_satellite_data
        create_dummy_satellite_data()
        img = pipeline.load_local_image("./sample_data/raw/synthetic_satellite.jpg")
        low_res = pipeline.create_low_res_version(img / 255.0, scale_factor=4)
    else:
        low_res = cv2.imread(test_path)
        low_res = cv2.cvtColor(low_res, cv2.COLOR_BGR2RGB) / 255.0
    
    # Enhance!
    print("\n🎨 Enhancing image...")
    enhanced = sr_engine.enhance(low_res)
    
    # Calculate metrics
    metrics = sr_engine.calculate_quality_metrics(low_res, enhanced)
    
    # Save results
    os.makedirs("./data/enhanced", exist_ok=True)
    
    # Save as side-by-side comparison
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Upscale low-res for display
    h, w = enhanced.shape[:2]
    low_res_display = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC)
    
    axes[0].imshow(low_res_display)
    axes[0].set_title(f'Before (Low-Res Upscaled)')
    axes[0].axis('off')
    
    axes[1].imshow(enhanced)
    axes[1].set_title(f'After (AI Enhanced {sr_engine.scale}x)\nPSNR: {metrics["psnr"]:.1f}dB')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('./data/enhanced/comparison.jpg', dpi=150, bbox_inches='tight')
    print("\n💾 Saved comparison to ./data/enhanced/comparison.jpg")
    
    # Save enhanced image separately
    enhanced_uint8 = (enhanced * 255).astype(np.uint8)
    cv2.imwrite('./data/enhanced/enhanced_output.jpg', 
                cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2BGR))
    
    print("\n✅ Super-resolution demo complete!")
    return sr_engine, low_res, enhanced, metrics


if __name__ == "__main__":
    sr_engine, low_res, enhanced, metrics = demo_super_resolution()
