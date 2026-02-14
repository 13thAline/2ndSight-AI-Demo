"""
EcoSharp AI - Cloud Handling Module
Sophisticated techniques for dealing with clouds in satellite imagery
"""

import numpy as np
import cv2
from typing import Dict, Tuple, Any


class CloudHandler:
    """
    Handle clouds in satellite imagery using multiple techniques:
    1. Cloud detection and masking
    2. Multi-temporal cloud removal  
    3. Inpainting for small cloud gaps
    4. Cloud shadow detection
    """
    
    def __init__(self):
        self.cloud_threshold_brightness = 200
        self.shadow_threshold = 60
        
    def detect_clouds_advanced(self, image: np.ndarray) -> Dict[str, Any]:
        """Advanced cloud detection using multiple criteria"""
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Method 1: Brightness threshold
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, cloud_mask_bright = cv2.threshold(
            gray, self.cloud_threshold_brightness, 1, cv2.THRESH_BINARY
        )
        
        # Method 2: White color detection
        r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
        white_mask = ((r > 200) & (g > 200) & (b > 200)).astype(np.uint8)
        
        # Combine methods
        cloud_mask = cloud_mask_bright & white_mask
        
        # Clean up with morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cloud_mask = cv2.morphologyEx(cloud_mask, cv2.MORPH_CLOSE, kernel)
        
        # Detect shadows
        shadow_mask = self._detect_cloud_shadows(image, cloud_mask, gray)
        
        cloud_pct = (cloud_mask.sum() / cloud_mask.size) * 100
        shadow_pct = (shadow_mask.sum() / shadow_mask.size) * 100
        
        print(f"☁️ Clouds: {cloud_pct:.1f}%, Shadows: {shadow_pct:.1f}%")
        
        return {
            'cloud_mask': cloud_mask,
            'shadow_mask': shadow_mask,
            'cloud_percentage': cloud_pct,
            'usable_area_pct': 100 - cloud_pct - shadow_pct
        }
    
    def _detect_cloud_shadows(self, image, cloud_mask, gray):
        """Detect shadows cast by clouds"""
        _, dark_mask = cv2.threshold(gray, self.shadow_threshold, 1, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (50, 50))
        cloud_vicinity = cv2.dilate(cloud_mask, kernel)
        shadow_mask = dark_mask & cloud_vicinity & ~cloud_mask
        return shadow_mask.astype(np.uint8)
    
    def remove_clouds_multitemporal(self, images_list: list) -> np.ndarray:
        """Remove clouds using median compositing from multiple dates"""
        if len(images_list) < 2:
            return images_list[0]
        
        print(f"🔄 Multi-temporal cloud removal ({len(images_list)} images)...")
        
        # Detect clouds in all images
        cloud_masks = [self.detect_clouds_advanced(img)['cloud_mask'] for img in images_list]
        
        # Median composite
        h, w, c = images_list[0].shape
        composite = np.zeros((h, w, c), dtype=np.float32)
        
        for i in range(h):
            for j in range(w):
                valid_pixels = [img[i, j] for idx, img in enumerate(images_list) 
                               if cloud_masks[idx][i, j] == 0]
                composite[i, j] = np.median(valid_pixels, axis=0) if valid_pixels else images_list[-1][i, j]
        
        return np.clip(composite, 0, 255).astype(np.uint8)
