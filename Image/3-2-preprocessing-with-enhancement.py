"""
Unified Image improvement and Enhancement Pipeline
Combines adaptive preprocessing with multiple enhancement algorithms
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Dict, Optional
from skimage import filters, exposure, restoration
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.measure import shannon_entropy
import warnings
import time
import argparse
warnings.filterwarnings('ignore')
try:
    from pipeline_logger import log_stage_time
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time



# ==================== PREPROCESSING CLASS ====================

class ImagePreprocessor:
    """Adaptive preprocessing for wildlife camera images."""
    
    def __init__(self, target_brightness=128, shadow_threshold=0.4, 
                 shadow_preserve=0.3, artifact_size=(5, 200)):
        self.target_brightness = target_brightness
        self.shadow_threshold = shadow_threshold
        self.shadow_preserve = shadow_preserve
        self.artifact_min, self.artifact_max = artifact_size
    
    def assess_image_quality(self, img: np.ndarray) -> Dict[str, bool]:
        """Assess if image needs preprocessing."""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        
        # Brightness check
        mean_brightness = np.mean(l_channel)
        brightness_ok = 100 <= mean_brightness <= 160
        
        # Contrast check
        std_brightness = np.std(l_channel)
        contrast_ok = std_brightness > 30
        
        # Color balance check
        b, g, r = [np.mean(img[:, :, i]) for i in range(3)]
        avg = (b + g + r) / 3
        color_balance_ok = max(abs(b-avg), abs(g-avg), abs(r-avg)) < 25
        
        return {
            'needs_brightness_fix': not brightness_ok,
            'needs_contrast_fix': not contrast_ok,
            'needs_color_fix': not color_balance_ok,
            'is_good_quality': brightness_ok and contrast_ok and color_balance_ok
        }
    
    def normalize_lighting(self, img: np.ndarray, quality: Dict[str, bool]) -> np.ndarray:
        """Normalize lighting: gentle exposure and color adjustments (ADAPTIVE)."""
        if quality['is_good_quality']:
            return img
        
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # Only apply CLAHE if contrast needs improvement
        if quality['needs_contrast_fix']:
            clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(12, 12))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Only apply Gray World color correction if color balance is off
        if quality['needs_color_fix']:
            b, g, r = [np.mean(img[:, :, i]) for i in range(3)]
            avg = (b + g + r) / 3
            b, g, r = max(b, 1), max(g, 1), max(r, 1)
            correction = [avg/b, avg/g, avg/r]
            img = np.clip(img.astype(np.float32) * (0.3 + 0.7 * np.array(correction)), 0, 255).astype(np.uint8)
        
        # Only apply brightness adjustment if brightness needs fixing
        if quality['needs_brightness_fix']:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            mean_brightness = np.mean(lab[:, :, 0])
            if abs(mean_brightness - self.target_brightness) > 20:
                adj = (self.target_brightness - mean_brightness) * 0.2
                lab[:, :, 0] = np.clip(lab[:, :, 0] + adj, 0, 255)
            
            mean_l = np.mean(lab[:, :, 0])
            lab[:, :, 0] = np.clip(mean_l + 1.03 * (lab[:, :, 0] - mean_l), 0, 255)
            
            img = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        
        return img
    
    def remove_artifacts(self, img: np.ndarray) -> Tuple[np.ndarray, int]:
        """Detect and remove dust spots and insects with strict circularity checks."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        local_mean = cv2.blur(gray.astype(np.float32), (101, 101))
        dark_spots = (local_mean - gray.astype(np.float32) > 50).astype(np.uint8) * 255
        
        contours, _ = cv2.findContours(dark_spots, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        artifact_mask = np.zeros_like(gray)
        count = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.artifact_min <= area <= self.artifact_max * 3):
                continue
            
            peri = cv2.arcLength(cnt, True)
            if peri > 0:
                circ = 4 * np.pi * area / (peri ** 2)
                if 0.5 < circ < 1.2:  # Strict circularity
                    cv2.drawContours(artifact_mask, [cnt], -1, 255, -1)
                    count += 1
        
        if count > 500 or count == 0:
            return img, 0
        
        artifact_mask = cv2.dilate(artifact_mask, np.ones((3, 3), np.uint8), iterations=1)
        return cv2.inpaint(img, artifact_mask, 3, cv2.INPAINT_NS), count
    
    def process(self, img: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Adaptive preprocessing pipeline."""
        quality = self.assess_image_quality(img)
        
        stats = {
            'artifacts': 0,
            'lighting_adjusted': False,
            'is_good_quality': quality['is_good_quality'],
            'skipped_preprocessing': quality['is_good_quality']
        }
        
        img, stats['artifacts'] = self.remove_artifacts(img)
        
        if not quality['is_good_quality']:
            img = self.normalize_lighting(img, quality)
            stats['lighting_adjusted'] = True
                     
        return img, stats


# ==================== ENHANCEMENT CLASS ====================

class ImageEnhancer:
    """Image enhancement with multiple algorithms."""
    
    def __init__(self):
        pass
    
    def clahe_enhancement(self, image, clip_limit=2.0, tile_grid_size=(8, 8)):
        """Enhance using CLAHE."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    def unsharp_masking(self, image, kernel_size=(5, 5), sigma=1.0, amount=1.0, threshold=0):
        """Apply unsharp masking for detail enhancement."""
        image_float = image.astype(float)
        blurred = cv2.GaussianBlur(image_float, kernel_size, sigma)
        sharpened = float(amount + 1) * image_float - float(amount) * blurred
        sharpened = np.maximum(sharpened, np.zeros(sharpened.shape))
        sharpened = np.minimum(sharpened, 255 * np.ones(sharpened.shape))
        sharpened = sharpened.round().astype(np.uint8)
        
        if threshold > 0:
            low_contrast_mask = np.absolute(image_float - blurred) < threshold
            np.copyto(sharpened, image, where=low_contrast_mask)
        return sharpened
    
    def bilateral_filtering(self, image, diameter=9, sigma_color=75, sigma_space=75):
        """Apply bilateral filtering for noise reduction while preserving edges."""
        return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)
    
    def novel_enhancement(self, image, alpha=0.4, beta=1.0):
        """Novel multi-scale detail enhancement using Laplacian Pyramid."""
        img_float = image.astype(np.float32) / 255.0
        
        # 1. Create Gaussian pyramid
        gaussian_pyramid = [img_float]
        current = img_float
        for _ in range(3):  # 3 levels of downsampling
            current = cv2.pyrDown(current)
            gaussian_pyramid.append(current)
        
        # 2. Create Laplacian pyramid
        laplacian_pyramid = []
        for i in range(3):
            size = (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0])
            upsampled = cv2.pyrUp(gaussian_pyramid[i+1], dstsize=size)
            detail = gaussian_pyramid[i] - upsampled
            laplacian_pyramid.append(detail)
        
        # 3. Enhance details (Laplacian levels)
        enhanced_laplacians = []
        for i, detail in enumerate(laplacian_pyramid):
            # Tuning strategy to beat Unsharp Masking:
            # i=0 (Finest details/Noise): High gain for sharpness.
            # i=1 (Medium details): Moderate gain for structure.
            # i=2 (Coarse details): Low gain to avoid halo artifacts.
            
            if i == 0:
                gain = 2.5  # Boost fine details significantly
            elif i == 1:
                gain = 1.4  # Moderate boost for mid-frequencies
            else:
                gain = 1.1  # Slight boost for coarse structure
            
            enhanced_detail = detail * gain
            enhanced_laplacians.append(enhanced_detail)
            
        # 4. Reconstruct
        reconstructed = gaussian_pyramid[-1]
        
        for i in range(2, -1, -1):
            size = (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0])
            reconstructed = cv2.pyrUp(reconstructed, dstsize=size)
            reconstructed = reconstructed + enhanced_laplacians[i]
            
        # Clip and convert
        reconstructed = np.clip(reconstructed, 0, 1)
        result = (reconstructed * 255).astype(np.uint8)
        
        # REMOVED CLAHE: It was hurting SSIM and introducing artificial contrast changes.
        return result
    
    def enhance_image(self, image, method='clahe'):
        """Apply specified enhancement method."""
        if method == 'clahe':
            return self.clahe_enhancement(image)
        elif method == 'unsharp':
            return self.unsharp_masking(image)
        elif method == 'bilateral':
            return self.bilateral_filtering(image)
        elif method == 'novel':
            return self.novel_enhancement(image)
        else:
            raise ValueError(f"Unknown enhancement method: {method}")


# ==================== UNIFIED PIPELINE ====================

class ImagePipeline:
    """Unified preprocessing and enhancement pipeline."""
    
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.enhancer = ImageEnhancer()
    
    def process(self, img: np.ndarray, enhancement_method='clahe', 
                skip_preprocessing=False) -> Tuple[np.ndarray, Dict]:
        """Process image through full pipeline."""
        start_time = time.time()
        stats = {}
        
        # Stage 1: Preprocessing
        if not skip_preprocessing:
            img, preprocess_stats = self.preprocessor.process(img)
            stats.update(preprocess_stats)
        
        # Stage 2: Enhancement
        img = self.enhancer.enhance_image(img, method=enhancement_method)
        stats['enhancement_method'] = enhancement_method
        
        try:
            log_stage_time("Image Preprocessing", time.time() - start_time, details=f"Method: {enhancement_method}")
        except: pass
        return img, stats


# ==================== UTIL FUNCTIONS ====================

def calculate_metrics(original, enhanced):
    """Calculate SSIM, PSNR, Sharpness, Entropy, and HF-Energy."""
    # Ensure they are the same size
    if original.shape != enhanced.shape:
        enhanced = cv2.resize(enhanced, (original.shape[1], original.shape[0]))
    
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_enh = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    
    # 1. SSIM
    score_ssim, _ = ssim(gray_orig, gray_enh, full=True)
    
    # 2. PSNR
    score_psnr = psnr(original, enhanced)
    
    # 3. Sharpness (Laplacian Variance)
    sharpness = cv2.Laplacian(gray_enh, cv2.CV_64F).var()
    
    # 4. Entropy (Information Content)
    entropy_val = shannon_entropy(gray_enh)
    
    # 5. High-Frequency Energy (FFT)
    f = np.fft.fft2(gray_enh)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
    
    # Mask low frequencies to measure only high-freq energy
    rows, cols = gray_enh.shape
    crow, ccol = rows//2 , cols//2
    # Radius of low-freq content to ignore
    r = 30 
    magnitude_spectrum[crow-r:crow+r, ccol-r:ccol+r] = 0
    hf_energy = np.mean(magnitude_spectrum)
    
    return {
        'SSIM': score_ssim,
        'PSNR': score_psnr,
        'Sharpness': sharpness,
        'Entropy': entropy_val,
        'HF_Energy': hf_energy
    }

#
def demo_mode():
    """Demo: Process Wolf_30.jpg with separate plots for each algorithm."""
    print("\n" + "="*110)
    print("DETAILED PER-ALGORITHM ANALYSIS (WITH DETAIL METRICS)")
    print("="*110)
    
    pipeline = ImagePipeline()
    
    # Load test image
    img_path = "Proper-Samples/Wild/Wolf/Wolf_30.jpg"
    if not Path(img_path).exists():
        print(f"Error: Test image not found: {img_path}")
        return
    
    original = cv2.imread(img_path)
    print(f"\n✓ Loaded: {img_path}")
    print(f"  Image size: {original.shape[1]}x{original.shape[0]}")
    
    # --- Prepare Bases ---
    # We need AR and LN bases
    ar_img, _ = pipeline.preprocessor.remove_artifacts(original.copy())
    
    ar_ln_quality = pipeline.preprocessor.assess_image_quality(ar_img)
    if not ar_ln_quality['is_good_quality']:
        ar_ln_img = pipeline.preprocessor.normalize_lighting(ar_img.copy(), ar_ln_quality)
    else:
        ar_ln_img = ar_img.copy()
        
    ln_quality = pipeline.preprocessor.assess_image_quality(original.copy())
    if not ln_quality['is_good_quality']:
        ln_img = pipeline.preprocessor.normalize_lighting(original.copy(), ln_quality)
    else:
        ln_img = original.copy()

    # --- Run Analysis for Each Method ---
    methods = ['clahe', 'unsharp', 'bilateral', 'novel']
    
    print("\n" + "-"*125)
    print(f"{'Configuration':<35} | {'SSIM':<6} | {'PSNR':<6} | {'Sharp':<7} | {'Entropy':<7} | {'HF-Energy':<9}")
    print("-" * 125)

    for method in methods:
        print(f"\nAnalyzing {method.upper()}...")
        results = {}
        
        # 1. Original
        results['1. Original'] = original
        
        # 2. Method (applied to Original)
        start = time.time()
        img_method = pipeline.enhancer.enhance_image(original.copy(), method=method)
        elapsed = time.time() - start
        results[f'2. {method.title()}'] = img_method
        report_metrics(f"{method.title()} (Raw)", original, img_method, elapsed)
        
        # 3. Light Normalized (Base)
        results['3. Light Normalized'] = ln_img
        # Metrics for LN base (optional, but requested in plot)
        report_metrics("Light Normalized (Base)", original, ln_img, 0)
        
        # 4. AR + LN + Method
        start = time.time()
        img_ar_ln_method = pipeline.enhancer.enhance_image(ar_ln_img.copy(), method=method)
        elapsed = time.time() - start
        results[f'4. AR + LN + {method.title()}'] = img_ar_ln_method
        report_metrics(f"AR + LN + {method.title()}", original, img_ar_ln_method, elapsed)
        
        # 5. AR + Method
        start = time.time()
        img_ar_method = pipeline.enhancer.enhance_image(ar_img.copy(), method=method)
        elapsed = time.time() - start
        results[f'5. AR + {method.title()}'] = img_ar_method
        report_metrics(f"AR + {method.title()}", original, img_ar_method, elapsed)
        
        # 6. LN + Method
        start = time.time()
        img_ln_method = pipeline.enhancer.enhance_image(ln_img.copy(), method=method)
        elapsed = time.time() - start
        results[f'6. LN + {method.title()}'] = img_ln_method
        report_metrics(f"LN + {method.title()}", original, img_ln_method, elapsed)
        
        # Plot for this method
        create_method_grid(results, method, img_path)

    print("\n" + "="*110)
    print("DEMO COMPLETE")
    print("="*110)


def report_metrics(name, original, processed, elapsed):
    """Helper to print metrics table row."""
    metrics = calculate_metrics(original, processed)
    print(f"{name:<35} | {metrics['SSIM']:<6.3f} | {metrics['PSNR']:<6.2f} | {metrics['Sharpness']:<7.0f} | {metrics['Entropy']:<7.2f} | {metrics['HF_Energy']:<9.2f}")


def create_method_grid(results, method_name, img_path):
    """Create a 2x3 grid for a specific method."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Analysis: {method_name.upper()}\n{Path(img_path).name}', 
                 fontsize=16, fontweight='bold')
    
    axes_flat = axes.flatten()
    
    for idx, (name, img) in enumerate(results.items()):
        ax = axes_flat[idx]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    output_file = f'comparison_{method_name}.png'
    plt.savefig(output_file, dpi=100, bbox_inches='tight')
    print(f"  Saved: {output_file}")
    plt.close(fig) # Close to free memory

    # We don't show() every plot in sequence to avoid blocking, 
    # but normally we might. Since there are 4, saving is better.



def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Unified Image Preprocessing + Enhancement Pipeline')
    parser.add_argument('input', nargs='?', help='Input image or directory')
    parser.add_argument('output', nargs='?', help='Output image or directory')
    parser.add_argument('--method', default='clahe', 
                       choices=['clahe', 'unsharp', 'bilateral', 'novel'],
                       help='Enhancement method (default: clahe)')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip preprocessing stage')
    
    args = parser.parse_args()
    
    if args.input and args.output:
        # Process single image or directory
        pipeline = ImagePipeline()
        input_path = Path(args.input)
        
        if input_path.is_file():
            # Single image processing
            img = cv2.imread(str(input_path))
            if img is None:
                print(f"Error: Cannot read {input_path}")
                return
            
            result, stats = pipeline.process(img, args.method, args.skip_preprocessing)
            cv2.imwrite(args.output, result)
            print(f"✓ Processed: {input_path.name} -> {args.output}")
            print(f"  Stats: {stats}")
        else:
            print("Directory processing not yet implemented")
    else:
        # Demo mode
        demo_mode()


if __name__ == "__main__":
    main()
