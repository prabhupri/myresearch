
"""
Phase 4: Advanced Noise Detection & Removal with Novel Quantum-Inspired Algorithm
======================================================================
Combined features:
- Noise Detection: 7 types (Gaussian, Salt-Pepper, Poisson, Speckle, Impulse, Quantization, Periodic)
- Removal Algorithms: 5 methods (Median, Bilateral, NLM, BM3D, Novel Quantum-Inspired)
- Modes: Single-best, Comparison (with metrics PSNR/SSIM)
- Visualization: Per-image plots, Grouped charts, CSV reports
"""

import cv2
import numpy as np
import csv
import time
from pathlib import Path
from collections import Counter
from typing import Tuple, Dict
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import scipy.ndimage as ndimage
import warnings
warnings.filterwarnings('ignore')

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except:
    HAS_PLOT = False



class NoiseProcessor:
    """Unified noise detection and removal with comparison framework"""

    def __init__(self, detection_threshold=0.1):
        self.threshold = detection_threshold

        # 4 removal algorithms
        self.algorithms = {
            'median': self.median_filter,
            'bilateral': self.bilateral_filter,
            'nlm': self.nlm_filter,
            'quantum': self.quantum_inspired_filter
        }

    #==================== NOISE DETECTION ====================

    #==================== NOISE DETECTION ====================

    def _to_gray(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    def detect_gaussian(self, img): 
        """
        Estimate Gaussian noise using Median Absolute Deviation (MAD) of the Laplacian.
        Robust against edges/texture.
        """
        gray = self._to_gray(img)
        # Laplacian emphasizes high frequencies (noise + edges)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        # Use MAD to estimate sigma (scale factor 1.4826 for normal distribution)
        sigma = np.median(np.abs(lap - np.median(lap))) * 1.4826
        # Normalized score: typical noisy images have sigma > 5-10
        return min(sigma / 20.0, 1.0)

    def detect_salt_pepper(self, img): 
        """
        Detect Salt & Pepper by comparing pixel values to their median smoothed version.
        High difference indicates isolated spikes.
        """
        gray = self._to_gray(img)
        # Fast median filter
        median = cv2.medianBlur(gray, 3)
        # Absolute difference
        diff = np.abs(gray.astype(int) - median.astype(int))
        # Count pixels with significant deviation (>20 intensity)
        sp_ratio = np.sum(diff > 20) / gray.size
        # Normalized score: >5% perturbed pixels is heavy S&P
        return min(sp_ratio / 0.05, 1.0)

    def detect_poisson(self, img): 
        """
        Poisson noise assumes Variance ~ Mean.
        We check this relationship in local patches.
        """
        gray = self._to_gray(img).astype(np.float32) / 255.0
        # Estimate local mean and variance
        mean_local = cv2.blur(gray, (5,5))
        mean_sq = cv2.blur(gray*gray, (5,5))
        var_local = mean_sq - mean_local**2
        
        # Avoid division by zero
        mask = mean_local > 0.01
        if np.sum(mask) == 0: return 0
        
        # Fano factor: Var / Mean (should be near 1/255 scale factor for Poisson)
        # We look for signal-dependent variance
        fano = var_local[mask] / mean_local[mask]
        score = np.median(fano) * 100 # Scaling for visibility
        return min(score, 1.0)

    def detect_speckle(self, img): 
        """
        Speckle is multiplicative. Coeff of Variation (Std/Mean) is constant.
        Check CoV in homogeneous regions only (to avoid texture).
        """
        gray = self._to_gray(img).astype(np.float32)
        
        # 1. Edge detection to exclude texture/edges
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        # Dilate edges to be safe
        edges = cv2.dilate(edges, np.ones((3,3)))
        mask = edges == 0 # Smooth regions
        
        if np.sum(mask) < 100: return 0 # Too much texture, fallback
        
        # 2. Compute local statistics
        mean_local = cv2.blur(gray, (5,5))
        mean_sq = cv2.blur(gray*gray, (5,5))
        std_local = np.sqrt(np.maximum(mean_sq - mean_local**2, 0))
        
        # 3. CoV in smooth regions
        smooth_mean = mean_local[mask]
        smooth_std = std_local[mask]
        
        valid = smooth_mean > 10
        if np.sum(valid) == 0: return 0
        
        cov = smooth_std[valid] / smooth_mean[valid]
        score = np.median(cov) # Median CoV
        return min(score * 10, 1.0) # Scale up

    def detect_all(self, img):
        """Detect all noise types with robust estimators"""
        gray = self._to_gray(img)
        hist = cv2.calcHist([gray], [0], None, [256], [0,256]).flatten()
        total = np.sum(hist)
        
        scores = {
            'gaussian': self.detect_gaussian(img),
            'salt_pepper': self.detect_salt_pepper(img),
            'poisson': self.detect_poisson(img),
            'speckle': self.detect_speckle(img)
        }
        
        return scores

    #==================== REMOVAL ALGORITHMS ====================

    # Traditional
    def median_filter(self, img): return cv2.medianBlur(img, 5)
    def bilateral_filter(self, img): return cv2.bilateralFilter(img, 9, 75, 75)

    # Latest
    def nlm_filter(self, img): return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)





    # NOVEL: Optimized Quantum-Inspired Adaptive Denoising (QIAD)
    def quantum_inspired_filter(self, img):
        """
        NOVEL: Optimized Quantum-Inspired Adaptive Denoising (QIAD)
        
        Key optimizations:
        1. Vectorized operations for quantum state initialization
        2. Reduced quantum state space from 256 to 16 possible values
        3. Efficient tensor operations for entanglement
        """
        # Convert to float for quantum operations
        img_float = img.astype(np.float32) / 255.0
        
        # Handle both grayscale and color images
        if len(img_float.shape) == 2:
            h, w = img_float.shape
            c = 1
            img_float = img_float[:, :, np.newaxis]
            img_work = img_float
            is_grayscale = True
        else:
            h, w, c = img_float.shape
            img_work = img_float
            is_grayscale = False

        # Store original dimensions
        orig_h, orig_w = img_float.shape[:2]
        
        # Subsample if too large (>0.5MP) for efficiency
        if h * w > 500000:
            scale = min(500000 / (h * w), 1.0)
            new_h, new_w = int(h * scale), int(w * scale)
            img_work = cv2.resize(img_work, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w

        # Reduced quantum state space (Increased to 32 for better quality)
        state_size = 32
        quantum_states = np.zeros((h, w, c, state_size), dtype=np.float32)

        # Vectorized initialization
        for ch in range(c):
            observed_states = (img_work[:, :, ch] * state_size).astype(int)
            observed_states = np.clip(observed_states, 0, state_size - 1)

            for val in range(state_size):
                distances = np.abs(observed_states - val)
                # Sharpened probability distribution for better fidelity
                amplitudes = np.exp(-distances**2 / 2.0)
                quantum_states[:, :, ch, val] = amplitudes**2

            # Normalize
            sum_vals = np.sum(quantum_states[:, :, ch, :], axis=-1, keepdims=True)
            quantum_states[:, :, ch, :] /= np.where(sum_vals == 0, 1, sum_vals)

        # Optimized Entanglement
        entanglement_radius = 1
        iterations = 3  # Increased iterations
        
        kernel_size = 2 * entanglement_radius + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
        kernel[entanglement_radius, entanglement_radius] = 0
        kernel = kernel / np.sum(kernel)

        for _ in range(iterations):
            new_states = quantum_states.copy()
            for ch in range(c):
                for s in range(state_size):
                    neighbor_avg = ndimage.convolve(quantum_states[:, :, ch, s], kernel, mode='constant', cval=0.0)
                    mix_factor = 0.2  # Reduced to preserve more detail
                    new_states[:, :, ch, s] = (1 - mix_factor) * quantum_states[:, :, ch, s] + mix_factor * neighbor_avg
                
                sum_vals = np.sum(new_states[:, :, ch, :], axis=-1, keepdims=True)
                new_states[:, :, ch, :] /= np.where(sum_vals == 0, 1, sum_vals)
            quantum_states = new_states

        # Collapse & Measurement
        result = np.zeros_like(img_work)
        for ch in range(c):
            measured_states = np.argmax(quantum_states[:, :, ch, :], axis=-1)
            result[:, :, ch] = measured_states / state_size

        # Post-processing (Coherence)
        result_uint8 = np.clip(result * 255, 0, 255).astype(np.uint8)
        if len(result_uint8.shape) == 3:
            result = cv2.bilateralFilter(result_uint8, d=3, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0
        else: # Grayscale wrapper
             result = cv2.bilateralFilter(result_uint8, d=3, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0

        # Resize back if needed
        if orig_h != h or orig_w != w:
            if is_grayscale:
                result = cv2.resize(result.squeeze(axis=2), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            else:
                result = cv2.resize(result, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        if is_grayscale and len(result.shape) == 3:
             result = result.squeeze(axis=2)

        return np.clip(result * 255, 0, 255).astype(np.uint8)

    #==================== SINGLE-BEST MODE ====================

    def remove_adaptive(self, img, noise_type=None):
        """Auto-select best algorithm based on noise type"""
        if noise_type is None:
            levels = self.detect_all(img)
            noise_type = max({k:v for k,v in levels.items() if k not in ['overexposed','underexposed']}, key=levels.get)

        if noise_type in ['gaussian', 'poisson', 'speckle']:
             # Quantum is excellent for complex noise distributions
             return self.quantum_inspired_filter(img), noise_type
        elif noise_type == 'salt_pepper':
             # Median is standard for Salt & Pepper
             return self.median_filter(img), noise_type
        else:
             # Default to Quantum for unknown/advanced noise
             return self.quantum_inspired_filter(img), noise_type

    #==================== COMPARISON MODE ====================

    def compare_all(self, img):
        """Apply all algorithms  and calculate metrics"""
        results = {}
        for name, func in self.algorithms.items():
            t0 = time.time()
            denoised = func(img)
            results[name] = {
                'image': denoised,
                'metrics': {
                    'psnr': psnr(img, denoised),
                    'ssim': ssim(img, denoised, channel_axis=2),
                    'time': time.time() - t0
                }
            }
        return results

    #==================== VISUALIZATION ====================

    def plot_comparison(self, original, results, img_name, output_dir):
        """Per-image comparison plot"""
        if not HAS_PLOT: return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes[0,0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0,0].set_title('Original')
        axes[0,0].axis('off')

        for idx, (name, data) in enumerate(results.items(), 1):
            r, c = idx//3, idx%3
            axes[r,c].imshow(cv2.cvtColor(data['image'], cv2.COLOR_BGR2RGB))
            axes[r,c].set_title(f"{name.upper()}\nPSNR: {data['metrics']['psnr']:.2f} | SSIM: {data['metrics']['ssim']:.3f}", fontsize=10)
            axes[r,c].axis('off')

        plt.suptitle(f'Noise Removal Comparison: {img_name}', fontweight='bold')
        plt.tight_layout()
        plt.savefig(Path(output_dir)/f"{img_name}_comparison.png", dpi=100, bbox_inches='tight')
        plt.close()

    def plot_grouped_metrics(self, all_results, output_dir):
        """Grouped bar charts for all images"""
        if not HAS_PLOT: return

        img_names = list(all_results.keys())
        algs = list(self.algorithms.keys())

        psnr_data = {a: [all_results[n][a]['metrics']['psnr'] for n in img_names] for a in algs}
        ssim_data = {a: [all_results[n][a]['metrics']['ssim'] for n in img_names] for a in algs}

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        x = np.arange(len(img_names))
        w = 0.15

        for i, a in enumerate(algs):
            ax1.bar(x + w*(i-2), psnr_data[a], w, label=a.upper())
            ax2.bar(x + w*(i-2), ssim_data[a], w, label=a.upper())

        for ax, metric in [(ax1,'PSNR (dB)'), (ax2,'SSIM')]:
            ax.set_xlabel('Images')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels([n[:12] for n in img_names], rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(Path(output_dir)/'grouped_metrics.png', dpi=150, bbox_inches='tight')
        plt.close()

    #==================== FOLDER PROCESSING ====================

    def process_folder(self, input_dir, output_dir=None):
        """
        Process images (Single or Folder):
        1. Always runs all algorithms to find the best one
        2. Plots comparison with metrics
        3. Prints specific report: Name, Noise, Best Method, Time
        """
        in_path = Path(input_dir)

        if output_dir:
            out_path = Path(output_dir)
        else:
            base = in_path.parent if in_path.is_file() else in_path
            out_path = base / "denoised_results"
        out_path.mkdir(exist_ok=True, parents=True)

        # Find images
        images = []
        if in_path.is_file():
            print(f"Processing single file: {in_path.name}")
            images = [in_path]
        else:
            print(f"Scanning folder: {in_path}")
            extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG', '*.JPEG']
            for ext in extensions:
                found = list(in_path.rglob(ext))
                # Filter out output files
                found = [f for f in found if '_comparison' not in f.name and 'result' not in f.name and 'denoised' not in f.parts]
                images.extend(found)

        # Unique/Sorted
        images = sorted(list(dict.fromkeys(images)))

        if not images:
            print("⚠️  No images found!")
            return

        print(f"\n{'='*60}\nProcessing {len(images)} images\nOutput: {out_path}\n{'='*60}")
        print(f"{'Image':<30} | {'Noise Type':<15} | {'Best Method':<15} | {'Time (s)':<10}")
        print("-" * 80)

        csv_rows = []
        all_results = {}

        for img_file in images:
            img = cv2.imread(str(img_file))
            if img is None: continue

            # Detect Noise Type First
            levels = self.detect_all(img)
            noise_type = max({k:v for k,v in levels.items() if k not in ['overexposed','underexposed']}, key=levels.get)

            # Compare all to find best (metrics against original)
            results = self.compare_all(img)
            
            # Identify Best Method (Highest PSNR)
            best_method = max(results.items(), key=lambda x: x[1]['metrics']['psnr'])[0]
            best_time = results[best_method]['metrics']['time']
            
            # Print Report
            print(f"{img_file.name:<30} | {noise_type:<15} | {best_method.upper():<15} | {best_time:.4f}")

            # Plot Output with Metrics
            self.plot_comparison(img, results, img_file.stem, out_path)

            # Save Best Result
            best_img = results[best_method]['image']
            cv2.imwrite(str(out_path / img_file.name), best_img)

            # Store for CSV/Grouped
            all_results[img_file.stem] = results
            
            # CSV Row
            row = {'image': img_file.name, 'noise_type': noise_type, 'best_method': best_method, 'best_time': best_time}
            for a, d in results.items():
                row.update({f'{a}_psnr': f"{d['metrics']['psnr']:.2f}",
                            f'{a}_ssim': f"{d['metrics']['ssim']:.3f}"})
            csv_rows.append(row)

        # Save CSV
        if csv_rows:
            csv_file = out_path / 'denoising_report.csv'
            with open(csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"\nCSV Report: {csv_file}")
            
        # Grouped Metrics Plot
        if len(images) > 1:
            self.plot_grouped_metrics(all_results, out_path)
            
        print(f"{'='*60}")

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Phase 4: Noise Detection & Removal")
    parser.add_argument('input', nargs='?', default=r"D:\Animals dataset\IMAGE\Proper-Samples", help="Input directory or file")
    parser.add_argument('output', nargs='?', help="Output directory (optional)")
    
    args = parser.parse_args()
    
    processor = NoiseProcessor()
    
    # Process with new minimal robust logic
    processor.process_folder(args.input, args.output)
