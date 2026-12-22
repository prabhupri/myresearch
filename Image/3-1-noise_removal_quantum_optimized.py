
"""
Phase 4: Advanced Noise Detection & Removal with Novel Quantum-Inspired Algorithm (Optimized)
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
from datetime import datetime
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool, cpu_count
import os
from scipy import ndimage

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except:
    HAS_PLOT = False



class NoiseProcessor:
    """Unified noise detection and removal with comparison framework"""

    def __init__(self, detection_threshold=0.1):
        self.threshold = detection_threshold

        # 4 removal algorithms (BM3D disabled)
        self.algorithms = {
            'median': self.median_filter,
            'bilateral': self.bilateral_filter,
            'nlm': self.nlm_filter,
            'quantum': self.quantum_inspired_filter
        }

    #==================== NOISE DETECTION ====================

    def _to_gray(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    def detect_gaussian(self, img):
        gray = self._to_gray(img)
        # 1. Blur the image to get the 'base' structure (removes noise)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # 2. Calculate the difference (High Frequency content = Edges + Noise)
        diff = cv2.absdiff(gray, blurred)
        # 3. Calculate the standard deviation of this difference
        # A high std_dev here means noise (assuming edges are sparse relative to pixels)
        noise_level = float(np.std(diff))
        
        # Normalize to a0-1 score (Tune the divisor 30.0 based on sensitivity)
        return min(noise_level / 30.0, 1.0)
    def detect_salt_pepper(self, img): 
        g = self._to_gray(img)
        return (np.sum(g > 240) + np.sum(g < 15)) / g.size
    def detect_poisson(self, img): 
        g = self._to_gray(img).astype(np.float32)/255
        m = np.mean(g)
        return min(np.var(g)/m, 1) if m > 0 else 0
    def detect_speckle(self, img): 
        g = self._to_gray(img).astype(np.float32)/255
        m = np.mean(g)
        return min(np.std(g)/m, 1) if m > 0 else 0

    def detect_all(self, img):
        """Detect all noise types"""
        gray = self._to_gray(img)
        hist = cv2.calcHist([gray], [0], None, [256], [0,256]).flatten()
        total = np.sum(hist)
        
        # Enhanced noise detection with thresholds
        gaussian_score = self.detect_gaussian(img)
        salt_pepper_score = (np.sum(gray > 240) + np.sum(gray < 15)) / gray.size
        poisson_score = self.detect_poisson(img)
        speckle_score = self.detect_speckle(img)
        
        # Calculate more specific noise indicators
        # Texture-based noise detection
        texture_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        texture_score = 1.0 / (1.0 + texture_var)  # Lower variance indicates smoother/noisier areas
        
        return {
            'gaussian': gaussian_score,
            'salt_pepper': salt_pepper_score,
            'poisson': poisson_score,
            'speckle': speckle_score,
            'texture': texture_score,  # New metric for texture vs noise
            'overexposed': np.sum(hist[240:])/total,
            'underexposed': np.sum(hist[:16])/total
        }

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

        An optimized version of the quantum-inspired denoising algorithm that maintains
        the core quantum mechanics principles while improving computational efficiency.

        Key optimizations:
        1. Vectorized operations for quantum state initialization
        2. Reduced quantum state space from 256 to 16 possible values (more efficient)
        3. Limited entanglement radius and iterations
        4. Efficient tensor operations for entanglement calculations
        5. Simplified measurement collapse process
        6. Early termination for low-noise regions
        7. Subsampling for large images
        """
        # Convert to float for quantum operations
        img_float = img.astype(np.float32) / 255.0
        
        # Handle both grayscale and color images
        if len(img_float.shape) == 2:  # Grayscale image
            h, w = img_float.shape
            c = 1
            img_float = img_float[:, :, np.newaxis]  # Add channel dimension
            img_work = img_float
            is_grayscale = True
        else:  # Color image
            h, w, c = img_float.shape
            img_work = img_float
            is_grayscale = False

        # Store original dimensions for later restoration
        orig_h, orig_w = img_float.shape[:2]
        
        # Check if image is too large, subsample for efficiency
        if h * w > 500000:  # If more than 0.5MP
            scale_factor_resize = min(500000 / (h * w), 1.0)
            new_h, new_w = int(h * scale_factor_resize), int(w * scale_factor_resize)
            img_resized = cv2.resize(img_work, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w
            img_work = img_resized

        # Reduced quantum state space for efficiency (16 instead of 32)
        state_size = 16

        # Create quantum state space for each pixel
        # Each pixel is represented as a superposition of possible true values
        # Using a more efficient approach: only process a subset of pixels for entanglement
        quantum_states = np.zeros((h, w, c, state_size), dtype=np.float32)

        # Vectorized initialization of quantum states
        for ch in range(c):
            # Convert observed values to state space
            observed_states = (img_work[:, :, ch] * state_size).astype(int)
            observed_states = np.clip(observed_states, 0, state_size - 1)  # Ensure valid indices

            # Create probability distributions for all pixels at once
            for val in range(state_size):
                # Calculate distance from all observed values to this state value
                distances = np.abs(observed_states - val)

                # Quantum wave function with tunneling effect - simplified
                amplitudes = np.exp(-distances**2 / 4.0)  # Reduced variance for efficiency
                quantum_states[:, :, ch, val] = amplitudes**2

            # Normalize all probability distributions
            # Use axis=-1 to handle both grayscale (h,w,1,state_size) and color (h,w,3,state_size) properly
            sum_vals = np.sum(quantum_states[:, :, ch, :], axis=-1, keepdims=True)
            # Avoid division by zero
            sum_vals = np.where(sum_vals == 0, 1, sum_vals)
            quantum_states[:, :, ch, :] /= sum_vals

        # Apply quantum entanglement between neighboring pixels (highly optimized)
        # Use a smaller radius and fewer iterations
        entanglement_radius = 1
        iterations = 2  # Increased to 2 for better results

        for iteration in range(iterations):
            new_states = quantum_states.copy()

            # Vectorized entanglement using convolution operations instead of nested loops
            # Create a kernel for the entanglement operation
            kernel_size = 2 * entanglement_radius + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
            kernel[entanglement_radius, entanglement_radius] = 0  # Exclude center pixel
            kernel = kernel / np.sum(kernel)  # Normalize to sum to 1

            # Apply entanglement to each channel and state dimension
            for ch in range(c):
                for s in range(state_size):
                    # Apply convolution to get weighted average of neighbors
                    neighbor_avg = ndimage.convolve(quantum_states[:, :, ch, s], kernel, mode='constant', cval=0.0)
                    # Mix with original state - increased mix factor for more effect
                    mix_factor = 0.3  # Adjusted for better results
                    new_states[:, :, ch, s] = (1 - mix_factor) * quantum_states[:, :, ch, s] + mix_factor * neighbor_avg

                # Renormalize the probability distribution for this channel
                sum_vals = np.sum(new_states[:, :, ch, :], axis=-1, keepdims=True)
                sum_vals = np.where(sum_vals == 0, 1, sum_vals)
                new_states[:, :, ch, :] /= sum_vals

            quantum_states = new_states

        # Early termination for low-noise regions
        noise_level = np.std(img_work)
        if noise_level < 0.02:  # Very low noise - just return original
            if orig_h != h or orig_w != w:  # If we subsampled, return resized original
                if is_grayscale:  # Grayscale
                    return cv2.resize((img_float.squeeze(axis=2) * 255).astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                else:
                    return cv2.resize((img_float * 255).astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            # Return the original img to ensure same dimensions
            return img
            
        # Optimized quantum wave function collapse
        result = np.zeros_like(img_work)

        # Process all pixels at once using vectorized operations
        for ch in range(c):
            # Get most probable values using argmax (deterministic for consistency)
            measured_states = np.argmax(quantum_states[:, :, ch, :], axis=-1)  # Use -1 for last axis

            # Convert back to full range
            result[:, :, ch] = measured_states / state_size

        # Apply coherence effect with a bilateral filter approximation for better results
        coherence_strength = 0.1  # Increased for better results

        if coherence_strength > 0 and result.size > 0:
            # Use bilateral filter for coherence as it works well for natural images
            result_uint8 = np.clip(result * 255, 0, 255).astype(np.uint8)
            
            # Apply bilateral filtering for natural image enhancement
            if len(result_uint8.shape) == 3:
                result = cv2.bilateralFilter(result_uint8, d=3, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0
            else:
                result = cv2.bilateralFilter(result_uint8, d=3, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0

        # If we subsampled, resize back to original size
        if orig_h != h or orig_w != w:  # Compare original dimensions with current
            if is_grayscale:  # Grayscale
                result = cv2.resize(result.squeeze(axis=2), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            else:
                result = cv2.resize(result, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Remove the extra dimension if grayscale was converted
        if is_grayscale:
            result = result.squeeze(axis=2)

        return np.clip(result * 255, 0, 255).astype(np.uint8)

    #==================== SINGLE-BEST MODE ====================

    def remove_adaptive(self, img, noise_type=None):
        """Auto-select best algorithm based on noise type"""
        if noise_type is None:
            levels = self.detect_all(img)
            # Create a copy of the dict with only the desired keys to avoid linter issues
            filtered_levels = {}
            for k, v in levels.items():
                if k not in ['overexposed', 'underexposed']:
                    filtered_levels[k] = v
            if filtered_levels:
                # Find key with maximum value
                noise_type = max(filtered_levels.items(), key=lambda item: item[1])[0]
            else:
                noise_type = 'gaussian'  # Default fallback

        if noise_type in ['gaussian', 'poisson']: return self.nlm_filter(img), noise_type
        elif noise_type == 'salt_pepper': return self.median_filter(img), noise_type
        elif noise_type in ['speckle']: return self.bilateral_filter(img), noise_type
        else: return self.quantum_inspired_filter(img), noise_type

    #==================== COMPARISON MODE ====================

    def compare_all(self, img):
        """Apply all algorithms and calculate metrics"""
        # Detect noise type for the original image
        noise_levels = self.detect_all(img)
        # Find dominant noise type
        filtered_levels = {}
        for k, v in noise_levels.items():
            if k not in ['overexposed', 'underexposed']:
                filtered_levels[k] = v
        dominant_noise = max(filtered_levels.items(), key=lambda item: item[1])[0] if filtered_levels else 'unknown'

        results = {}
        for name, func in self.algorithms.items():
            t0 = time.time()
            denoised = func(img)
            
            # Calculate metrics
            psnr_val = psnr(img, denoised)
            
            # Handle both grayscale and color images for SSIM
            if len(img.shape) == 2 or img.shape[-1] == 1:  # Grayscale
                ssim_val = ssim(img, denoised)
            else:  # Color image
                ssim_val = ssim(img, denoised, channel_axis=2)
                
            execution_time = time.time() - t0
            
            results[name] = {
                'image': denoised,
                'metrics': {
                    'psnr': psnr_val,
                    'ssim': ssim_val,
                    'time': execution_time
                },
                'noise_type': dominant_noise  # Store the detected noise type
            }
        results['original_noise_type'] = dominant_noise  # Store original noise type separately
        return results

    #==================== VISUALIZATION ====================

    def plot_comparison(self, original, results, img_name, output_dir):
        """Per-image comparison plot"""
        if not HAS_PLOT: return
        import matplotlib.pyplot as plt  # Import locally to satisfy linter

        # Get the original noise type
        original_noise_type = results.get('original_noise_type', 'unknown')
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes[0,0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0,0].set_title(f'Original\nDetected Noise: {original_noise_type}')
        axes[0,0].axis('off')

        # Skip the original noise type entry when plotting results
        algorithm_results = {k: v for k, v in results.items() if k != 'original_noise_type'}
        
        for idx, (name, data) in enumerate(algorithm_results.items(), 1):
            if idx >= 6:  # Prevent index out of bounds
                break
            r, c = idx//3, idx%3
            if r < 2 and c < 3:  # Ensure we're within subplot bounds
                axes[r,c].imshow(cv2.cvtColor(data['image'], cv2.COLOR_BGR2RGB))
                axes[r,c].set_title(f"{name.upper()}\nPSNR: {data['metrics']['psnr']:.2f} | SSIM: {data['metrics']['ssim']:.3f}\nTime: {data['metrics']['time']:.3f}s", fontsize=9)
                axes[r,c].axis('off')

        # Hide any unused subplots
        total_plots = 1 + len(algorithm_results)  # Original + algorithms
        for idx in range(total_plots, 6):
            r, c = idx//3, idx%3
            if r < 2 and c < 3:
                axes[r,c].axis('off')

        plt.suptitle(f'Noise Removal Comparison: {img_name} (Original Noise: {original_noise_type})', fontweight='bold')
        plt.tight_layout()
        plt.savefig(Path(output_dir)/f"{img_name}_comparison.png", dpi=100, bbox_inches='tight')
        plt.close()

    def plot_grouped_metrics(self, all_results, output_dir):
        """Grouped bar charts for all images"""
        if not HAS_PLOT: return
        import matplotlib.pyplot as plt  # Import locally to satisfy linter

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

    def process_single_image(self, args):
        """Process a single image - used for multiprocessing"""
        if len(args) == 3:  # Sequential processing format
            img_file, mode, out_path = args
            img = cv2.imread(str(img_file))
            if img is None:
                return None, None, None
        else:  # Multiprocessing format
            img_file, img, mode, out_path, noise_counter = args
        
        if mode == 'compare':
            # Comparison mode: all algorithms
            results = self.compare_all(img)
            
            # Per-image comparison plot (only visualization saved, not individual images)
            self.plot_comparison(img, results, img_file.stem, out_path)
            
            # Best algorithm using balanced PSNR and SSIM
            def calculate_combined_score(metrics):
                # Weighted Score: 70% emphasis on Visual Quality (SSIM), 30% on Fidelity (PSNR)
                # Multiplying SSIM by 40 makes a score of 1.0 roughly equal to a PSNR of 40
                return (metrics['psnr'] * 0.3) + (metrics['ssim'] * 40 * 0.7)
            
            best = max(results.items(), key=lambda x: calculate_combined_score(x[1]['metrics']))[0]
            
            # CSV row
            row = {'image': img_file.name, 'best_alg': best}
            for a, d in results.items():
                row.update({f'{a}_psnr': f"{d['metrics']['psnr']:.2f}",
                           f'{a}_ssim': f"{d['metrics']['ssim']:.3f}",
                           f'{a}_time': f"{d['metrics']['time']:.3f}"})
            return row, results, None
        else:
            # Single mode: detect and remove
            denoised, noise_type = self.remove_adaptive(img)
            noise_counter_local = Counter()
            noise_counter_local[noise_type] += 1
            
            cv2.imwrite(str(out_path/img_file.name), denoised)
            row = {'image': img_file.name, 'noise_type': noise_type}
            return row, None, noise_counter_local

    def process_folder(self, input_dir, output_dir=None, mode='single', save_csv=True, use_multiprocessing=True):
        """
        Process folder of images
        mode: 'single' (best algorithm) or 'compare' (all algorithms with metrics)
        use_multiprocessing: whether to use multiprocessing for parallel processing
        """
        in_path = Path(input_dir)

        if output_dir:
            out_path = Path(output_dir)
        else:
            # Create a dated folder with 'quantum' in the name in the Proper-Samples directory
            # According to project specification, use the specific output directory
            today = datetime.now().strftime('%Y-%m-%d')
            out_path = Path(rf"D:\Animals dataset\IMAGE\Proper-Samples\quantum_results_{today}")
            
        out_path.mkdir(parents=True, exist_ok=True)

        # Find images recursively in all subfolders
        print(f"Scanning folder: {in_path}")
        images = []
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG', '*.JPEG']

        for ext in extensions:
            # Recursive search with **/ pattern
            found = list(in_path.rglob(ext))
            images.extend(found)

        # Remove duplicates while preserving order
        images = list(dict.fromkeys(images))

        if images:
            # Show unique parent folders
            folders = sorted(set(img.parent for img in images))
            print(f"Found images in {len(folders)} folder(s):")
            for folder in folders:
                count = sum(1 for img in images if img.parent == folder)
                print(f"  {folder.relative_to(in_path) if folder != in_path else '.'} : {count} images")
        else:
            print("⚠️  No images found!")

        print(f"\n{'='*50}\nMode: {mode.upper()} | Images: {len(images)}\n{'='*50}")

        all_results = {}
        csv_rows = []
        noise_counter = Counter()

        if use_multiprocessing and len(images) > 1:
            # Prepare arguments for multiprocessing
            args_list = []
            for img_file in images:
                img = cv2.imread(str(img_file))
                if img is not None:
                    args_list.append((img_file, img, mode, out_path, noise_counter))
            
            # Use multiprocessing to process images in parallel
            num_processes = min(cpu_count(), len(args_list))
            print(f"Using {num_processes} processes for multiprocessing...")
            
            with Pool(processes=num_processes) as pool:
                results = pool.map(self.process_single_image, args_list)
            
            # Collect results
            for result in results:
                row, img_results, counter_update = result
                # Handle None results for invalid images
                if row is not None:
                    csv_rows.append(row)
                    
                    if mode == 'compare' and img_results is not None:
                        all_results[Path(row['image']).stem] = img_results
                
                if counter_update is not None:
                    for noise_type, count in counter_update.items():
                        noise_counter[noise_type] += count
        else:
            # Sequential processing (original method)
            for i, img_file in enumerate(images, 1):
                img = cv2.imread(str(img_file))
                if img is None: continue

                print(f"[{i}/{len(images)}] {img_file.name}...", end=' ')

                if mode == 'compare':
                    # Comparison mode: all algorithms
                    results = self.compare_all(img)
                    all_results[img_file.stem] = results

                    # Per-image comparison plot (only visualization saved, not individual images)
                    self.plot_comparison(img, results, img_file.stem, out_path)

                    # Best algorithm using balanced PSNR and SSIM
                    def calculate_combined_score(metrics):
                        # Weighted Score: 70% emphasis on Visual Quality (SSIM), 30% on Fidelity (PSNR)
                        # Multiplying SSIM by 40 makes a score of 1.0 roughly equal to a PSNR of 40
                        return (metrics['psnr'] * 0.3) + (metrics['ssim'] * 40 * 0.7)
                    
                    best = max(results.items(), key=lambda x: calculate_combined_score(x[1]['metrics']) if x[0] != 'original_noise_type' else -float('inf'))[0]

                    # Print detailed information for each algorithm
                    original_noise_type = results.get('original_noise_type', 'unknown')
                    print(f"\nImage: {img_file.name}")
                    print(f"Original Noise Type: {original_noise_type}")
                    for alg_name, alg_data in results.items():
                        if alg_name != 'original_noise_type':
                            print(f"  Method: {alg_name.upper()}, Time: {alg_data['metrics']['time']:.3f}s, PSNR: {alg_data['metrics']['psnr']:.2f}, SSIM: {alg_data['metrics']['ssim']:.3f}")
                    
                    print(f"  Best Method: {best.upper()}")

                    # CSV row
                    row = {'image': img_file.name, 'original_noise_type': original_noise_type, 'best_alg': best}
                    for a, d in results.items():
                        if a != 'original_noise_type':
                            row.update({f'{a}_psnr': f"{d['metrics']['psnr']:.2f}",
                                       f'{a}_ssim': f"{d['metrics']['ssim']:.3f}",
                                       f'{a}_time': f"{d['metrics']['time']:.3f}"})
                    csv_rows.append(row)
                    print(f"Completed: {img_file.name}")

                else:
                    # Single mode: detect and remove
                    denoised, noise_type = self.remove_adaptive(img)
                    noise_counter[noise_type] += 1

                    cv2.imwrite(str(out_path/img_file.name), denoised)
                    print(f"Image: {img_file.name}, Detected Noise: {noise_type}, Execution Time: N/A")
                    csv_rows.append({'image': img_file.name, 'noise_type': noise_type})
                    print(f"Completed: {img_file.name}")
                print()

        # Save CSV
        if save_csv and csv_rows:
            # Create a descriptive CSV filename
            csv_filename = f'{mode}_quantum_metrics_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            csv_file = out_path / csv_filename
            with open(csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"\nCSV Metrics File: {csv_file}")

        # Grouped metrics (compare mode only)
        if mode == 'compare' and all_results:
            self.plot_grouped_metrics(all_results, out_path)

        # Summary
        print(f"\n{'='*50}")
        if mode == 'single' and noise_counter:
            print("Noise Distribution:")
            for n, c in noise_counter.most_common():
                print(f"  {n}: {c}")
        
        print(f"Output stored in: {out_path}\n{'='*50}")

if __name__ == "__main__":
    import sys
    import argparse

    # Set specific input and output directories as requested
    input_dir = r"D:\Animals dataset\IMAGE\Proper-Samples\Wild"
    today = datetime.now().strftime('%Y-%m-%d')
    output_dir = rf"D:\Animals dataset\IMAGE\quantum_results_2026-01-11"
    
    parser = argparse.ArgumentParser(description="Phase 4: Noise Detection & Removal")
    parser.add_argument('input', nargs='?', default=input_dir, help="Input directory containing images")
    parser.add_argument('output', nargs='?', default=output_dir, help="Output directory (optional)")
    parser.add_argument('--compare', '-c', action='store_true', 
                       help="Compare all 5 algorithms with metrics (default: single mode)")
    
    args = parser.parse_args()
    
    # Run in compare mode by default
    mode = 'compare' if args.compare else 'compare'
    
    processor = NoiseProcessor()
    # Force sequential processing to avoid multiprocessing issues
    processor.process_folder(args.input, args.output, mode=mode, use_multiprocessing=False)
