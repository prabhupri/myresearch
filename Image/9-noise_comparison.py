"""
Noise Removal Algorithm Comparison
5 Algorithms: BM3D, NLM, Median, Bilateral, Novel Hybrid
Generates metrics (PSNR, SSIM) + graphs per image and grouped
"""

import cv2
import numpy as np
from pathlib import Path
import time
import csv
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
#TripleResNet
try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except:
    HAS_PLOT = False

try:
    import bm3d
    HAS_BM3D = True
except:
    HAS_BM3D = False
    print("Warning: bm3d not installed. Install with: pip install bm3d")

class NoiseRemovalComparison:
    """Compare 5 noise removal algorithms with metrics"""
    
    def __init__(self):
        self.algorithms = {
            'median': self.median_filter,
            'bilateral': self.bilateral_filter,
            'nlm': self.nlm_filter,
            'bm3d': self.bm3d_filter,
            'hybrid': self.hybrid_filter
        }
    
    # TRADITIONAL ALGORITHMS
    def median_filter(self, img):
        """Traditional: Median filter (best for salt-pepper)"""
        return cv2.medianBlur(img, 5)
    
    def bilateral_filter(self, img):
        """Traditional: Bilateral filter (edge-preserving)"""
        return cv2.bilateralFilter(img, 9, 75, 75)
    
    # LATEST ALGORITHMS
    def nlm_filter(self, img):
        """Latest: Non-Local Means (excellent for Gaussian noise)"""
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    
    def bm3d_filter(self, img):
        """Latest: BM3D (state-of-art for Gaussian noise)"""
        if not HAS_BM3D:
            return self.nlm_filter(img)  # Fallback
        
        # BM3D works on float [0,1]
        img_float = img.astype(np.float32) / 255.0
        
        # Apply BM3D per channel
        denoised = np.zeros_like(img_float)
        for c in range(3):
            denoised[:,:,c] = bm3d.bm3d(img_float[:,:,c], sigma_psd=25/255)
        
        return (np.clip(denoised, 0, 1) * 255).astype(np.uint8)
    
    # NOVEL ALGORITHM
    def hybrid_filter(self, img):
        """Novel: Adaptive hybrid based on local noise characteristics"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Detect local noise type using variance
        kernel_size = 15
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size**2)
        
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_var = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel) - local_mean**2
        
        # Create masks for different regions
        high_noise = (local_var > 400).astype(np.uint8)  # Use median
        low_noise = (local_var < 100).astype(np.uint8)   # Use bilateral
        
        # Apply different filters
        median_result = self.median_filter(img)
        bilateral_result = self.bilateral_filter(img)
        nlm_result = self.nlm_filter(img)
        
        # Blend based on noise level
        result = img.copy().astype(np.float32)
        
        for c in range(3):
            # High noise areas: median
            result[:,:,c] = np.where(high_noise, median_result[:,:,c], result[:,:,c])
            # Low noise areas: bilateral  
            result[:,:,c] = np.where(low_noise, bilateral_result[:,:,c], result[:,:,c])
            # Medium noise: NLM
            medium_mask = (1 - high_noise) * (1 - low_noise)
            result[:,:,c] = np.where(medium_mask, nlm_result[:,:,c], result[:,:,c])
        
        return result.astype(np.uint8)
    
    def calculate_metrics(self, original, denoised):
        """Calculate PSNR and SSIM"""
        psnr_val = psnr(original, denoised)
        ssim_val = ssim(original, denoised, channel_axis=2)
        return {'psnr': psnr_val, 'ssim': ssim_val}
    
    def process_image(self, img_path, output_dir=None):
        """Process single image with all algorithms"""
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        results = {}
        
        for name, func in self.algorithms.items():
            t0 = time.time()
            denoised = func(img)
            t1 = time.time()
            
            metrics = self.calculate_metrics(img, denoised)
            metrics['time'] = t1 - t0
            
            results[name] = {
                'image': denoised,
                'metrics': metrics
            }
        
        # Save images if output_dir specified
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(exist_ok=True)
            
            for name, data in results.items():
                out_file = out_path / f"{Path(img_path).stem}_{name}.jpg"
                cv2.imwrite(str(out_file), data['image'])
        
        # Generate per-image graph
        if HAS_PLOT and output_dir:
            self.plot_comparison(img, results, Path(img_path).stem, output_dir)
        
        return results
    
    def plot_comparison(self, original, results, img_name, output_dir):
        """Generate comparison plot for single image"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original
        axes[0,0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0,0].set_title('Original')
        axes[0,0].axis('off')
        
        # Results
        for idx, (name, data) in enumerate(results.items(), 1):
            row = idx // 3
            col = idx % 3
            
            axes[row, col].imshow(cv2.cvtColor(data['image'], cv2.COLOR_BGR2RGB))
            
            title = f"{name.upper()}\nPSNR: {data['metrics']['psnr']:.2f}\nSSIM: {data['metrics']['ssim']:.3f}"
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis('off')
        
        plt.suptitle(f'Noise Removal Comparison: {img_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        out_file = Path(output_dir) / f"{img_name}_comparison.png"
        plt.savefig(out_file, dpi=100, bbox_inches='tight')
        plt.close()
    
    def plot_grouped_metrics(self, all_results, output_dir):
        """Generate grouped bar charts for all images"""
        if not HAS_PLOT:
            return
        
        img_names = list(all_results.keys())
        algorithms = list(self.algorithms.keys())
        
        # Extract PSNR and SSIM
        psnr_data = {alg: [] for alg in algorithms}
        ssim_data = {alg: [] for alg in algorithms}
        
        for img_name in img_names:
            for alg in algorithms:
                psnr_data[alg].append(all_results[img_name][alg]['metrics']['psnr'])
                ssim_data[alg].append(all_results[img_name][alg]['metrics']['ssim'])
        
        # Plot PSNR
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        x = np.arange(len(img_names))
        width = 0.15
        
        for i, alg in enumerate(algorithms):
            offset = width * (i - 2)
            ax1.bar(x + offset, psnr_data[alg], width, label=alg.upper())
            ax2.bar(x + offset, ssim_data[alg], width, label=alg.upper())
        
        ax1.set_xlabel('Images')
        ax1.set_ylabel('PSNR (dB)')
        ax1.set_title('PSNR Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels([n[:15] for n in img_names], rotation=45, ha='right')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        ax2.set_xlabel('Images')
        ax2.set_ylabel('SSIM')
        ax2.set_title('SSIM Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels([n[:15] for n in img_names], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / 'grouped_metrics.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Grouped metrics saved: {Path(output_dir) / 'grouped_metrics.png'}")
    
    def process_folder(self, input_dir, output_dir=None):
        """Process all images in folder"""
        in_path = Path(input_dir)
        
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(exist_ok=True)
        else:
            out_path = in_path / "denoised_comparison"
            out_path.mkdir(exist_ok=True)
        
        # Find images
        images = []
        for ext in ['*.jpg', '*.png', '*.JPG', '*.PNG']:
            images.extend(in_path.glob(ext))
        
        all_results = {}
        csv_rows = []
        
        print(f"Processing {len(images)} images...")
        
        for i, img_file in enumerate(images, 1):
            print(f"[{i}/{len(images)}] {img_file.name}")
            
            results = self.process_image(img_file, out_path)
            if results:
                all_results[img_file.stem] = results
                
                # Best algorithm for this image
                best_alg = max(results.items(), key=lambda x: x[1]['metrics']['psnr'])[0]
                
                # CSV row
                row = {'image': img_file.name, 'best_algorithm': best_alg}
                for alg, data in results.items():
                    row[f'{alg}_psnr'] = f"{data['metrics']['psnr']:.2f}"
                    row[f'{alg}_ssim'] = f"{data['metrics']['ssim']:.3f}"
                    row[f'{alg}_time'] = f"{data['metrics']['time']:.3f}"
                
                csv_rows.append(row)
        
        # Save CSV
        if csv_rows:
            csv_file = out_path / 'comparison_metrics.csv'
            with open(csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"\nCSV saved: {csv_file}")
        
        # Grouped metrics plot
        if all_results:
            self.plot_grouped_metrics(all_results, out_path)
        
        print(f"\nDone! Output: {out_path}")

if __name__ == "__main__":
    import sys
    
    comp = NoiseRemovalComparison()
    
    if len(sys.argv) >= 2:
        input_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) >= 3 else None
        
        comp.process_folder(input_path, output_path)
    else:
        print("Usage: python 9-noise_comparison.py <input_folder> [output_folder]")
        print("\nExample:")
        print("  python 9-noise_comparison.py results")
        print("  python 9-noise_comparison.py results denoised_output")
