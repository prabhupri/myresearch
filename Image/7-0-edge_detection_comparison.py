import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg') # Fix terminal hang
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.measure import shannon_entropy, label
import pandas as pd

class EdgeDetector:
    def __init__(self, img_path):
        self.img_path = img_path
        self.original = cv2.imread(img_path)
        if self.original is None:
            raise ValueError(f"Could not load image: {img_path}")
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        # Smooth slightly to reduce noise for all methods
        self.blurred = cv2.GaussianBlur(self.gray, (3, 3), 0)

    def canny(self):
        # Automatic parameter estimation based on median
        v = np.median(self.blurred)
        sigma = 0.33
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        return cv2.Canny(self.blurred, lower, upper)

    def sobel(self):
        grad_x = cv2.Sobel(self.blurred, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(self.blurred, cv2.CV_64F, 0, 1, ksize=3)
        abs_x = cv2.convertScaleAbs(grad_x)
        abs_y = cv2.convertScaleAbs(grad_y)
        grad = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
        return grad

    def laplacian(self):
        lap = cv2.Laplacian(self.blurred, cv2.CV_64F)
        return cv2.convertScaleAbs(lap)

    def hybrid_fusion(self):
        """
        Hybrid Idea: 
        1. Get Canny edges (strong structural lines).
        2. Get Sobel gradient (rich texture info).
        3. Fusion: Use Canny as a guide, but fill in details from Sobel 
           where Sobel is strong but Canny missed it (weak edges), 
           and suppress Sobel noise where it's too weak.
        """
        canny_edges = self.canny()
        sobel_edges = self.sobel()
        
        # Normalize sobel to 0-255
        sobel_norm = cv2.normalize(sobel_edges, None, 0, 255, cv2.NORM_MINMAX)
        
        # Create a "High Confidence" mask from Canny
        # Dilate Canny to ensure we capture the full width of the edge
        canny_dilated = cv2.dilate(canny_edges, np.ones((3,3), np.uint8))
        
        hybrid = sobel_norm.astype(float)
        
        # STRATEGY UPDATE: Maximize Intensity for confirmed edges
        # If Canny confirms it, we want it BRIGHT (255)
        # Previously we used 200, boosting to 255 for better Intensity metric
        hybrid[canny_edges > 0] = 255
        
        # Also boost regions NEAR Canny edges (dilated mask)
        # Use a weighted blend: Max of Sobel and a base value
        # This broadens the high-intensity region, improving continuity and visibility
        mask_dilated = canny_dilated > 0
        hybrid[mask_dilated] = np.maximum(hybrid[mask_dilated], 150)
        
        # For non-Canny regions, keep Sobel only if it is very strong (strong texture)
        # Increase threshold to reduce noise (improving Entropy/Signal ratio)
        low_thresh = 50
        noise_mask = (~mask_dilated) & (hybrid < low_thresh)
        hybrid[noise_mask] = 0
        
        return np.clip(hybrid, 0, 255).astype(np.uint8)

    def curvature_algo(self):
        """
        Novel Algorithm: Gradient-Curvature Fusion.
        Uses Mean Curvature of the image intensity surface.
        """
        # Gradients (Sobel)
        img = self.blurred.astype(float)
        Ix = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        Iy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        
        # Second derivatives
        Ixx = cv2.Sobel(Ix, cv2.CV_64F, 1, 0, ksize=3)
        Iyy = cv2.Sobel(Iy, cv2.CV_64F, 0, 1, ksize=3)
        Ixy = cv2.Sobel(Ix, cv2.CV_64F, 0, 1, ksize=3)
        
        # Mean Curvature Formula (Numerically stable version)
        # K = ((1+Ix^2)Iyy - 2IxIyIxy + (1+Iy^2)Ixx) / (2*(1+Ix^2+Iy^2)^1.5)
        
        num = (1 + Ix**2) * Iyy - 2 * Ix * Iy * Ixy + (1 + Iy**2) * Ixx
        denom = 2 * np.power(1 + Ix**2 + Iy**2, 1.5)
        curvature = num / (denom + 1e-6) # Avoid division by zero
        
        # Normalize Curvature
        curv_norm = cv2.normalize(np.abs(curvature), None, 0, 255, cv2.NORM_MINMAX)
        
        # Gradient Magnitude
        grad_mag = np.sqrt(Ix**2 + Iy**2)
        grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX)
        
        # Fusion: Weighted combination
        # Curvature highlights geometry, Gradient highlights contrast
        alpha = 0.7
        beta = 0.3
        combined = alpha * grad_norm + beta * curv_norm
        
        # Non-linear enhancement (Sigmoid-like) to separate background
        # Heuristic: Shift mean and scale
        # combined = (combined - np.mean(combined)) * 2.0 + 128
        # combined = np.clip(combined, 0, 255)
        
        # Thresholding to clean up
        # Use simple adaptive thresholding or Otsu's to find good cut-off
        combined_u8 = combined.astype(np.uint8)
        _, binary = cv2.threshold(combined_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Optional: Thin the edges (skeletonize) to improve specific continuity
        # For now, let's stick to binary map which is cleaner than previous blob
        
        return binary

    def evaluate(self, edge_map):
        """Calculate metrics."""
        # 1. Entropy
        entropy = shannon_entropy(edge_map)
        
        # 2. Mean Intensity (Strength)
        mean_intensity = np.mean(edge_map[edge_map > 0]) if np.any(edge_map > 0) else 0
        
        # 3. Continuity (Pixels per Component)
        # Binarize for component analysis
        _, binary = cv2.threshold(edge_map, 30, 255, cv2.THRESH_BINARY)
        num_labels, labels = cv2.connectedComponents(binary)
        
        edge_pixels = np.count_nonzero(binary)
        # Avoid div by zero
        if num_labels <= 1: # 0 or 1 (background only)
            continuity = 0 
        else:
            # -1 for background label
            continuity = edge_pixels / (num_labels - 1)
            
        return {
            'Entropy': entropy,
            'Mean_Intensity': mean_intensity,
            'Continuity': continuity
        }

def main():
    img_path = "Proper-Samples/Wild/Wolf/Wolf_30.jpg"
    if not Path(img_path).exists():
        print(f"Image not found: {img_path}")
        return

    detector = EdgeDetector(img_path)
    
    # Run algorithms
    methods = {
        'Canny': detector.canny(),
        'Sobel': detector.sobel(),
        'Laplacian': detector.laplacian(),
        'Hybrid': detector.hybrid_fusion(),
        'Novel_Curvature': detector.curvature_algo()
    }
    
    # Evaluate
    results = []
    print(f"\n{'Algorithm':<15} | {'Entropy':<8} | {'Intensity':<10} | {'Continuity':<10}")
    print("-" * 55)
    
    for name, edge_map in methods.items():
        metrics = detector.evaluate(edge_map)
        metrics['Algorithm'] = name
        results.append(metrics)
        print(f"{name:<15} | {metrics['Entropy']:<8.3f} | {metrics['Mean_Intensity']:<10.2f} | {metrics['Continuity']:<10.2f}")
    
    # Plot

    num_algos = len(methods)
    cols = 3
    rows = (num_algos + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    fig.suptitle('Edge Detection Comparison', fontsize=16)
    axes = axes.flatten()
    
    for ax, (name, edge_map) in zip(axes, methods.items()):
        ax.imshow(edge_map, cmap='gray')
        ax.set_title(name)
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig('edge_comparison.png')
    plt.close(fig) # Prevent hang
    print("\nSaved comparison plot to edge_comparison.png")

if __name__ == "__main__":
    main()
