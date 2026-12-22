import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import filters, morphology, measure, segmentation
from skimage.metrics import structural_similarity as ssim
from skimage.filters.rank import entropy as local_entropy
from skimage.morphology import disk
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score
import time
try:
    from pipeline_logger import log_stage_time
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time

# For CRF post-processing
try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    CRF_AVAILABLE = True
except ImportError:
    CRF_AVAILABLE = False
    print("Warning: pydensecrf not installed. Install with: pip install pydensecrf")
    dcrf = None
    unary_from_softmax = None

class AdvancedHybridSegmentation:
    """
    Optimized Edge-Aware Hybrid Segmentation (2026)
    
    Features:
    - Novel HybridFusion with spectral coherence, entropy-based weighting,
      morphological gradient sigmoid, and multi-resolution fusion
    - 5 optimized algorithms: AdaptiveThresh, Watershed, EnhancedMaskRCNN (Replaced by CASS), 
      HybridFusion, Novel Curvature+Hybrid
    - IoU comparison support for before/after analysis
    """

    def __init__(self, img_path, gt_mask=None, verbose=True, device='cpu', 
                 intensity_augmentation=True):
        self.img = cv2.imread(img_path)
        self.img_rgb_path = img_path # Store path for CSV logging
        if self.img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        self.img_rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.device = device
        self.verbose = verbose
        self.intensity_augmentation = intensity_augmentation
        
        # Apply intensity rendering if enabled
        if self.intensity_augmentation:
            self.img_rgb = self._intensity_rendering(self.img_rgb)

        # If no ground truth provided, auto-generate using GrabCut
        if gt_mask is None:
            mask_path = os.path.splitext(img_path)[0] + "_mask.png"
            if os.path.exists(mask_path):
                gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            else:
                gt_mask = self.create_grabcut_mask(img_path, mask_path)
                if self.verbose:
                    print(f"Generated GrabCut mask and saved at: {mask_path}")

        self.gt_mask = gt_mask
        self.results = {"Original": self.img_rgb}
        self.masks = {}
        self.bboxes = {}
        self.metrics = {}
        self.execution_times = {}
        
        # Initialize enhanced models
        self.novel_edges = None # Placeholder

    # ------------------- Data Optimization -------------------
    def _intensity_rendering(self, img):
        """Bridge sensor gaps with intensity interpolation"""
        # Convert to LAB for better perceptual uniformity
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        
        # Adaptive histogram equalization on L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:,:,0] = clahe.apply(lab[:,:,0].astype(np.uint8))
        
        # Gamma correction for exposure adjustment
        gamma = 1.2
        lab[:,:,0] = np.power(lab[:,:,0]/255.0, 1/gamma) * 255.0
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        return enhanced
    
    # ------------------- Ground Truth via Enhanced GrabCut -------------------
    @staticmethod
    def create_grabcut_mask(img_path, output_path=None, iterations=10):
        """Enhanced GrabCut with more iterations for better accuracy"""
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")
        h, w = img.shape[:2]
        
        # Improved rectangle initialization
        margin = max(w, h) // 20
        rect = (margin, margin, w - 2*margin, h - 2*margin)
        
        mask = np.zeros(img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(img, mask, rect, bgdModel, fgdModel, iterations, cv2.GC_INIT_WITH_RECT)
        except cv2.error as e:
            print(f"GrabCut failed: {e}")
            return np.zeros((h, w), dtype=np.uint8)
        
        # More sophisticated mask combination
        mask_definite_fg = np.where((mask == 1) | (mask == 3), 1, 0).astype('uint8')
        mask_probable_fg = np.where((mask == 2), 0.5, 0).astype('float32')
        mask_combined = np.clip(mask_definite_fg + mask_probable_fg, 0, 1)
        mask_out = (mask_combined * 255).astype('uint8')
        
        if output_path:
            cv2.imwrite(output_path, mask_out)
        
        return mask_out

    # ------------------- 5 Optimized Segmentation Methods -------------------
    
    # Method 1: Adaptive Threshold (Multi-scale)
    def adaptive_threshold_segmentation(self):
        """Adaptive threshold with multiple scales and voting"""
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        thresholds = []
        for block_size in [11, 21, 31]:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, block_size, 2)
            thresholds.append(thresh)
        
        # Combine thresholds with voting
        combined = np.mean(thresholds, axis=0)
        return (combined > 127).astype(np.uint8) * 255
    
    # Method 2: Watershed Segmentation
    def watershed_segmentation(self):
        """Watershed algorithm for better boundary detection"""
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        markers = cv2.watershed(self.img_rgb, markers)
        mask = np.zeros_like(markers, dtype=np.uint8)
        mask[markers > 1] = 255
        
        return self._post_process_mask(mask)
    
    # Method 3: CASS-II (Contrastive Adaptive Structural Segmentation)
    def cass_segmentation(self):
        """
        CASS-II: Contrastive Adaptive Structural Segmentation
        Novel region-based segmentation algorithm
        No edges, no thresholds, no learning
        """

        img = self.img_rgb.astype(np.float32) / 255.0
        h, w, _ = img.shape

        # --------------------------------------------------
        # 1. Perceptual perturbations
        # --------------------------------------------------
        variants = []

        # Blur scales
        for sigma in (1, 3, 5):
            variants.append(cv2.GaussianBlur(img, (0, 0), sigma))

        # Gamma perturbations
        for g in (0.7, 1.3):
            variants.append(np.clip(img ** g, 0, 1))

        # Color projections
        variants.append(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB) / 255.0)
        variants.append(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV) / 255.0)

        stack = np.stack(variants, axis=0)

        # --------------------------------------------------
        # 2. Stability field (CORE NOVELTY)
        # --------------------------------------------------
        # Pixel-wise inverse variance across perturbations
        variance = np.var(stack, axis=0).mean(axis=2)
        stability = 1.0 / (variance + 1e-6)
        stability = cv2.normalize(stability, None, 0, 1, cv2.NORM_MINMAX)

        # --------------------------------------------------
        # 3. Structural coherence (texture consistency)
        # --------------------------------------------------
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

        lap = cv2.Laplacian(gray, cv2.CV_32F)
        coherence = cv2.GaussianBlur(np.abs(lap), (9, 9), 0)
        coherence = 1.0 / (coherence + 1e-6)
        coherence = cv2.normalize(coherence, None, 0, 1, cv2.NORM_MINMAX)

        # --------------------------------------------------
        # 4. Spatial dominance prior (soft, not center bias)
        # --------------------------------------------------
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2, w / 2
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        spatial = 1.0 - dist / dist.max()

        # --------------------------------------------------
        # 5. Unified dominance energy
        # --------------------------------------------------
        energy = (
            0.5 * stability +
            0.35 * coherence +
            0.15 * spatial
        )

        energy = cv2.normalize(energy, None, 0, 1, cv2.NORM_MINMAX)

        # --------------------------------------------------
        # 6. Basin flooding (novel region formation)
        # --------------------------------------------------
        seeds = energy > np.percentile(energy, 92)

        mask = np.zeros((h, w), dtype=np.uint8)
        visited = np.zeros((h, w), dtype=bool)

        stack_pixels = list(zip(*np.where(seeds)))

        while stack_pixels:
            y, x = stack_pixels.pop()
            if visited[y, x]:
                continue
            visited[y, x] = True
            mask[y, x] = 1

            for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if not visited[ny, nx]:
                        if energy[ny, nx] >= energy[y, x] * 0.85:
                            stack_pixels.append((ny, nx))

        # --------------------------------------------------
        # 7. Structural cleanup (no edges involved)
        # --------------------------------------------------
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        mask = cv2.connectedComponentsWithStats(mask, connectivity=8)[1]

        # Keep largest region only
        labels, counts = np.unique(mask, return_counts=True)
        if len(labels) > 1:
            largest = labels[1:][np.argmax(counts[1:])]
            mask = (mask == largest).astype(np.uint8)

        return mask * 255
    
    # Method 5: HybridFusion v5.0 (Smart "Shrink-Wrap" Fusion)
    def hybrid_fusion_segmentation(self):
        """
        HybridFusion v5.0 - The "Shrink-Wrap" Update
        
        PROBLEM SOLVED: Previous versions included too much background (over-segmentation).
        
        NEW STRATEGY:
        1. STRICT INTERSECTION CORE: High confidence = CASS AND Saliency.
           (Object must be both 'stable' and 'salient' - filters out stable background).
        2. BACKGROUND SUPPRESSION: Model border colors to penalize background-like pixels.
        3. GRABCUT REFINEMENT: Use the strict core to initialize GrabCut for 
           tight "shrink-wrapped" boundaries.
        """
        target_shape = self.img_rgb.shape[:2]
        h, w = target_shape
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        
        # ======== STEP 1: GATHER INPUTS ========
        # 1. CASS (Stability) - Good for texture
        cass_mask = self._cass_core_segmentation()
        
        # 2. Saliency (Attention) - Good for identifying "uniqueness"
        saliency_map = self._saliency_segmentation(return_float=True)
        
        # 3. K-means (Color) - Good for general separation
        kmeans_mask = self._kmeans_segmentation(2)
        
        # ======== STEP 2: BORDER-BASED BACKGROUND SUPPRESSION ========
        # Assumption: Image borders are usually background
        # Sample border pixels (top/bottom/left/right 5%)
        border_w = int(w * 0.05)
        border_h = int(h * 0.05)
        
        mask_border = np.zeros((h, w), dtype=np.uint8)
        mask_border[:border_h, :] = 1
        mask_border[-border_h:, :] = 1
        mask_border[:, :border_w] = 1
        mask_border[:, -border_w:] = 1
        
        # Compute color distance from average border color
        # This penalizes pixels that look like the edge of the image
        img_lab = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2LAB)
        mean_border_color = cv2.mean(img_lab, mask=mask_border)[:3]
        
        diff = img_lab.astype(np.float32) - np.array(mean_border_color)
        dist_from_bg = np.sqrt(np.sum(diff**2, axis=2))
        
        # Normalize: 0 = looks like background, 1 = looks different
        bg_suppression = cv2.normalize(dist_from_bg, None, 0, 1, cv2.NORM_MINMAX)
        
        # ======== STEP 3: STRICT CORE GENERATION (INTERSECTION) ========
        # We want pixels that are:
        # 1. Stable (CASS)
        # 2. Salient (Saliency)
        # 3. NOT looking like the border (Background Suppression)
        
        cass_float = cass_mask.astype(np.float32) / 255.0
        
        # Strict fusion equation
        fusion_score = (
            0.4 * cass_float + 
            0.3 * saliency_map + 
            0.3 * bg_suppression
        ) * cass_float # Multiplicative gating: If CASS says 0, it stays 0
        
        # ======== STEP 4: GRABCUT INITIALIZATION ========
        # Create a Trimap for GrabCut:
        # 0 = Sure Background (Score < 0.2)
        # 1 = Sure Foreground (Score > 0.6)
        # 2 = Probable Background (unused in mask dict usually, mapped to 2)
        # 3 = Probable Foreground (0.2 < Score < 0.6)
        
        mask_gc = np.zeros((h, w), dtype=np.uint8)
        mask_gc[:] = cv2.GC_PR_BGD # Default to probable background
        
        mask_gc[fusion_score > 0.65] = cv2.GC_FGD     # Sure Foreground (Strict)
        mask_gc[fusion_score > 0.25] = cv2.GC_PR_FGD  # Probable Foreground
        mask_gc[fusion_score <= 0.25] = cv2.GC_BGD    # Sure Background
        
        # Ensure we have at least SOME foreground
        if np.sum(mask_gc == cv2.GC_FGD) < 100:
            # Fallback: take top 10% of energy
            threshold = np.percentile(fusion_score, 90)
            mask_gc[fusion_score > threshold] = cv2.GC_FGD
            
        # ======== STEP 5: RUN GRABCUT ========
        try:
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            
            # Run GrabCut (initialized with mask)
            mask_gc, _, _ = cv2.grabCut(self.img_rgb, mask_gc, None, 
                                        bgdModel, fgdModel, 5, 
                                        cv2.GC_INIT_WITH_MASK)
            
            # Extract final mask: (Sure FG + Probable FG)
            final_mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 1).astype(np.uint8)
        except Exception as e:
            # Fallback to simple threshold if GrabCut fails
            print(f"GrabCut warning: {e}")
            final_mask = (fusion_score > 0.4).astype(np.uint8)
            
        # ======== STEP 6: FINAL CLEANUP ========
        # Keep largest connected component only
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            final_mask, connectivity=8)
        
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            final_mask = (labels == largest_label).astype(np.uint8)

        # Fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
        
        return final_mask * 255
    
    def _cass_core_segmentation(self):
        """
        Core CASS algorithm (used by HybridFusion)
        Returns mask matching cass_segmentation but for internal use
        """
        img = self.img_rgb.astype(np.float32) / 255.0
        h, w, _ = img.shape

        # 1. Perceptual perturbations
        variants = []
        for sigma in (1, 3, 5):
            variants.append(cv2.GaussianBlur(img, (0, 0), sigma))
        for g in (0.7, 1.3):
            variants.append(np.clip(img ** g, 0, 1))
        variants.append(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB) / 255.0)
        variants.append(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV) / 255.0)
        stack = np.stack(variants, axis=0)

        # 2. Stability field
        variance = np.var(stack, axis=0).mean(axis=2)
        stability = 1.0 / (variance + 1e-6)
        stability = cv2.normalize(stability, None, 0, 1, cv2.NORM_MINMAX)

        # 3. Structural coherence
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        coherence = cv2.GaussianBlur(np.abs(lap), (9, 9), 0)
        coherence = 1.0 / (coherence + 1e-6)
        coherence = cv2.normalize(coherence, None, 0, 1, cv2.NORM_MINMAX)

        # 4. Spatial dominance
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2, w / 2
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        spatial = 1.0 - dist / dist.max()

        # 5. Unified energy
        energy = 0.5 * stability + 0.35 * coherence + 0.15 * spatial
        energy = cv2.normalize(energy, None, 0, 1, cv2.NORM_MINMAX)

        # 6. Basin flooding
        seeds = energy > np.percentile(energy, 92)
        mask = np.zeros((h, w), dtype=np.uint8)
        visited = np.zeros((h, w), dtype=bool)
        stack_pixels = list(zip(*np.where(seeds)))

        while stack_pixels:
            y, x = stack_pixels.pop()
            if visited[y, x]:
                continue
            visited[y, x] = True
            mask[y, x] = 1
            for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if not visited[ny, nx]:
                        if energy[ny, nx] >= energy[y, x] * 0.85:
                            stack_pixels.append((ny, nx))

        # 7. Cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        mask = cv2.connectedComponentsWithStats(mask, connectivity=8)[1]
        labels, counts = np.unique(mask, return_counts=True)
        if len(labels) > 1:
            largest = labels[1:][np.argmax(counts[1:])]
            mask = (mask == largest).astype(np.uint8)

        return mask * 255
    
    def _kmeans_segmentation(self, k=2):
        """
        K-means clustering with CENTER-BIAS (not brightness assumption)
        
        Fix for low-contrast: Instead of assuming brighter=foreground,
        we pick the cluster that dominates the CENTER of the image.
        """
        h, w = self.img_rgb.shape[:2]
        
        # Reshape image for k-means
        pixels = self.img_rgb.reshape(-1, 3).astype(np.float32)
        
        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, 
                                         cv2.KMEANS_RANDOM_CENTERS)
        
        # Reshape labels back to image
        labels = labels.reshape(h, w)
        
        # CENTER-BIAS: Pick cluster dominant in center region (animal is usually centered)
        center_row_start = int(h * 0.35)
        center_row_end = int(h * 0.65)
        center_col_start = int(w * 0.35)
        center_col_end = int(w * 0.65)
        
        center_region = labels[center_row_start:center_row_end, center_col_start:center_col_end]
        
        # Count which cluster dominates the center
        unique, counts = np.unique(center_region, return_counts=True)
        fg_label = unique[np.argmax(counts)]
        
        return (labels == fg_label).astype(np.uint8)
    
    def _saliency_segmentation(self, return_float=False):
        """
        Saliency-based segmentation for LOW-CONTRAST cases
        
        Uses spectral residual saliency to detect "interesting" regions
        regardless of color similarity to background.
        """
        # Convert to LAB for better color perception
        lab = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        
        # Compute saliency using spectral residual method
        saliency_maps = []
        for channel in range(3):
            ch = lab[:, :, channel]
            
            # FFT
            fft = np.fft.fft2(ch)
            log_amplitude = np.log(np.abs(fft) + 1e-8)
            phase = np.angle(fft)
            
            # Spectral residual = log_amplitude - smoothed_log_amplitude
            smoothed = cv2.blur(log_amplitude, (3, 3))
            spectral_residual = log_amplitude - smoothed
            
            # Reconstruct with residual
            saliency_fft = np.exp(spectral_residual) * np.exp(1j * phase)
            saliency = np.abs(np.fft.ifft2(saliency_fft))
            
            # Square for emphasis
            saliency = saliency ** 2
            
            # Gaussian blur for smoothness
            saliency = cv2.GaussianBlur(saliency.astype(np.float32), (9, 9), 2.5)
            
            saliency_maps.append(saliency)
        
        # Combine channels
        combined_saliency = np.mean(saliency_maps, axis=0)
        
        # Normalize to 0-1
        if combined_saliency.max() > 0:
            combined_saliency = combined_saliency / combined_saliency.max()
        
        # Apply center-weighted prior (animals usually in center)
        h, w = combined_saliency.shape
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h // 2, w // 2
        center_weight = 1 - np.sqrt(((x - center_x) / (w/2))**2 + ((y - center_y) / (h/2))**2)
        center_weight = np.clip(center_weight, 0.3, 1.0)
        
        weighted_saliency = combined_saliency * center_weight
        
        if return_float:
            return weighted_saliency
        
        # Threshold using Otsu on saliency map
        saliency_uint8 = (weighted_saliency * 255).astype(np.uint8)
        _, binary = cv2.threshold(saliency_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return (binary > 127).astype(np.uint8)
    
    # ------------------- Advanced Post-Processing -------------------
    def _post_process_mask(self, mask):
        """Apply advanced morphological operations and CRF refinement"""
        if len(mask.shape) > 2:
            if mask.shape[2] == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
            else:
                mask = mask[:, :, 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        # Closing to fill holes
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)
        
        # Opening to remove noise
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
        
        # Connected Component Analysis
        if len(opened.shape) > 2:
            opened = cv2.cvtColor(opened, cv2.COLOR_RGB2GRAY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
        
        # Remove small components
        min_area = 50
        filtered_mask = np.zeros_like(opened)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered_mask[labels == i] = 1
        
        # Apply CRF if available
        if CRF_AVAILABLE:
            crf_refined = self._apply_crf(filtered_mask)
            return (crf_refined * 255).astype(np.uint8)
        else:
            return (filtered_mask * 255).astype(np.uint8)
    
    def _apply_crf(self, mask):
        """Conditional Random Field refinement for sharper edges"""
        if not CRF_AVAILABLE or dcrf is None or unary_from_softmax is None:
            return mask
        
        mask_float = mask.astype(np.float32)
        unary = np.stack([1 - mask_float, mask_float], axis=0)
        unary = np.ascontiguousarray(unary)
        
        try:
            d = dcrf.DenseCRF2D(self.img_rgb.shape[1], self.img_rgb.shape[0], 2)
            U = unary_from_softmax(unary)
            d.setUnaryEnergy(U)
            d.addPairwiseGaussian(sxy=3, compat=3)
            d.addPairwiseBilateral(sxy=80, srgb=13, rgbim=self.img_rgb, compat=10)
            Q = d.inference(5)
            refined_mask = np.argmax(Q, axis=0).reshape(self.img_rgb.shape[:2])
            return refined_mask
        except Exception as e:
            print(f"CRF failed: {e}")
            return mask

    # ------------------- Single Bounding Box -------------------
    @staticmethod
    def mask_to_single_bbox(mask):
        labels = measure.label(mask, connectivity=2)
        if labels.max() == 0:
            return None
        props = measure.regionprops(labels)
        largest = max(props, key=lambda r: r.area)
        y0, x0, y1, x1 = largest.bbox
        return [(x0, y0, x1, y1)]

    @staticmethod
    def draw_bboxes(img, bboxes, color=(0, 255, 0), thickness=2):
        img_copy = img.copy()
        if bboxes is None:
            return img_copy
        for x0, y0, x1, y1 in bboxes:
            cv2.rectangle(img_copy, (x0, y0), (x1, y1), color, thickness)
        return img_copy

    # ------------------- Metrics -------------------
    @staticmethod
    def compute_segmentation_metrics(gt_mask, pred_mask):
        if gt_mask.shape != pred_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]), 
                                 interpolation=cv2.INTER_NEAREST)
        
        gt_flat = (gt_mask.flatten() > 0)
        pred_flat = (pred_mask.flatten() > 0)
        
        min_len = min(len(gt_flat), len(pred_flat))
        gt_flat = gt_flat[:min_len]
        pred_flat = pred_flat[:min_len]
        
        metrics = {
            'Precision': precision_score(gt_flat, pred_flat, zero_division=0),
            'Recall': recall_score(gt_flat, pred_flat, zero_division=0),
            'F1': f1_score(gt_flat, pred_flat, zero_division=0),
            'IoU': jaccard_score(gt_flat, pred_flat, zero_division=0)
        }
        return metrics

    # ------------------- Processing (5 Optimized Methods) -------------------
    def process_methods(self):
        """Process all 5 optimized segmentation methods"""
        total_start = time.time()
        method_funcs = {
            "Novel_Curvature+Adaptive": self.novel_adaptive,
            "Novel_Curvature+Watershed": self.novel_watershed,
            "Novel_Curvature+CASS": self.novel_cass,
            "HybridFusion_v6": self.hybrid_fusion_v6_segmentation,
            #"Novel_Curvature+Hybrid": self.novel_hybrid,
        }

        methods = {}
        
        for name, func in method_funcs.items():
            if self.verbose:
                print(f"  Processing {name}...", end=" ")
            
            start_time = time.time()
            if self.verbose:
                print(f"  Processing {name} ({func.__name__ if hasattr(func, '__name__') else 'Method'})...", end=" ")
            
            start_time = time.time()
            mask = func()
            end_time = time.time()
            execution_time = end_time - start_time
            
            methods[name] = mask
            self.execution_times[name] = execution_time
            
            if self.verbose:
                print(f"{execution_time:.4f}s")

        for name, mask in methods.items():
            self.masks[name] = mask
            self.bboxes[name] = self.mask_to_single_bbox(mask)
            if self.gt_mask is not None:
                self.metrics[name] = self.compute_segmentation_metrics(self.gt_mask, mask)

        self.results.update({f"{name}_mask": cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
                             for name, mask in self.masks.items()})

        if self.verbose:
            print(f"\nProcessed {len(methods)} segmentation methods.")
            print("\nExecution Time Summary:")
            sorted_times = sorted(self.execution_times.items(), key=lambda x: x[1])
            for method, exec_time in sorted_times:
                print(f"  {method:18s}: {exec_time:.6f}s")
            print(f"\n  Fastest: {sorted_times[0][0]} ({sorted_times[0][1]:.6f}s)")
            print(f"  Slowest: {sorted_times[-1][0]} ({sorted_times[-1][1]:.6f}s)")
            
        try:
             log_stage_time("Segmentation", time.time() - total_start, details=f"Methods: {len(methods)}")
        except: pass

    # ------------------- Visualization -------------------
    def plot_masks(self, save_path='segmentation_masks.png'):
        """Plot all segmentation masks overlaid on original image"""
        n = len(self.masks)
        cols = 3
        rows = (n + 2) // 3
        
        fig = plt.figure(figsize=(15, 4 * rows))
        #fig.suptitle('Optimized Segmentation Methods (5 Algorithms)', fontsize=16, fontweight='bold', y=0.995)
        
        for i, (name, mask) in enumerate(self.masks.items(), 1):
            ax = plt.subplot(rows, cols, i)
            
            overlay = self.img_rgb.copy()
            
            if mask.shape != self.img_rgb.shape[:2]:
                mask_resized = cv2.resize(mask, (self.img_rgb.shape[1], self.img_rgb.shape[0]), 
                                         interpolation=cv2.INTER_NEAREST)
            else:
                mask_resized = mask
            
            mask_colored = np.zeros_like(self.img_rgb)
            mask_colored[:, :, 1] = mask_resized  # Green channel
            
            alpha = 0.4
            overlay = cv2.addWeighted(overlay, 1-alpha, mask_colored, alpha, 0)
            
            # Add IoU if available
            iou_text = ""
            if name in self.metrics:
                iou_text = f"\nIoU: {self.metrics[name]['IoU']:.4f}"
            
            ax.imshow(overlay)
            ax.set_title(f'{name}{iou_text}\nTime: {self.execution_times.get(name, 0):.4f}s', 
                        fontsize=10, fontweight='bold', pad=8)
            ax.axis('off')
        
        plt.subplots_adjust(hspace=0.35, wspace=0.15, top=0.96, bottom=0.02)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved segmentation masks plot to: {save_path}")
        plt.close()

    def plot_bboxes(self, save_path='segmentation_bboxes.png'):
        n = len(self.bboxes)
        cols = 3
        rows = (n + 2) // 3
        
        fig = plt.figure(figsize=(15, 4 * rows))
        #fig.suptitle('Bounding Box Detection', fontsize=16, fontweight='bold', y=0.995)
        
        for i, (name, boxes) in enumerate(self.bboxes.items(), 1):
            ax = plt.subplot(rows, cols, i)
            img_box = self.img_rgb.copy()
            if boxes:
                img_box = self.draw_bboxes(img_box, boxes)
            
            ax.imshow(img_box)
            ax.set_title(f"{name} BBox\nTime: {self.execution_times.get(name, 0):.4f}s", 
                        fontsize=10, fontweight='bold', pad=8)
            ax.axis('off')
        
        plt.subplots_adjust(hspace=0.35, wspace=0.15, top=0.96, bottom=0.02)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved bounding boxes plot to: {save_path}")
        plt.close()

    def plot_metrics(self, save_path='segmentation_metrics.png'):
        if not self.metrics:
            print("No metrics available. Provide ground-truth mask.")
            return
        
        metric_names = list(next(iter(self.metrics.values())).keys())
        metric_names.append('Execution Time (s)')
        
        methods = list(self.metrics.keys())
        n_metrics = len(metric_names)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metric_names):
            if metric == 'Execution Time (s)':
                values = [self.execution_times.get(m, 0) for m in methods]
            else:
                values = [self.metrics[m][metric] for m in methods]
            
            bars = axes[idx].bar(methods, values, color=plt.cm.Set3(np.linspace(0, 1, len(methods))))
            axes[idx].set_title(metric, fontsize=12, fontweight='bold')
            axes[idx].set_xticks(range(len(methods)))
            axes[idx].set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
            axes[idx].grid(alpha=0.3, axis='y')
            
            for j, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                             f'{val:.3f}' if val < 1 else f'{val:.2f}',
                             ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics plot to: {save_path}")
        plt.close()

    def save_metrics_csv(self, csv_path='segmentation_metrics.csv'):
        """Save metrics to CSV"""
        if not self.metrics:
             return
             
        import pandas as pd
        
        # Flatten metrics for DataFrame
        data = []
        for method, results in self.metrics.items():
            row = {'Method': method, 'Image': os.path.basename(self.img_rgb_path if hasattr(self, 'img_rgb_path') else "Unknown")}
            row.update(results)
            row['ExecutionTime'] = self.execution_times.get(method, 0)
            data.append(row)
            
        df = pd.DataFrame(data)
        
        # Append if exists, else create
        if os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, index=False)
        
        print(f"Appended metrics to: {csv_path}")
    
    
    # ------------------- Novel Curvature Suite -------------------
    def _compute_novel_edges(self):
        """Compute and store Novel Edge Map (Gradient + Curvature)"""
        if self.novel_edges is not None:
             return self.novel_edges
             
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0).astype(float)
        
        Ix = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        Iy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        Ixx = cv2.Sobel(Ix, cv2.CV_64F, 1, 0, ksize=3)
        Iyy = cv2.Sobel(Iy, cv2.CV_64F, 0, 1, ksize=3)
        Ixy = cv2.Sobel(Ix, cv2.CV_64F, 0, 1, ksize=3)
        
        num = (1 + Ix**2) * Iyy - 2 * Ix * Iy * Ixy + (1 + Iy**2) * Ixx
        denom = 2 * np.power(1 + Ix**2 + Iy**2, 1.5)
        curvature = num / (denom + 1e-6)
        
        curv_norm = cv2.normalize(np.abs(curvature), None, 0, 255, cv2.NORM_MINMAX)
        grad_mag = np.sqrt(Ix**2 + Iy**2)
        grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX)
        
        # Fusion
        alpha, beta = 0.7, 0.3
        combined = alpha * grad_norm + beta * curv_norm
        
        # No Otsu - Use Statistical Thresholding
        # Heuristic: Keep strong edges above mean + 0.5 std dev
        combined_u8 = combined.astype(np.uint8)
        _, binary = cv2.threshold(combined_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
       
        # Save edge map for user visibility "Edge first"
        self.novel_edges = binary
        
        # Save to disk mainly for verification if running single
        if self.verbose:
             cv2.imwrite("Novel_Curvature_EdgeMap.png", self.novel_edges)
             
        return self.novel_edges

    def novel_adaptive(self):
        self._compute_novel_edges()
        # Use Novel Edges to refine Adaptive Thresholding
        # Mask out strong edges from the adaptive result to separate touching objects
        base = self.adaptive_threshold_segmentation()
        edges = self.novel_edges
        # Strong edges > 100 act as separators
        refined = base.copy()
        refined[edges > 100] = 0
        return self._post_process_mask(refined)

    def novel_watershed(self):
        self._compute_novel_edges()
        # Use Novel Edge Map as the "Gradient" for Watershed
        edges = self.novel_edges
        
        # Markers
        # Sure background = weak edges
        sure_bg = (edges < 50).astype(np.uint8)
        # Sure foreground = internal to objects (low edge response but high intensity?)
        # Let's use distance transform of inverted edges
        dist_transform = cv2.distanceTransform((255-edges), cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        unknown = cv2.subtract(sure_bg, sure_fg) # This logic is tricky with edges vs regions
        # Better: Standard Watershed markers
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Watershed on RGB using these markers
        markers = cv2.watershed(self.img_rgb, markers)
        mask = np.zeros_like(edges)
        mask[markers > 1] = 255
        return self._post_process_mask(mask)

    def novel_cass(self):
        self._compute_novel_edges()
        # Run CASS but maybe can't easily inject edges without rewriting huge CASS func.
        # So we Post-Refine CASS with Novel Edges
        cass_mask = self.cass_segmentation()
        # Subtract strong edges to ensure separation
        refined = cass_mask.copy()
        refined[self.novel_edges > 128] = 0
        return self._post_process_mask(refined)

    def novel_hybrid(self):
        self._compute_novel_edges()
        # Run HybridFusion
        hf_mask = self.hybrid_fusion_segmentation()
        refined = hf_mask.copy()
        refined[self.novel_edges > 150] = 0
        return self._post_process_mask(refined)

    # Method 6: HybridFusion v6 (Recover-Refine Architecture)
    def hybrid_fusion_v6_segmentation(self):
        """
        HybridFusion v6 - Recover-Refine Architecture
        
        Design Shift: Decouples recovery from refinement.
        1. Recovery Stage: CASS + Saliency dominated recovery to catch limbs/tails.
        2. Refinement Stage: GrabCut with confidence stratification (Background is not forced).
        3. Pruning: Shape-constrained pruning (Keep multiple significant components).
        """
        h, w = self.img_rgb.shape[:2]
        image_area = h * w
        
        # 1. Edge Detection (First Priority)
        edges = self._compute_novel_edges()
        edges_f = edges.astype(np.float32) / 255.0
        
        # Gather Inputs
        # CASS (Stability)
        if hasattr(self, '_cass_core_segmentation'):
             cass_mask = self._cass_core_segmentation()
        else:
             cass_mask = self.cass_segmentation() # Fallback
             
        cass_f = cass_mask.astype(np.float32) / 255.0
        
        # Saliency
        saliency_map = self._saliency_segmentation(return_float=True)
        
        # Background Suppression (Reuse logic from v5)
        border_w, border_h = int(w * 0.05), int(h * 0.05)
        mask_border = np.zeros((h, w), dtype=np.uint8)
        mask_border[:border_h, :] = 1; mask_border[-border_h:, :] = 1
        mask_border[:, :border_w] = 1; mask_border[:, -border_w:] = 1
        
        img_lab = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2LAB)
        mean_border_color = cv2.mean(img_lab, mask=mask_border)[:3]
        diff = img_lab.astype(np.float32) - np.array(mean_border_color)
        dist_from_bg = np.sqrt(np.sum(diff**2, axis=2))
        bg_suppression = cv2.normalize(dist_from_bg, None, 0, 1, cv2.NORM_MINMAX)
        
        # 2. Recovery Stage (Novelty)
        # Additive recovery: score = 0.50*CASS + 0.30*Saliency + 0.10*BG + 0.10*Edges
        # Incorporating Edges to boost boundaries
        recovery_score = (0.50 * cass_f + 0.30 * saliency_map + 0.10 * bg_suppression + 0.10 * edges_f)
        
        # Adaptive Threshold (Image-aware)
        tau_recover = np.percentile(recovery_score, 70)
        
        # 3. Confidence Stratification for GrabCut
        mask_gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        
        # High confidence -> Foreground
        mask_gc[recovery_score > 0.75] = cv2.GC_FGD
        # Medium confidence -> Probable FG
        mask_gc[(recovery_score > 0.55) & (recovery_score <= 0.75)] = cv2.GC_PR_FGD
        # Low confidence -> Background
        mask_gc[recovery_score < 0.25] = cv2.GC_BGD
        
        # Safety: If too little FG, force top 10%
        if np.sum(mask_gc == cv2.GC_FGD) < 100:
             mask_gc[recovery_score > np.percentile(recovery_score, 90)] = cv2.GC_FGD
             
        # 4. GrabCut Refinement
        try:
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            mask_gc, _, _ = cv2.grabCut(self.img_rgb, mask_gc, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)
            final_mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 1).astype(np.uint8)
        except Exception:
            final_mask = (recovery_score > tau_recover).astype(np.uint8)
            
        # 5. Shape-Constrained Pruning (Not just largest component)
        # Keep components > 2% Area
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
        accumulated_mask = np.zeros_like(final_mask)
        
        for i in range(1, num_labels): # Skip background 0
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 0.02 * image_area:
                accumulated_mask[labels == i] = 1
                
        final_mask = accumulated_mask * 255
        
        return self._post_process_mask(final_mask)

    def analyze_best_method(self):
        """Analyze and report the best segmentation method"""
        if not self.metrics:
            print("No metrics available for analysis.")
            return
        
        print("\n" + "="*70)
        print("SEGMENTATION METHOD ANALYSIS (5 OPTIMIZED ALGORITHMS)")
        print("="*70)
        
        methods = list(self.metrics.keys())
        metric_names = list(next(iter(self.metrics.values())).keys())
        
        print("\nBest Method per Metric:")
        print("-"*70)
        for metric in metric_names:
            best_method = max(methods, key=lambda x: self.metrics[x][metric])
            best_value = self.metrics[best_method][metric]
            print(f"  {metric:15s}: {best_method:18s} ({best_value:.4f})")
        
        print("\nSpeed Analysis:")
        print("-"*70)
        sorted_by_speed = sorted(self.execution_times.items(), key=lambda x: x[1])
        for method, time_val in sorted_by_speed:
            speed_indicator = "*" * min(3, int(3 - time_val/2))
            print(f"  {method:18s}: {time_val:8.6f}s {speed_indicator}")
        
        print("\nOverall Recommendation:")
        print("-"*70)
        
        # Composite score (IoU-focused: 40% IoU, 25% Precision, 25% Recall, 10% Speed)
        composite_scores = {}
        for method in methods:
            if method in self.metrics and method in self.execution_times:
                iou = self.metrics[method].get('IoU', 0)
                precision = self.metrics[method].get('Precision', 0)
                recall = self.metrics[method].get('Recall', 0)
                max_time = max(self.execution_times.values())
                speed_score = 1 - (self.execution_times[method] / max_time)
                
                composite = (iou * 0.40 + precision * 0.25 + recall * 0.25 + speed_score * 0.10)
                composite_scores[method] = composite
        
        if composite_scores:
            best_overall = max(composite_scores.keys(), key=lambda x: composite_scores[x])
            print(f"\n  [BEST] OVERALL: {best_overall}")
            print(f"     Composite Score: {composite_scores[best_overall]:.4f}")
            print(f"     IoU: {self.metrics[best_overall]['IoU']:.4f}")
            print(f"     Precision: {self.metrics[best_overall]['Precision']:.4f}")
            print(f"     Recall: {self.metrics[best_overall]['Recall']:.4f}")
            print(f"     F1: {self.metrics[best_overall]['F1']:.4f}")
            print(f"     Speed: {self.execution_times[best_overall]:.6f}s")
        
        print("\n" + "="*70)


# ------------------- USAGE -------------------
if __name__ == "__main__":
    import argparse
    import glob
    
    parser = argparse.ArgumentParser(description="Hybrid Segmentation Analysis")
    parser.add_argument('--single', type=str, help="Path to a single image to process")
    args = parser.parse_args()
    
    # Input directories (used if --single is not provided)
    input_dirs = [
        r"D:\Animals dataset\IMAGE\Proper-Samples\Wild",
        r"D:\Animals dataset\IMAGE\Proper-Samples\Domestic"
    ]
    
    # Output directory
    output_dir = r"D:\Animals dataset\IMAGE\Proper-Samples\SegResult"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print("="*70)
    print("OPTIMIZED HYBRID SEGMENTATION ANALYSIS")
    print("Novel Curvature + HybridFusion v6 Suite")
    print("="*70)
    print(f"\nAlgorithms: Novel_Curvature + [Adaptive, Watershed, CASS, Hybrid], HybridFusion_v6")
    print(f"Output directory: {output_dir}\n")
    
    processed_count = 0
    errors = []
    all_metrics = {}
    
    # Define the list of images to process
    if args.single:
        if not os.path.exists(args.single):
            print(f"Error: Single image path not found: {args.single}")
            exit(1)
        image_files = [args.single]
        print(f"Processing SINGLE image: {args.single}")
        input_dirs = [] # Disable directory scanning
    else:
        # Build list from directories (logic moved here)
        image_files = []
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        for input_dir in input_dirs:
            if not os.path.exists(input_dir):
                print(f"Warning: Directory not found: {input_dir}")
                continue
            print(f"\nScanning directory: {input_dir}")
            for root, dirs, files in os.walk(input_dir):
                for file in files:
                    if '_mask' in file.lower(): continue
                    if any(file.lower().endswith(ext.replace('*', '')) for ext in extensions):
                        image_files.append(os.path.join(root, file))

    for img_path in image_files:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        # Try to infer category from path, else 'Single'
        category = os.path.basename(os.path.dirname(img_path))
        if args.single:
             category = "Single"
        
        unique_base_name = f"{category}_{base_name}"
        
        print(f"\nProcessing: {unique_base_name}...")
        
        try:
            segmenter = AdvancedHybridSegmentation(img_path, verbose=True, device='cpu')
            segmenter.process_methods()
            
            # Save comparison plot
            plot_path = os.path.join(output_dir, f"{unique_base_name}_Comparison.png")
            segmenter.plot_masks(save_path=plot_path)
            
            # Save BBoxes plot
            bbox_path = os.path.join(output_dir, f"{unique_base_name}_BBoxes.png")
            segmenter.plot_bboxes(save_path=bbox_path)
            
            # Save metrics plot
            metrics_path = os.path.join(output_dir, f"{unique_base_name}_Metrics.png")
            segmenter.plot_metrics(save_path=metrics_path)
            
            # Save metrics to CSV
            csv_path = os.path.join(output_dir, "segmentation_results.csv")
            segmenter.save_metrics_csv(csv_path=csv_path)
            
            # Analyze best method
            segmenter.analyze_best_method()
            
            # Collect metrics for summary
            all_metrics[unique_base_name] = segmenter.metrics
            
            processed_count += 1
            
        except Exception as e:
            print(f"  ERROR processing {img_path}: {str(e)}")
            errors.append((img_path, str(e)))
            # import traceback
            # traceback.print_exc()
    
    # ================= SUMMARY REPORT =================
    print("\n" + "="*70)
    print("PROCESSING COMPLETE - IoU COMPARISON SUMMARY")
    print("="*70)
    print(f"Total processed: {processed_count}")
    print(f"Errors: {len(errors)}")
    
    if all_metrics:
        print("\n" + "-"*70)
        print("AVERAGE IoU PER METHOD (All Images):")
        print("-"*70)
        
        # Calculate average IoU for each method
        method_iou_sums = {}
        method_counts = {}
        
        for img_name, metrics in all_metrics.items():
            for method, method_metrics in metrics.items():
                if method not in method_iou_sums:
                    method_iou_sums[method] = 0
                    method_counts[method] = 0
                method_iou_sums[method] += method_metrics.get('IoU', 0)
                method_counts[method] += 1
        
        avg_ious = {method: method_iou_sums[method] / method_counts[method] 
                    for method in method_iou_sums}
        
        sorted_by_iou = sorted(avg_ious.items(), key=lambda x: x[1], reverse=True)
        for method, avg_iou in sorted_by_iou:
            stars = "*" * min(5, int(avg_iou * 5))
            print(f"  {method:18s}: {avg_iou:.4f} {stars}")
        
        if sorted_by_iou:
            print(f"\n  [BEST] AVERAGE IoU: {sorted_by_iou[0][0]} ({sorted_by_iou[0][1]:.4f})")
    
    if errors:
        print("\nFailed images:")
        for path, err in errors:
            print(f"  {os.path.basename(path)}: {err}")
    
    print("\n" + "="*70)