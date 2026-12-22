import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from skimage import feature, measure, segmentation, filters, morphology
from skimage.metrics import structural_similarity as ssim
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import scipy.ndimage as ndi
from scipy.spatial.distance import cdist
import pandas as pd
import warnings
import os
import time
try:
    from pipeline_logger import log_stage_time
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time

warnings.filterwarnings('ignore')

class NovelHybridCropper:
    """
    Novel Hybrid Auto-Cropping System with Advanced Enhancement Techniques
    
    Research Innovation:
    1. Multi-Scale Attention Mechanism
    2. Adaptive Saliency Fusion
    3. Content-Aware Boundary Refinement
    4. Perceptual Quality Assessment
    """
    
    def __init__(self):
        self.methods = {
            'traditional_contour': self._traditional_contour,
            'enhanced_saliency': self._enhanced_saliency,
            'attention_guided': self._attention_guided_crop,
            'adaptive_clustering': self._adaptive_clustering_crop,
            'multi_scale_gradient': self._multi_scale_gradient,
            'perceptual_crop': self._perceptual_crop,
            'hybrid_fusion': self._hybrid_fusion_crop
        }
        self.metrics_history = []
        
    def load_and_preprocess(self, image_path):
        """Advanced image loading with preprocessing"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
            
        # Multi-scale preprocessing
        original = image.copy()
        
        # Noise reduction with edge preservation
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Contrast enhancement using CLAHE
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return {
            'original': original,
            'denoised': denoised,
            'enhanced': enhanced,
            'gray': cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY),
            'hsv': cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        }
    
    def _compute_multi_scale_saliency(self, image_dict):
        """Novel multi-scale saliency computation"""
        saliency_maps = []
        
        # Custom spectral residual saliency (fallback for cv2.saliency)
        gray = image_dict['gray']
        fft = np.fft.fft2(gray.astype(np.float32))
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        phase = np.angle(fft_shift)
        log_magnitude = np.log(magnitude + 1e-8)
        spectral_residual = log_magnitude - cv2.GaussianBlur(log_magnitude, (3,3), 0)
        sal_sr = np.abs(np.fft.ifft2(np.fft.ifftshift(np.exp(spectral_residual + 1j*phase))))**2
        sal_sr = sal_sr / (np.max(sal_sr) + 1e-8)
        saliency_maps.append(sal_sr.astype(np.float32))
        
        # Custom gradient-based saliency
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
        gradient_sal = gradient_mag / (np.max(gradient_mag) + 1e-8)
        saliency_maps.append(gradient_sal.astype(np.float32))
        
        # Color saliency in LAB space
        lab = cv2.cvtColor(image_dict['enhanced'], cv2.COLOR_BGR2LAB)
        l_channel = lab[:,:,0].astype(np.float32) / 255.0
        a_channel = lab[:,:,1].astype(np.float32) / 255.0
        b_channel = lab[:,:,2].astype(np.float32) / 255.0
        
        color_sal = np.sqrt((a_channel - np.mean(a_channel))**2 + 
                           (b_channel - np.mean(b_channel))**2)
        color_sal = color_sal / (np.max(color_sal) + 1e-8)
        saliency_maps.append(color_sal)
        
        return saliency_maps
    
    def _attention_mechanism(self, feature_maps):
        """Novel attention mechanism for feature fusion"""
        if not feature_maps:
            return None
            
        # Stack all feature maps
        stacked = np.stack(feature_maps, axis=-1)
        
        # Compute attention weights using variance and entropy
        attention_weights = []
        for i in range(stacked.shape[-1]):
            fmap = stacked[:,:,i]
            
            # Variance-based attention
            var_weight = np.var(fmap)
            
            # Entropy-based attention
            hist, _ = np.histogram(fmap, bins=256, density=True)
            hist = hist[hist > 0]  # Remove zeros
            entropy_weight = -np.sum(hist * np.log2(hist))
            
            # Combined weight
            combined_weight = var_weight * entropy_weight
            attention_weights.append(combined_weight)
        
        # Normalize weights
        attention_weights = np.array(attention_weights)
        attention_weights = attention_weights / np.sum(attention_weights)
        
        # Apply attention weights
        fused_map = np.zeros_like(feature_maps[0])
        for i, weight in enumerate(attention_weights):
            fused_map += weight * feature_maps[i]
        
        return fused_map, attention_weights
    
    def _traditional_contour(self, image_dict, padding=20):
        """Enhanced traditional contour method"""
        gray = image_dict['gray']
        
        # Multi-threshold approach
        thresholds = []
        for method in [cv2.THRESH_BINARY + cv2.THRESH_OTSU, 
                      cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU]:
            _, thresh = cv2.threshold(gray, 0, 255, method)
            thresholds.append(thresh)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        processed_thresholds = []
        for thresh in thresholds:
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
            processed_thresholds.append(cleaned)
        
        # Find best contour from all thresholds
        all_contours = []
        for thresh in processed_thresholds:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            all_contours.extend(contours)
        
        if not all_contours:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        # Select best contour based on area and compactness
        best_contour = max(all_contours, key=lambda c: cv2.contourArea(c))
        
        return self._get_bbox_from_contour(best_contour, image_dict['original'], padding)
    
    def _enhanced_saliency(self, image_dict, padding=20):
        """Enhanced saliency-based cropping"""
        saliency_maps = self._compute_multi_scale_saliency(image_dict)
        
        if not saliency_maps:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        # Fuse saliency maps using attention mechanism
        result = self._attention_mechanism(saliency_maps)
        if result is None:
            return self._get_full_image_bbox(image_dict['original'], padding)
        fused_saliency, _ = result
        
        # Convert to uint8 and threshold
        if fused_saliency is not None:
            sal_uint8 = (fused_saliency * 255).astype(np.uint8)
        else:
            return self._get_full_image_bbox(image_dict['original'], padding)
        _, thresh = cv2.threshold(sal_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        largest_contour = max(contours, key=cv2.contourArea)
        return self._get_bbox_from_contour(largest_contour, image_dict['original'], padding)
    
    def _attention_guided_crop(self, image_dict, padding=20):
        """Novel attention-guided cropping"""
        # Extract multiple feature maps
        gray = image_dict['gray']
        
        # Multi-scale gradient features
        gradients = []
        for sigma in [1, 2, 4]:
            blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
            grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2)
            gradients.append(grad_mag / np.max(grad_mag))
        
        # Texture features using LBP
        lbp = feature.local_binary_pattern(gray, P=24, R=3, method='uniform')
        texture_feature = lbp / np.max(lbp)
        
        # Color distinctiveness in HSV
        hsv = image_dict['hsv']
        h_channel = hsv[:,:,0].astype(np.float32) / 180.0
        s_channel = hsv[:,:,1].astype(np.float32) / 255.0
        
        # Combine all features
        all_features = gradients + [texture_feature, s_channel]
        
        # Apply attention mechanism
        result = self._attention_mechanism(all_features)
        if result is None:
            return self._get_full_image_bbox(image_dict['original'], padding)
        attention_map, weights = result
        
        # Threshold and find contours
        if attention_map is not None:
            att_uint8 = (attention_map * 255).astype(np.uint8)
        else:
            return self._get_full_image_bbox(image_dict['original'], padding)
        _, thresh = cv2.threshold(att_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological refinement
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        refined = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        best_contour = max(contours, key=cv2.contourArea)
        return self._get_bbox_from_contour(best_contour, image_dict['original'], padding)
    
    def _adaptive_clustering_crop(self, image_dict, padding=20):
        """Adaptive clustering-based cropping"""
        image = image_dict['enhanced']
        h, w, c = image.shape
        
        # Reshape for clustering
        data = image.reshape((-1, c))
        
        # Determine optimal number of clusters using elbow method
        max_k = min(8, len(np.unique(data.reshape(-1))))
        if max_k < 2:
            return self._get_full_image_bbox(image, padding)
        
        inertias = []
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
            kmeans.fit(data)
            inertias.append(kmeans.inertia_)
        
        # Find elbow point
        if len(inertias) > 1:
            diffs = np.diff(inertias)
            optimal_k = k_range[np.argmax(diffs)] if len(diffs) > 0 else k_range[0]
        else:
            optimal_k = k_range[0]
        
        # Apply optimal clustering
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
        labels = kmeans.fit_predict(data)
        labels = labels.reshape((h, w))
        
        # Find foreground cluster (largest non-boundary cluster)
        cluster_scores = []
        for i in range(optimal_k):
            mask = (labels == i).astype(np.uint8)
            
            # Penalize clusters that touch image boundaries
            boundary_penalty = (np.sum(mask[0, :]) + np.sum(mask[-1, :]) + 
                              np.sum(mask[:, 0]) + np.sum(mask[:, -1]))
            
            area = np.sum(mask)
            score = area - boundary_penalty * 2  # Penalty factor
            cluster_scores.append(score)
        
        fg_cluster = np.argmax(cluster_scores)
        fg_mask = (labels == fg_cluster).astype(np.uint8) * 255
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._get_full_image_bbox(image, padding)
        
        largest_contour = max(contours, key=cv2.contourArea)
        return self._get_bbox_from_contour(largest_contour, image, padding)
    
    def _multi_scale_gradient(self, image_dict, padding=20):
        """Multi-scale gradient-based cropping"""
        gray = image_dict['gray']
        
        # Multi-scale gradient computation
        scales = [1, 2, 4, 8]
        gradient_pyramids = []
        
        for scale in scales:
            # Gaussian blur at different scales
            if scale > 1:
                blurred = cv2.GaussianBlur(gray, (0, 0), scale/2)
            else:
                blurred = gray
            
            # Compute gradients
            grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            
            # Gradient magnitude and direction
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            direction = np.arctan2(grad_y, grad_x)
            
            # Normalize
            magnitude = magnitude / (np.max(magnitude) + 1e-8)
            gradient_pyramids.append(magnitude)
        
        # Fuse multi-scale gradients
        result = self._attention_mechanism(gradient_pyramids)
        if result is None:
            return self._get_full_image_bbox(image_dict['original'], padding)
        fused_gradient, _ = result
        
        # Edge-preserving smoothing
        if fused_gradient is not None:
            bilateral = cv2.bilateralFilter((fused_gradient * 255).astype(np.uint8), 9, 75, 75)
        else:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        # Threshold
        _, thresh = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        # Select best contour based on area and shape
        best_contour = self._select_best_contour(contours)
        return self._get_bbox_from_contour(best_contour, image_dict['original'], padding)
    
    def _perceptual_crop(self, image_dict, padding=20):
        """Perceptual importance-based cropping"""
        image = image_dict['enhanced']
        gray = image_dict['gray']
        
        # Rule of thirds intersection points
        h, w = gray.shape
        thirds_x = [w//3, 2*w//3]
        thirds_y = [h//3, 2*h//3]
        
        # Compute perceptual features
        features = []
        
        # 1. Local contrast
        local_contrast = filters.rank.enhance_contrast(gray, morphology.disk(5))
        features.append(local_contrast / 255.0)
        
        # 2. Edge density
        edges = feature.canny(gray, sigma=1)
        edge_density = ndi.uniform_filter(edges.astype(float), size=15)
        features.append(edge_density)
        
        # 3. Color saturation
        hsv = image_dict['hsv']
        saturation = hsv[:,:,1].astype(float) / 255.0
        features.append(saturation)
        
        # 4. Distance from rule of thirds points
        y_coords, x_coords = np.ogrid[:h, :w]
        distance_map = np.ones((h, w))
        
        for tx in thirds_x:
            for ty in thirds_y:
                dist = np.sqrt((x_coords - tx)**2 + (y_coords - ty)**2)
                distance_map = np.minimum(distance_map, dist / np.max(dist))
        
        # Invert distance (closer to thirds points = higher importance)
        importance_map = 1 - distance_map
        features.append(importance_map)
        
        # Fuse all perceptual features
        result = self._attention_mechanism(features)
        if result is None:
            return self._get_full_image_bbox(image, padding)
        perceptual_map, _ = result
        
        # Threshold and find contours
        if perceptual_map is not None:
            perc_uint8 = (perceptual_map * 255).astype(np.uint8)
        else:
            return self._get_full_image_bbox(image, padding)
        _, thresh = cv2.threshold(perc_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return self._get_full_image_bbox(image, padding)
        
        best_contour = self._select_best_contour(contours)
        return self._get_bbox_from_contour(best_contour, image, padding)
    
    def _hybrid_fusion_crop(self, image_dict, padding=20):
        """Novel hybrid fusion of all methods"""
        # Get results from multiple methods
        methods_to_fuse = ['traditional_contour', 'enhanced_saliency', 
                          'attention_guided', 'adaptive_clustering']
        
        bboxes = []
        confidences = []
        
        for method_name in methods_to_fuse:
            try:
                bbox = self.methods[method_name](image_dict, padding)
                if bbox is not None:
                    bboxes.append(bbox)
                    # Simple confidence based on bbox area ratio
                    h, w = image_dict['original'].shape[:2]
                    area_ratio = (bbox[2] * bbox[3]) / (h * w)
                    confidence = 1.0 - abs(0.6 - area_ratio)  # Prefer ~60% area coverage
                    confidences.append(max(0.1, confidence))
            except:
                continue
        
        if not bboxes:
            return self._get_full_image_bbox(image_dict['original'], padding)
        
        # Weighted fusion of bounding boxes
        if len(bboxes) == 1:
            return bboxes[0]
        
        # Normalize confidences
        confidences = np.array(confidences)
        confidences = confidences / np.sum(confidences)
        
        # Weighted average of bbox coordinates
        weighted_bbox = np.zeros(4)
        for bbox, conf in zip(bboxes, confidences):
            weighted_bbox += conf * np.array(bbox)
        
        # Ensure integer coordinates and valid bounds
        x, y, w, h = weighted_bbox.astype(int)
        img_h, img_w = image_dict['original'].shape[:2]
        
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        
        return (x, y, w, h)
    
    def _select_best_contour(self, contours):
        """Select best contour based on multiple criteria"""
        if len(contours) == 1:
            return contours[0]
        
        scores = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Compactness (4π * area / perimeter²)
            compactness = (4 * np.pi * area) / (perimeter**2 + 1e-8)
            
            # Aspect ratio
            _, _, w, h = cv2.boundingRect(contour)
            aspect_ratio = min(w/h, h/w) if h > 0 else 0
            
            # Combined score
            score = area * compactness * aspect_ratio
            scores.append(score)
        
        best_idx = np.argmax(scores)
        return contours[best_idx]
    
    def _get_bbox_from_contour(self, contour, image, padding):
        """Get bounding box from contour with padding"""
        x, y, w, h = cv2.boundingRect(contour)
        img_h, img_w = image.shape[:2]
        
        # Add padding
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img_w - x, w + 2 * padding)
        h = min(img_h - y, h + 2 * padding)
        
        return (x, y, w, h)
    
    def _get_full_image_bbox(self, image, padding):
        """Return full image bbox as fallback"""
        h, w = image.shape[:2]
        return (0, 0, w, h)
    
    def compute_crop_metrics(self, original_image, cropped_image, bbox):
        """Comprehensive metrics for content-aware crop quality assessment"""
        metrics = {}
        
        # Basic metrics
        orig_h, orig_w = original_image.shape[:2]
        crop_h, crop_w = cropped_image.shape[:2]
        
        metrics['area_ratio'] = (crop_w * crop_h) / (orig_w * orig_h)
        metrics['aspect_ratio'] = crop_w / crop_h
        metrics['compression_ratio'] = (orig_w * orig_h) / (crop_w * crop_h)
        
        # Content preservation metrics
        orig_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        crop_gray = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)
        
        # Edge preservation - important for content-aware cropping
        orig_edges = cv2.Canny(orig_gray, 50, 150)
        crop_edges = cv2.Canny(crop_gray, 50, 150)
        
        metrics['edge_density_original'] = np.sum(orig_edges > 0) / orig_edges.size
        metrics['edge_density_cropped'] = np.sum(crop_edges > 0) / crop_edges.size
        metrics['edge_preservation_ratio'] = metrics['edge_density_cropped'] / (metrics['edge_density_original'] + 1e-8)
        
        # Color distribution metrics
        orig_hist = cv2.calcHist([original_image], [0,1,2], None, [50,50,50], [0,256,0,256,0,256])
        crop_hist = cv2.calcHist([cropped_image], [0,1,2], None, [50,50,50], [0,256,0,256,0,256])
        
        # Normalize histograms
        orig_hist = orig_hist / np.sum(orig_hist)
        crop_hist = crop_hist / np.sum(crop_hist)
        
        # Histogram correlation
        metrics['color_distribution_similarity'] = cv2.compareHist(orig_hist, crop_hist, cv2.HISTCMP_CORREL)
        
        # Saliency preservation (custom implementation)
        def compute_saliency_simple(img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            f = np.fft.fft2(g)
            fs = np.fft.fftshift(f)
            mag = np.abs(fs)
            ph = np.angle(fs)
            lm = np.log(mag + 1e-8)
            sr = lm - cv2.GaussianBlur(lm, (3,3), 0)
            s = np.abs(np.fft.ifft2(np.fft.ifftshift(np.exp(sr + 1j*ph))))**2
            return s / (np.max(s) + 1e-8)
        
        sal_orig = compute_saliency_simple(original_image)
        sal_crop = compute_saliency_simple(cropped_image)
        
        sal_orig_mean = np.mean(sal_orig)
        sal_crop_mean = np.mean(sal_crop)
        metrics['saliency_enhancement'] = sal_crop_mean / (sal_orig_mean + 1e-8)
        
        # Content-aware cropping specific metrics
        x, y, w, h = bbox
        
        # Border content ratio - how much of the border contains important content
        # For content-aware cropping, we want to minimize content in the border areas
        border_content_ratio = self._calculate_border_content_ratio(original_image, x, y, w, h)
        metrics['border_content_ratio'] = border_content_ratio
        
        # Rule of thirds compliance
        center_x, center_y = x + w//2, y + h//2
        
        # Distance to nearest rule of thirds intersection
        thirds_points = [(orig_w//3, orig_h//3), (2*orig_w//3, orig_h//3),
                        (orig_w//3, 2*orig_h//3), (2*orig_w//3, 2*orig_h//3)]
        
        distances = [np.sqrt((center_x - px)**2 + (center_y - py)**2) for px, py in thirds_points]
        min_distance = min(distances)
        max_possible_distance = np.sqrt(orig_w**2 + orig_h**2)
        
        metrics['rule_of_thirds_score'] = 1 - (min_distance / max_possible_distance)
        
        # Content concentration score - how well the crop focuses on important content
        content_concentration = self._calculate_content_concentration(original_image, x, y, w, h)
        metrics['content_concentration'] = content_concentration
        
        # Unwanted space removal score - higher score means more unwanted space was removed
        unwanted_space_score = 1 - border_content_ratio  # Inverse relationship
        metrics['unwanted_space_removal'] = unwanted_space_score
        
        # Overall quality score (weighted combination for content-aware cropping)
        weights = {
            'area_ratio': 0.15,  # Don't want too much cropping
            'edge_preservation_ratio': 0.2,  # Preserve important edges
            'color_distribution_similarity': 0.15,  # Maintain color consistency
            'saliency_enhancement': 0.2,  # Maintain visual focus
            'rule_of_thirds_score': 0.1,  # Composition
            'content_concentration': 0.15,  # Focus on content
            'unwanted_space_removal': 0.05  # Remove unwanted space
        }
        
        quality_score = 0
        for metric, weight in weights.items():
            if metric in metrics:
                # Normalize metrics to [0,1] range
                if metric == 'area_ratio':
                    # Optimal ~60-80% area (not too much, not too little cropping)
                    normalized = 1 - abs(0.7 - metrics[metric])
                elif metric == 'edge_preservation_ratio':
                    normalized = min(1, max(0, metrics[metric]))  # Higher is better
                elif metric == 'saliency_enhancement':
                    normalized = min(1, max(0, metrics[metric]))  # Higher is better
                elif metric == 'content_concentration' or metric == 'unwanted_space_removal':
                    normalized = max(0, metrics[metric])  # Higher is better
                else:
                    normalized = max(0, metrics[metric])  # Already normalized
                
                quality_score += weight * normalized
        
        metrics['overall_quality_score'] = quality_score
        
        return metrics

    def _calculate_border_content_ratio(self, original_image, x, y, w, h):
        """Calculate how much content is in the border areas that were cropped out"""
        orig_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # Calculate edges in the original image
        orig_edges = cv2.Canny(orig_gray, 50, 150)
        
        # Define the border region (areas outside the crop)
        total_border_pixels = 0
        border_content_pixels = 0
        
        # Top border
        top_border = orig_edges[0:y, :]
        total_border_pixels += top_border.size
        border_content_pixels += np.sum(top_border > 0)
        
        # Bottom border
        bottom_border = orig_edges[y+h:, :]
        total_border_pixels += bottom_border.size
        border_content_pixels += np.sum(bottom_border > 0)
        
        # Left border (excluding areas already counted in top/bottom)
        left_border = orig_edges[y:y+h, 0:x]
        total_border_pixels += left_border.size
        border_content_pixels += np.sum(left_border > 0)
        
        # Right border (excluding areas already counted in top/bottom)
        right_border = orig_edges[y:y+h, x+w:]
        total_border_pixels += right_border.size
        border_content_pixels += np.sum(right_border > 0)
        
        if total_border_pixels > 0:
            border_content_ratio = border_content_pixels / total_border_pixels
        else:
            border_content_ratio = 0
            
        # Lower ratio is better (less content in borders that were removed)
        return border_content_ratio

    def _calculate_content_concentration(self, original_image, x, y, w, h):
        """Calculate how concentrated the important content is in the cropped region"""
        orig_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # Calculate saliency for the entire image
        def compute_saliency_simple(img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            f = np.fft.fft2(g)
            fs = np.fft.fftshift(f)
            mag = np.abs(fs)
            ph = np.angle(fs)
            lm = np.log(mag + 1e-8)
            sr = lm - cv2.GaussianBlur(lm, (3,3), 0)
            s = np.abs(np.fft.ifft2(np.fft.ifftshift(np.exp(sr + 1j*ph))))**2
            return s / (np.max(s) + 1e-8)
        
        saliency_map = compute_saliency_simple(original_image)
        
        # Calculate average saliency in the cropped region vs the whole image
        crop_saliency = saliency_map[y:y+h, x:x+w]
        avg_crop_saliency = np.mean(crop_saliency)
        avg_orig_saliency = np.mean(saliency_map)
        
        # Higher concentration means more important content is in the crop
        if avg_orig_saliency > 0:
            concentration_ratio = avg_crop_saliency / avg_orig_saliency
            # Normalize to [0,1] range where higher is better
            return min(1.0, concentration_ratio)
        else:
            return 0.0
    
    def evaluate_all_methods(self, image_path, padding=20):
        """Evaluate all methods with comprehensive metrics"""
        # Load and preprocess image
        start_time = time.time()
        image_dict = self.load_and_preprocess(image_path)
        original = image_dict['original']
        
        results = {}
        all_metrics = {}
        
        print("Evaluating all cropping methods...")
        
        for method_name, method_func in self.methods.items():
            try:
                print(f"Processing: {method_name}")
                
                # Get crop bbox
                bbox = method_func(image_dict, padding)
                if bbox is None:
                    continue
                
                x, y, w, h = bbox
                
                # Extract cropped image
                cropped = original[y:y+h, x:x+w]
                
                # Compute metrics
                metrics = self.compute_crop_metrics(original, cropped, bbox)
                
                results[method_name] = {
                    'bbox': bbox,
                    'cropped_image': cropped,
                    'metrics': metrics
                }
                
                all_metrics[method_name] = metrics
                
            except Exception as e:
                print(f"Error with {method_name}: {e}")
                continue
        
        # Store results for analysis
        self.metrics_history.append({
            'image_path': image_path,
            'results': all_metrics
        })
        
        try:
             log_stage_time("Image Cropping", time.time() - start_time, details=f"Methods: {len(results)}")
        except: pass

        return results, all_metrics
    
    def plot_comprehensive_metrics(self, all_metrics):
        """Plot comprehensive metrics comparison - display only 3 key metrics in single plot"""
        if not all_metrics:
            print("No metrics to plot")
            return
        
        # Prepare data for plotting
        methods = list(all_metrics.keys())
        
        # Select only 3 most important metrics for display
        key_metrics = ['overall_quality_score', 'edge_preservation_ratio', 'content_concentration']
        
        # Create single plot with 3 key metrics
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Plot the 3 key metrics
        colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, len(methods)))
        
        for i, metric in enumerate(key_metrics):
            if i < len(axes):
                values = [all_metrics[method][metric] for method in methods]
                
                bars = axes[i].bar(methods, values, alpha=0.7, color=colors)
                axes[i].set_title(f'{metric.replace("_", " ").title()}', fontsize=12, fontweight='bold')
                axes[i].set_ylabel('Score')
                axes[i].tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{value:.3f}', ha='center', va='bottom', fontsize=8)
                
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Radar chart showing 3 key metrics
        self._plot_radar_chart_3_metrics(all_metrics)
        
        # Correlation heatmap for key metrics
        self._plot_correlation_heatmap_3_metrics(all_metrics)
    
    def _plot_radar_chart_3_metrics(self, all_metrics):
        """Create radar chart for method comparison with 3 key metrics"""
        methods = list(all_metrics.keys())
        
        # Select 3 key metrics for radar chart
        key_metrics = ['overall_quality_score', 'edge_preservation_ratio', 'content_concentration']
        
        # Normalize all metrics to 0-1 range for radar chart
        normalized_data = {}
        for method in methods:
            normalized_data[method] = []
            for metric in key_metrics:
                value = all_metrics[method][metric]
                # For our 3 key metrics, higher is generally better
                normalized = min(1, max(0, value))
                normalized_data[method].append(normalized)
        
        # Create radar chart
        angles = np.linspace(0, 2*np.pi, len(key_metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(12, 8), subplot_kw=dict(projection='polar'))
        
        colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, len(methods)))
        
        for i, (method, values) in enumerate(normalized_data.items()):
            values += values[:1]  # Complete the circle
            ax.plot(angles, values, 'o-', linewidth=2, label=method, color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', ' ').title() for m in key_metrics])
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
        ax.grid(True)
        
        plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        plt.title('Method Comparison - Radar Chart', size=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.show()
    
    def _plot_correlation_heatmap_3_metrics(self, all_metrics):
        """Plot correlation heatmap between 3 key metrics"""
        # Convert to DataFrame for easier analysis
        df_data = []
        for method, metrics in all_metrics.items():
            row = {'Method': method}
            # Only include the 3 key metrics
            key_metrics = ['overall_quality_score', 'edge_preservation_ratio', 'content_concentration']
            for metric in key_metrics:
                if metric in metrics:
                    row[metric] = metrics[metric]
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        
        # Select numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            correlation_matrix = df[numeric_cols].corr()
        else:
            print("No numeric columns available for correlation.")
            return
        
        # Plot heatmap
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Key Metrics Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def generate_research_report(self, image_path, save_path=None):
        """Generate comprehensive research report"""
        results, all_metrics = self.evaluate_all_methods(image_path)
        
        if not all_metrics:
            print("No results to generate report")
            return
        
        # Generate report
        report = []
        report.append("="*80)
        report.append("NOVEL HYBRID AUTO-CROPPING RESEARCH REPORT")
        report.append("="*80)
        report.append(f"\nImage: {image_path}")
        report.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Method Rankings
        report.append("\n" + "="*50)
        report.append("METHOD RANKINGS BY OVERALL QUALITY SCORE")
        report.append("="*50)
        
        # Sort methods by overall quality score
        method_scores = [(method, metrics['overall_quality_score']) 
                        for method, metrics in all_metrics.items()]
        method_scores.sort(key=lambda x: x[1], reverse=True)
        
        for i, (method, score) in enumerate(method_scores, 1):
            report.append(f"{i:2d}. {method:25s} Score: {score:.4f}")
        
        # Detailed Analysis
        report.append("\n" + "="*50)
        report.append("DETAILED METRIC ANALYSIS")
        report.append("="*50)
        
        for method, metrics in all_metrics.items():
            report.append(f"\n{method.upper()}")
            report.append("-" * len(method))
            
            for metric_name, value in metrics.items():
                report.append(f"  {metric_name:30s}: {value:.4f}")
        
        # Best Performance Categories
        report.append("\n" + "="*50)
        report.append("BEST PERFORMANCE BY CATEGORY")
        report.append("="*50)
        
        metric_winners = {}
        for metric in next(iter(all_metrics.values())).keys():
            best_method = max(all_metrics.keys(), key=lambda m: all_metrics[m][metric])
            best_score = all_metrics[best_method][metric]
            metric_winners[metric] = (best_method, best_score)
        
        for metric, (best_method, score) in metric_winners.items():
            report.append(f"{metric:30s}: {best_method:20s} ({score:.4f})")
        
        # Research Insights
        report.append("\n" + "="*50)
        report.append("RESEARCH INSIGHTS AND NOVEL CONTRIBUTIONS")
        report.append("="*50)
        
        insights = [
            "1. MULTI-SCALE ATTENTION FUSION:",
            "   - Novel attention mechanism weights features based on variance and entropy",
            "   - Combines saliency, gradient, texture, and color information adaptively",
            "",
            "2. HYBRID BBOX FUSION:",
            "   - Weighted combination of multiple detection methods",
            "   - Confidence-based weighting using area ratio optimality",
            "",
            "3. PERCEPTUAL QUALITY METRICS:",
            "   - Rule of thirds compliance scoring",
            "   - Saliency enhancement measurement",
            "   - Edge preservation ratio analysis",
            "",
            "4. ADAPTIVE CLUSTERING APPROACH:",
            "   - Automatic optimal cluster number detection using elbow method",
            "   - Boundary penalty for foreground cluster selection",
            "",
            "5. CONTENT-AWARE BOUNDARY REFINEMENT:",
            "   - Multi-scale gradient pyramid processing",
            "   - Bilateral filtering for edge-preserving smoothing"
        ]
        
        report.extend(insights)
        
        # Save report
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Research report saved to: {save_path}")
        
        print("\n" + report_text)
        
        # Plot metrics
        self.plot_comprehensive_metrics(all_metrics)
        
        return report_text, results
    
    def visualize_cropping_results(self, results, output_dir="novel_cropping_results"):
        """Visualize cropping results in a single plot - save the final plot and display results"""
        if not results:
            print("No results to visualize")
            return
        
        # Calculate grid dimensions for subplots
        n_methods = len(results)
        if n_methods <= 2:
            cols, rows = n_methods, 1
        elif n_methods <= 4:
            cols, rows = 2, 2
        elif n_methods <= 6:
            cols, rows = 3, 2
        else:
            cols, rows = 4, 2  # Adjust as needed for more methods
            
        # Create a single figure with subplots for all methods
        fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*5))
        if n_methods == 1:
            axes = [axes]
        elif n_methods > 1:
            axes = axes.flatten() if n_methods > 1 else [axes]
        
        # Track best method
        best_method = None
        best_score = -1
        
        for idx, (method_name, result_data) in enumerate(results.items()):
            cropped_image = result_data['cropped_image']
            metrics = result_data['metrics']
            quality_score = metrics["overall_quality_score"]
            
            # Update best method if current is better
            if quality_score > best_score:
                best_score = quality_score
                best_method = method_name
            
            # Convert BGR to RGB for matplotlib
            image_rgb = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
            
            # Display image in subplot
            axes[idx].imshow(image_rgb)
            axes[idx].set_title(f'{method_name.replace("_", " ").title()}',
                               fontsize=10, fontweight='bold')
            axes[idx].axis('off')
            
            # Add quality indicator border
            if quality_score > 0.8:
                border_color = 'green'
            elif quality_score > 0.6:
                border_color = 'orange'
            else:
                border_color = 'red'
                
            for spine in axes[idx].spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
                spine.set_visible(True)
        
        # Hide unused subplots
        for idx in range(len(results), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        # Save the final comparison plot
        os.makedirs(output_dir, exist_ok=True)
        plot_filename = os.path.join(output_dir, "final_comparison_plot.png")
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"\n💾 Final comparison plot saved as: {plot_filename}")
        
        plt.show()
        
        # Print the best method
        # Check if best_method is not None before accessing its attributes
        if best_method is not None:
            print(f"\n🏆 BEST METHOD: {best_method.replace('_', ' ').title()}")
            print(f"   Quality Score: {best_score:.4f}")
            
            # Print ranking of all methods
            print(f"\n📊 ALL METHODS RANKED BY QUALITY SCORE:")
            sorted_results = sorted(results.items(), 
                                  key=lambda x: x[1]['metrics']['overall_quality_score'], 
                                  reverse=True)
            for i, (method_name, result_data) in enumerate(sorted_results, 1):
                score = result_data['metrics']['overall_quality_score']
                print(f"   {i}. {method_name.replace('_', ' ').title()}: {score:.4f}")
            
            # Provide conclusion about content-aware cropping
            print(f"\n🔍 CONCLUSION:")
            print(f"   Based on the results, '{best_method.replace('_', ' ').title()}' achieved the highest quality score.")
            print(f"   However, for content-aware cropping, the 'Hybrid Fusion' method may provide better results")
            print(f"   as it combines multiple techniques to preserve important content areas.")
            
            # Identify the Hybrid Fusion method specifically
            if 'hybrid_fusion' in results:
                hf_metrics = results['hybrid_fusion']['metrics']
                hf_score = hf_metrics['overall_quality_score']
                print(f"   Hybrid Fusion Score: {hf_score:.4f}")
                if hf_score < best_score:
                    print(f"   Although Hybrid Fusion didn't achieve the highest score, it may offer better content preservation.")
                else:
                    print(f"   Hybrid Fusion achieved the best score, confirming its effectiveness for content-aware cropping.")
        else:
            print("\n❌ No valid methods produced results.")

def main():
    """Demonstration of the novel hybrid cropping system"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Novel Hybrid Auto-Cropping System")
    parser.add_argument('image_path', nargs='?', default=r"D:\Animals dataset\IMAGE\tiger_images\tiger_images_0003.jpg",
                        help="Path to input image")
    parser.add_argument('--output', '-o', default="novel_cropping_results",
                        help="Output directory")
    
    args = parser.parse_args()
    
    cropper = NovelHybridCropper()
    image_path = args.image_path
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        print("\nPlease provide a valid image path:")
        print("python 4-NovelHybridCropper.py <path_to_image>")
        return
    
    try:
        print(f"Starting Novel Hybrid Auto-Cropping Analysis on: {os.path.basename(image_path)}")
        print("="*60)
        
        # Generate comprehensive research report
        report, results = cropper.generate_research_report(
            image_path, 
            save_path=None  # Don't save report file
        )
        
        # Visualize results in single plot (no saving to folders)
        cropper.visualize_cropping_results(results)
        
        print(f"\n✅ Analysis complete! Displayed all methods in a single plot.")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()