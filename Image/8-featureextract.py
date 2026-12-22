
import cv2
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from pathlib import Path
from skimage import feature, filters
import warnings
import os
import sys
import time
try:
    from pipeline_logger import log_stage_time
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time

warnings.filterwarnings('ignore')

class EnhancedAnimalFeatureExtractor:
    def __init__(self, output_csv='enhanced_animal_features.csv'):
        self.output_csv = output_csv
        self.scaler = StandardScaler()
        self.feature_selector = SelectKBest(mutual_info_classif, k=100)
        
        # Load pre-trained ResNet for deep features
        # Use newer weights API or fallback
        try:
            weights = ResNet50_Weights.DEFAULT
            self.resnet = resnet50(weights=weights)
        except:
            self.resnet = resnet50(pretrained=True)
            
        self.resnet.eval()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.feature_names = []
        
    def extract_color_features(self, img):
        """Extract comprehensive color features"""
        features = {}
        
        # RGB statistics
        for i, color in enumerate(['red', 'green', 'blue']):
            features[f'{color}_mean'] = np.mean(img[:,:,i])
            features[f'{color}_std'] = np.std(img[:,:,i])
            features[f'{color}_skewness'] = self._skewness(img[:,:,i])
            features[f'{color}_kurtosis'] = self._kurtosis(img[:,:,i])
        
        # HSV color space
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for i, component in enumerate(['hue', 'saturation', 'value']):
            features[f'hsv_{component}_mean'] = np.mean(hsv[:,:,i])
            features[f'hsv_{component}_std'] = np.std(hsv[:,:,i])
        
        # LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for i, component in enumerate(['l', 'a', 'b']):
            features[f'lab_{component}_mean'] = np.mean(lab[:,:,i])
            features[f'lab_{component}_std'] = np.std(lab[:,:,i])
        
        # Color dominance (histogram peaks)
        hist_r = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
        hist_b = cv2.calcHist([img], [2], None, [256], [0, 256])
        
        features['red_dominant_bin'] = np.argmax(hist_r)
        features['green_dominant_bin'] = np.argmax(hist_g)
        features['blue_dominant_bin'] = np.argmax(hist_b)
        
        # Color diversity (entropy)
        features['color_entropy'] = self._calculate_entropy(img)
        
        return features
    
    def extract_texture_features(self, img):
        """Extract comprehensive texture features"""
        features = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Local Binary Pattern
        lbp = feature.local_binary_pattern(gray, P=8, R=1, method='uniform')
        features['lbp_mean'] = np.mean(lbp)
        features['lbp_std'] = np.std(lbp)
        features['lbp_uniformity'] = len(np.unique(lbp)) / (gray.shape[0] * gray.shape[1])
        
        # Gray-Level Co-occurrence Matrix features
        try:
            glcm = feature.graycomatrix(gray.astype(np.uint8), [1], [0, 45, 90, 135])
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                features[f'glcm_{prop}'] = feature.graycoprops(glcm, prop).mean()
        except:
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                features[f'glcm_{prop}'] = 0
        
        # Gabor filter responses
        for angle in [0, 45, 90, 135]:
            gabor_real, _ = filters.gabor(gray, frequency=0.6, theta=np.radians(angle))
            features[f'gabor_{angle}_mean'] = np.mean(gabor_real)
            features[f'gabor_{angle}_std'] = np.std(gabor_real)
        
        # Edge features
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        features['edge_density'] = np.sum(gradient_magnitude > np.mean(gradient_magnitude)) / gray.size
        features['edge_strength_mean'] = np.mean(gradient_magnitude)
        features['edge_strength_std'] = np.std(gradient_magnitude)
        
        # Haralick texture features - simplified
        features['texture_roughness'] = np.std(gray)
        features['texture_smoothness'] = 1 - (1 / (1 + np.var(gray)))
        
        return features
    
    def extract_shape_features(self, img):
        """Extract comprehensive shape and geometric features"""
        features = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Find contours
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Largest contour analysis
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Basic shape metrics
            features['area'] = area
            features['perimeter'] = perimeter
            features['compactness'] = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            features['circularity'] = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            
            # Bounding rectangle features
            x, y, w, h = cv2.boundingRect(largest_contour)
            features['bbox_aspect_ratio'] = w / h if h > 0 else 1
            features['bbox_extent'] = area / (w * h) if (w * h) > 0 else 0
            features['bbox_width'] = w
            features['bbox_height'] = h
            
            # Ellipse fitting
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                features['ellipse_major_axis'] = max(ellipse[1])
                features['ellipse_minor_axis'] = min(ellipse[1])
                features['ellipse_eccentricity'] = np.sqrt(1 - (features['ellipse_minor_axis']**2 / features['ellipse_major_axis']**2)) if features['ellipse_major_axis'] > 0 else 0
                features['ellipse_angle'] = ellipse[2]
            else:
                features.update({'ellipse_major_axis': 0, 'ellipse_minor_axis': 0, 'ellipse_eccentricity': 0, 'ellipse_angle': 0})
            
            # Convex hull features
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            features['convexity'] = area / hull_area if hull_area > 0 else 0
            features['solidity'] = area / hull_area if hull_area > 0 else 0
            
            # Moments and hu moments
            moments = cv2.moments(largest_contour)
            hu_moments = cv2.HuMoments(moments).flatten()
            for i, hu in enumerate(hu_moments):
                features[f'hu_moment_{i+1}'] = -np.sign(hu) * np.log10(abs(hu)) if hu != 0 else 0
        else:
            # Default values
            shape_defaults = ['area', 'perimeter', 'compactness', 'circularity', 'bbox_aspect_ratio', 
                            'bbox_extent', 'bbox_width', 'bbox_height', 'ellipse_major_axis', 
                            'ellipse_minor_axis', 'ellipse_eccentricity', 'ellipse_angle', 
                            'convexity', 'solidity'] + [f'hu_moment_{i+1}' for i in range(7)]
            for feature_name in shape_defaults:
                features[feature_name] = 0
        
        return features
    
    def extract_deep_features(self, img):
        """Extract deep CNN features"""
        features = {}
        img_tensor = self.transform(img).unsqueeze(0)
        
        with torch.no_grad():
            deep_features = self.resnet.avgpool(self.resnet.layer4(
                self.resnet.layer3(self.resnet.layer2(self.resnet.layer1(
                    self.resnet.maxpool(self.resnet.relu(self.resnet.bn1(self.resnet.conv1(img_tensor))))
                )))
            )).flatten().numpy()
            
            for i in range(min(128, len(deep_features))):
                features[f'deep_cnn_feature_{i+1}'] = deep_features[i]
        
        return features
    
    def extract_animal_specific_features(self, img):
        """Extract novel animal-specific features with detailed naming"""
        features = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape
        
        # Initialize regions
        face_region = gray[:h//2, w//4:3*w//4]
        top_region = gray[:h//4, :]
        ear_region = gray[h//6:h//2, :]
        snout_region = gray[2*h//3:, w//3:2*w//3]
        leg_region = gray[3*h//4:, :]
        neck_region = gray[h//4:h//2, w//4:3*w//4]
        
        contours, _ = cv2.findContours(cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)[1], 
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        ear_contours = []
        if ear_region.size > 0:
             ear_contours, _ = cv2.findContours(cv2.threshold(ear_region, 100, 255, cv2.THRESH_BINARY)[1],cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        horn_contours = []
        if top_region.size > 0:
             horn_contours, _ = cv2.findContours(cv2.threshold(top_region, 150, 255, cv2.THRESH_BINARY)[1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        leg_contours = []
        if leg_region.size > 0:
             leg_contours, _ = cv2.findContours(cv2.threshold(leg_region, 80, 255, cv2.THRESH_BINARY)[1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Feature calls
        features['fur_direction_score'] = self._analyze_fur_direction(gray)
        features['fur_coarseness'] = self._measure_fur_coarseness(gray)
        features['hair_length_estimate'] = self._estimate_hair_length(gray)
        
        features['horn_symmetry'] = self._measure_horn_symmetry(top_region)
        features['horn_curvature'] = self._analyze_horn_curvature(horn_contours)
        features['antler_branching'] = self._measure_antler_branching(horn_contours)
        
        features['ear_pointedness'] = self._measure_ear_pointedness(ear_contours)
        features['ear_orientation'] = self._analyze_ear_orientation(ear_contours)
        
        features['leg_thickness'] = self._measure_leg_thickness(leg_contours)
        features['hoof_vs_paw'] = self._detect_hoof_vs_paw(leg_region)
        features['stance_width'] = self._measure_stance_width(leg_contours, w)
        
        features['tail_length_est'] = self._estimate_tail_length(gray)
        features['tail_thickness'] = self._measure_tail_thickness(gray)
        features['tail_curvature'] = self._analyze_tail_curvature(gray)
        
        features['rosette_pattern'] = self._detect_rosettes(gray)
        features['camouflage_score'] = self._measure_camouflage_pattern(img)
        features['pattern_regularity'] = self._measure_pattern_regularity(gray)
        features['marking_contrast'] = self._analyze_marking_contrast(gray)
        features['stripe_likelihood'] = self._detect_stripes(gray)
        features['spot_likelihood'] = self._detect_spots(gray)
        
        features['shoulder_hump'] = self._detect_shoulder_hump(gray)
        features['mane_presence'] = self._detect_mane_presence(neck_region)
        features['body_bulk'] = self._estimate_body_bulk(gray)
        features['muscle_definition'] = self._analyze_muscle_definition(gray)
        features['body_roundness'] = self._measure_body_roundness(gray)
        features['dorsal_ridge'] = self._detect_dorsal_ridge(gray)
        
        features['tusks_presence'] = self._detect_tusks(gray)
        features['trunk_like_structure'] = self._detect_trunk_like_structure(gray)
        features['dewlap_size'] = self._detect_dewlap(gray)
        features['beard_chin_hair'] = self._detect_beard_chin_hair(gray)
        
        features['head_position'] = self._analyze_head_position(gray)
        features['alertness_pose'] = self._measure_alertness_pose(gray)
        features['grazing_position'] = self._detect_grazing_position(gray)
        
        features['vegetation_bg'] = self._analyze_background_vegetation(img)
        features['habitat_context'] = self._classify_habitat_context(img)
        features['shadow_patterns'] = self._analyze_shadow_patterns(gray)
        
        # Original features logic (keeping necessary parts to key match existing logic if needed)
        # Eye symmetry analysis
        if face_region.shape[1] > 0:
            left_eye = face_region[:h//4, :face_region.shape[1]//2]
            right_eye = face_region[:h//4, face_region.shape[1]//2:]
            if left_eye.size > 0 and right_eye.size > 0:
                features['facial_symmetry'] = np.corrcoef(left_eye.flatten(), np.fliplr(right_eye).flatten())[0,1]
            else:
                features['facial_symmetry'] = 0
        else:
            features['facial_symmetry'] = 0
            
        return features

    # ==========================================
    # Helper Methods (Migrated from 8-fe.py)
    # ==========================================
    
    def _analyze_fur_direction(self, gray):
        """Analyze dominant fur direction"""
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        angles = np.arctan2(grad_y, grad_x)
        angle_std = np.std(angles)
        return 1 / (1 + angle_std)

    def _measure_fur_coarseness(self, gray):
        high_pass = gray - cv2.GaussianBlur(gray, (15, 15), 0)
        return np.std(high_pass)

    def _estimate_hair_length(self, gray):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        return np.mean(np.abs(gray.astype(float) - opened.astype(float)))

    def _measure_horn_symmetry(self, top_region):
        if top_region.size == 0: return 0
        h, w = top_region.shape
        left_half = top_region[:, :w//2]
        right_half = np.fliplr(top_region[:, w//2:])
        
        if left_half.shape != right_half.shape:
             min_w = min(left_half.shape[1], right_half.shape[1])
             left_half = left_half[:, :min_w]
             right_half = right_half[:, :min_w]

        if left_half.size > 0 and right_half.size > 0:
            correlation = np.corrcoef(left_half.flatten(), right_half.flatten())[0, 1]
            return correlation if not np.isnan(correlation) else 0
        return 0

    def _analyze_horn_curvature(self, horn_contours):
        if not horn_contours: return 0
        curvatures = []
        for contour in horn_contours:
            if len(contour) > 10:
                points = contour.reshape(-1, 2)
                if len(points) > 5:
                    try:
                        angles = []
                        for i in range(1, len(points)-1):
                            v1 = points[i] - points[i-1]
                            v2 = points[i+1] - points[i]
                            # Avoid div by zero
                            norm1 = np.linalg.norm(v1)
                            norm2 = np.linalg.norm(v2)
                            if norm1 > 0 and norm2 > 0:
                                val = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1, 1)
                                angles.append(np.arccos(val))
                        if angles: curvatures.append(np.mean(angles))
                    except: pass
        return np.mean(curvatures) if curvatures else 0

    def _measure_antler_branching(self, horn_contours):
        if not horn_contours: return 0
        total_complexity = 0
        for contour in horn_contours:
            if cv2.contourArea(contour) > 100:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if area > 0:
                    total_complexity += (perimeter ** 2) / (4 * np.pi * area)
        return total_complexity

    def _measure_ear_pointedness(self, ear_contours):
        if not ear_contours: return 0
        pointedness_scores = []
        for contour in ear_contours:
            if len(contour) > 10:
                hull = cv2.convexHull(contour, returnPoints=False)
                if hull is not None and len(hull) > 3:
                     try:
                        defects = cv2.convexityDefects(contour, hull)
                        if defects is not None:
                            max_defect = 0
                            for i in range(defects.shape[0]):
                                s, e, f, d = defects[i, 0]
                                defect_depth = d / 256.0
                                max_defect = max(max_defect, defect_depth)
                            pointedness_scores.append(1 / (1 + max_defect))
                     except: pass
        return np.mean(pointedness_scores) if pointedness_scores else 0

    def _analyze_ear_orientation(self, ear_contours):
        if not ear_contours: return 0
        orientations = []
        for contour in ear_contours:
            if cv2.contourArea(contour) > 100 and len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                angle = ellipse[2]
                orientations.append(abs(np.sin(np.radians(angle))))
        return np.mean(orientations) if orientations else 0

    def _measure_leg_thickness(self, leg_contours):
        if not leg_contours: return 0
        thicknesses = []
        for contour in leg_contours:
            if cv2.contourArea(contour) > 100:
                x, y, w, h = cv2.boundingRect(contour)
                thicknesses.append(w if h > w else h)
        return np.mean(thicknesses) if thicknesses else 0

    def _detect_hoof_vs_paw(self, leg_region):
        if leg_region.size == 0: return 0
        bottom_section = leg_region[-leg_region.shape[0]//4:, :] if leg_region.shape[0] > 4 else leg_region
        darkness = 1 - (np.mean(bottom_section) / 255)
        _, binary = cv2.threshold(bottom_section, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            digit_count = len([c for c in contours if 20 < cv2.contourArea(c) < 200])
            hoof_score = 1 / (1 + digit_count)
            return hoof_score * darkness
        return darkness

    def _measure_stance_width(self, leg_contours, image_width):
        if not leg_contours: return 0
        x_positions = []
        for contour in leg_contours:
            if cv2.contourArea(contour) > 100:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    x_positions.append(int(M["m10"] / M["m00"]))
        if len(x_positions) >= 2 and image_width > 0:
            return (max(x_positions) - min(x_positions)) / image_width
        return 0

    def _estimate_tail_length(self, gray):
        h, w = gray.shape
        back_region = gray[:, 3*w//4:]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        tail_enhanced = cv2.morphologyEx(back_region, cv2.MORPH_CLOSE, kernel)
        return np.mean(np.abs(back_region.astype(float) - tail_enhanced.astype(float)))

    def _measure_tail_thickness(self, gray):
        h, w = gray.shape
        back_region = gray[:, 3*w//4:]
        if back_region.size == 0: return 0
        _, binary = cv2.threshold(back_region, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tail_thickness = 0
        for contour in contours:
            x, y, w_cont, h_cont = cv2.boundingRect(contour)
            if w_cont > 0 and h_cont / w_cont > 2:
                tail_thickness = max(tail_thickness, w_cont)
        return tail_thickness

    def _analyze_tail_curvature(self, gray):
        h, w = gray.shape
        back_region = gray[:, 2*w//3:]
        if back_region.size == 0: return 0
        edges = cv2.Canny(back_region, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=30, maxLineGap=10)
        if lines is not None:
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angles.append(np.arctan2(y2-y1, x2-x1))
            if len(angles) > 1: return np.var(angles)
        return 0

    def _detect_rosettes(self, gray):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return np.mean(cv2.subtract(closed, opened))

    def _measure_camouflage_pattern(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        color_variance = np.var(hsv[:,:,1])
        optimal_variance = 1000
        return 1 / (1 + abs(color_variance - optimal_variance) / optimal_variance)

    def _measure_pattern_regularity(self, gray):
        f_transform = np.fft.fft2(gray)
        power_spectrum = np.abs(f_transform) ** 2
        peak_strength = np.max(power_spectrum) / (np.mean(power_spectrum) + 1e-10)
        return np.log10(peak_strength) / 10

    def _analyze_marking_contrast(self, gray):
        edges = cv2.Canny(gray, 50, 150)
        edge_locations = np.where(edges > 0)
        contrast_values = []
        if len(edge_locations[0]) > 0:
            for i in range(min(100, len(edge_locations[0]))):
                y, x = edge_locations[0][i], edge_locations[1][i]
                y_min, y_max = max(0, y-2), min(gray.shape[0], y+3)
                x_min, x_max = max(0, x-2), min(gray.shape[1], x+3)
                neighborhood = gray[y_min:y_max, x_min:x_max]
                if neighborhood.size > 0:
                    contrast_values.append(np.max(neighborhood) - np.min(neighborhood))
        return np.mean(contrast_values) if contrast_values else 0

    def _detect_shoulder_hump(self, gray):
        h, w = gray.shape
        shoulder_region = gray[h//4:h//2, w//4:3*w//4]
        if shoulder_region.size == 0: return 0
        top_profile = np.min(shoulder_region, axis=0)
        if len(top_profile) > 10:
            smoothed = cv2.GaussianBlur(top_profile.reshape(1, -1), (5, 1), 0).flatten()
            center_idx = len(smoothed) // 2
            center_region = smoothed[center_idx-len(smoothed)//4:center_idx+len(smoothed)//4]
            if len(center_region) > 0:
                return abs(np.min(center_region) - np.mean(smoothed)) / 255
        return 0

    def _detect_mane_presence(self, neck_region):
        if neck_region.size == 0: return 0
        high_freq = neck_region - cv2.GaussianBlur(neck_region, (11, 11), 0)
        mane_texture = np.std(high_freq)
        left_half = neck_region[:, :neck_region.shape[1]//2]
        right_half = neck_region[:, neck_region.shape[1]//2:]
        if left_half.size == right_half.size:
             # Ensure shapes match exactly for subtraction, or just scalar asymmetry
             if left_half.shape == right_half.shape:
                 asymmetry = np.mean(np.abs(left_half.astype(float) - np.fliplr(right_half).astype(float)))
                 return (mane_texture + asymmetry) / 2
        return mane_texture

    def _estimate_body_bulk(self, gray):
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            bulk_ratio = area / (gray.shape[0] * gray.shape[1])
            fill_ratio = area / hull_area if hull_area > 0 else 0
            return (bulk_ratio + fill_ratio) / 2
        return 0

    def _analyze_muscle_definition(self, gray):
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        h, w = gray.shape
        body_gradients = gradient_magnitude[h//4:3*h//4, w//6:5*w//6]
        if body_gradients.size > 0:
            return np.std(body_gradients) / 255
        return 0

    def _measure_body_roundness(self, gray):
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                if ellipse[1][0] > 0:
                    return ellipse[1][1] / ellipse[1][0]
        return 0

    def _detect_tusks(self, gray):
        h, w = gray.shape
        mouth_region = gray[h//2:2*h//3, w//3:2*w//3]
        if mouth_region.size == 0: return 0
        _, bright_areas = cv2.threshold(mouth_region, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright_areas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tusk_count = 0
        for contour in contours:
            x, y, w_cont, h_cont = cv2.boundingRect(contour)
            aspect_ratio = h_cont / w_cont if w_cont > 0 else 0
            if aspect_ratio > 1.5 and cv2.contourArea(contour) > 50:
                tusk_count += 1
        return min(tusk_count / 2, 1)

    def _detect_trunk_like_structure(self, gray):
        h, w = gray.shape
        trunk_region = gray[h//2:, w//3:2*w//3]
        if trunk_region.size == 0: return 0
        _, binary = cv2.threshold(trunk_region, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        trunk_likelihood = 0
        for contour in contours:
            if cv2.contourArea(contour) > 500:
                x, y, w_cont, h_cont = cv2.boundingRect(contour)
                if w_cont > 0 and h_cont / w_cont > 2:
                    hull = cv2.convexHull(contour)
                    solidity = cv2.contourArea(contour) / (cv2.contourArea(hull) + 1e-5)
                    trunk_likelihood = max(trunk_likelihood, 1 - solidity)
        return trunk_likelihood

    def _detect_dewlap(self, gray):
        h, w = gray.shape
        dewlap_region = gray[2*h//5:3*h//5, w//3:2*w//3]
        if dewlap_region.size == 0: return 0
        _, binary = cv2.threshold(dewlap_region, 120, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dewlap_score = 0
        for contour in contours:
            if cv2.contourArea(contour) > 200:
                x, y, w_cont, h_cont = cv2.boundingRect(contour)
                if h_cont > 20:
                    top_width = np.sum(binary[y:y+h_cont//3, x:x+w_cont] > 0)
                    bottom_width = np.sum(binary[y+2*h_cont//3:y+h_cont, x:x+w_cont] > 0)
                    if top_width > 0:
                        dewlap_score = max(dewlap_score, min(bottom_width / top_width, 2) / 2)
        return dewlap_score

    def _detect_beard_chin_hair(self, gray):
        h, w = gray.shape
        chin_region = gray[2*h//3:, 2*w//5:3*w//5]
        if chin_region.size == 0: return 0
        high_freq = chin_region - cv2.GaussianBlur(chin_region, (5, 5), 0)
        texture_strength = np.std(high_freq)
        _, binary = cv2.threshold(chin_region, 80, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        beard_structures = 0
        for contour in contours:
            x, y, w_cont, h_cont = cv2.boundingRect(contour)
            if w_cont > 0 and h_cont / w_cont > 1.2 and cv2.contourArea(contour) > 50:
                beard_structures += 1
        return (texture_strength / 50 + min(beard_structures / 3, 1)) / 2

    def _detect_dorsal_ridge(self, gray):
        h, w = gray.shape
        ridge_region = gray[:h//2, 2*w//5:3*w//5]
        if ridge_region.size == 0: return 0
        top_profile = np.min(ridge_region, axis=0)
        if len(top_profile) > 5:
            profile_var = np.var(top_profile)
            profile_mean = np.mean(top_profile)
            return min(profile_var / (profile_mean + 1) / 100, 1)
        return 0

    def _analyze_head_position(self, gray):
        h, w = gray.shape
        head_region = gray[:h//3, :]
        body_region = gray[h//3:, :]
        if body_region.size == 0: return 0
        head_moments = cv2.moments(head_region)
        body_moments = cv2.moments(body_region)
        if head_moments["m00"] > 0 and body_moments["m00"] > 0:
            head_cx = head_moments["m10"] / head_moments["m00"]
            body_cx = body_moments["m10"] / body_moments["m00"]
            return abs(head_cx - body_cx) / (w + 1e-5)
        return 0

    def _measure_alertness_pose(self, gray):
        h, w = gray.shape
        ear_region = gray[h//6:h//3, :]
        head_region = gray[:h//3, :]
        if head_region.size == 0: return 0
        head_top = np.argmin(np.mean(head_region, axis=1))
        head_height_ratio = head_top / (h // 3)
        ear_vertical_strength = 0
        if ear_region.size > 0:
            grad_y = cv2.Sobel(ear_region, cv2.CV_64F, 0, 1, ksize=3)
            ear_vertical_strength = np.mean(np.abs(grad_y))
        return min((head_height_ratio + ear_vertical_strength / 100) / 2, 1)

    def _detect_grazing_position(self, gray):
        h, w = gray.shape
        head_region = gray[:h//3, :]
        if head_region.size == 0: return 0
        head_profile = np.mean(head_region, axis=1)
        head_bottom = np.argmax(head_profile)
        grazing_ratio = head_bottom / len(head_profile)
        body_region = gray[h//3:, :]
        if body_region.size > 0:
            body_gradient_x = cv2.Sobel(body_region, cv2.CV_64F, 1, 0, ksize=3)
            horizontal_strength = np.mean(np.abs(body_gradient_x))
            return (grazing_ratio + min(horizontal_strength / 50, 1)) / 2
        return grazing_ratio

    def _analyze_background_vegetation(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (40, 40, 40), (80, 255, 255))
        vegetation_ratio = np.sum(green_mask > 0) / green_mask.size
        green_regions = img[green_mask > 0]
        if len(green_regions) > 0:
            vegetation_texture = np.std(green_regions)
            return (vegetation_ratio + min(vegetation_texture / 50, 1)) / 2
        return vegetation_ratio

    def _classify_habitat_context(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        total = hsv[:,:,0].size
        green_ratio = np.sum(cv2.inRange(hsv, (40, 40, 40), (80, 255, 255)) > 0) / total
        brown_ratio = np.sum(cv2.inRange(hsv, (10, 40, 40), (20, 255, 255)) > 0) / total
        blue_ratio = np.sum(cv2.inRange(hsv, (100, 40, 40), (130, 255, 255)) > 0) / total
        return max(green_ratio, brown_ratio, blue_ratio)

    def _analyze_shadow_patterns(self, gray):
        _, shadow_mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        shadow_ratio = np.sum(shadow_mask > 0) / shadow_mask.size
        if shadow_ratio > 0:
            shadow_contours, _ = cv2.findContours(shadow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if shadow_contours:
                total_shadow_perimeter = sum(cv2.arcLength(c, True) for c in shadow_contours)
                shadow_complexity = total_shadow_perimeter / (gray.shape[0] * gray.shape[1])
                return (shadow_ratio + min(shadow_complexity * 1000, 1)) / 2
        return shadow_ratio

    def _skewness(self, data):
        mean_val = np.mean(data)
        std_val = np.std(data)
        if std_val == 0: return 0
        return np.mean(((data - mean_val) / std_val) ** 3)
    
    def _kurtosis(self, data):
        mean_val = np.mean(data)
        std_val = np.std(data)
        if std_val == 0: return 0
        return np.mean(((data - mean_val) / std_val) ** 4) - 3
    
    def _calculate_entropy(self, img):
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist = hist.flatten()
        hist = hist / np.sum(hist)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))
    
    def _calculate_average_roundness(self, contours):
        if not contours: return 0
        roundness_scores = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area > 100 and perimeter > 0:
                roundness_scores.append(4 * np.pi * area / (perimeter ** 2))
        return np.mean(roundness_scores) if roundness_scores else 0
    
    def _analyze_patterns(self, gray):
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
        return np.std(magnitude_spectrum)
    
    def _detect_stripes(self, gray):
        gabor_h, _ = filters.gabor(gray, frequency=0.6, theta=0)
        gabor_v, _ = filters.gabor(gray, frequency=0.6, theta=np.pi/2)
        h_energy = np.sum(gabor_h ** 2)
        v_energy = np.sum(gabor_v ** 2)
        return max(h_energy, v_energy) / (h_energy + v_energy + 1e-10)
    
    def _detect_spots(self, gray):
        log_filtered = filters.laplace(filters.gaussian(gray, sigma=2))
        threshold = np.std(log_filtered)
        spots = np.sum(np.abs(log_filtered) > threshold)
        return spots / gray.size

    def process_image(self, img_path, label=None):
        """Process single image and extract all features with proper naming"""
        start_time = time.time()
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        # Extract all feature types
        color_features = self.extract_color_features(img)
        texture_features = self.extract_texture_features(img)
        shape_features = self.extract_shape_features(img)
        deep_features = self.extract_deep_features(img)
        animal_features = self.extract_animal_specific_features(img)
        
        # Combine all features
        all_features = {
            'image_path': str(img_path),
            'label': label,
            **color_features,
            **texture_features,
            **shape_features,
            **deep_features,
            **animal_features
        }
        
        try:
             log_stage_time("Feature Extraction", time.time() - start_time, details=f"Features: {len(all_features)}")
        except: pass

        return all_features
    
    def process_dataset(self, data_dir, label_map=None, max_samples_per_class=None):
        """Process entire dataset and save to CSV"""
        features_list = []
        data_path = Path(data_dir)
        if label_map is None:
            label_map = {folder.name: idx for idx, folder in enumerate(data_path.iterdir()) if folder.is_dir()}
        
        print(f"Processing dataset with labels: {label_map}")
        
        for label_name, label_idx in label_map.items():
            label_dir = data_path / label_name
            if not label_dir.exists(): continue
                
            img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            img_files = []
            for ext in img_extensions:
                img_files.extend(label_dir.glob(ext))
                img_files.extend(label_dir.glob(ext.upper()))
            
            if max_samples_per_class and len(img_files) > max_samples_per_class:
                img_files = img_files[:max_samples_per_class]
            
            print(f"Processing {len(img_files)} images for {label_name}...")
            
            for img_path in img_files:
                try:
                    features = self.process_image(img_path, label_idx)
                    if features:
                        features_list.append(features)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        if not features_list:
            print("No features extracted!")
            return None
        
        df = pd.DataFrame(features_list)
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(0)
        df = df.replace([np.inf, -np.inf], 0)
        
        print(f"Total features extracted: {len(df.columns) - 2}")
        print(f"Dataset shape: {df.shape}")
        
        df.to_csv(self.output_csv, index=False)
        print(f"All features saved to {self.output_csv}")
        
        return df

if __name__ == "__main__":
    extractor = EnhancedAnimalFeatureExtractor('merged_animal_features.csv')
    
    # Test on a single image
    test_img = 'd:/Animals dataset/IMAGE/W/Bison/Bison_505.jpeg'
    if Path(test_img).exists():
        print(f"Testing on {test_img}...")
        feats = extractor.process_image(test_img, label=0)
        if feats:
            print(f"Success! Extracted {len(feats)} features.")
            print("Sample features:", list(feats.keys())[:10])
            
            # Save single result
            pd.DataFrame([feats]).to_csv('single_image_test.csv', index=False)
    else:
        print("Test image not found.")
