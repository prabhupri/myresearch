"""
Phase 2: Image Cleaning & Watermark Processing for Dangerous Animal Detection
===============================================================================
Unified module combining:
- Black/White bar removal
- Watermark detection (text, transparency, color patterns)
- Watermark/text removal via inpainting
- OCR-based text detection (optional)
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
try:
    from pipeline_logger import log_stage_time
except ImportError:
    # Fallback if running standalone from different dir
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time

# Optional OCR support
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


class ImageCleaner:
    """Unified image cleaning for watermarks, text, and bars."""
    
    def __init__(self, use_ocr=False, min_text_area=20, max_text_area=2000):
        self.use_ocr = use_ocr and OCR_AVAILABLE
        self.min_text_area = min_text_area
        self.max_text_area = max_text_area
    
    # ==================== BLACK/WHITE BAR REMOVAL ====================
    
    def remove_bars(self, img: np.ndarray, black_thresh=25, white_thresh=245) -> np.ndarray:
        """Remove black/white bars from image borders."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Find valid rows/cols (not all black or all white)
        valid_rows = ~(np.all(gray <= black_thresh, axis=1) | np.all(gray >= white_thresh, axis=1))
        valid_cols = ~(np.all(gray <= black_thresh, axis=0) | np.all(gray >= white_thresh, axis=0))
        
        rows, cols = np.where(valid_rows)[0], np.where(valid_cols)[0]
        if rows.size == 0 or cols.size == 0:
            return img
        
        return img[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    
    # ==================== WATERMARK DETECTION ====================
    
    def detect_watermark(self, img: np.ndarray) -> Tuple[bool, Dict]:
        """Detect watermark using multiple techniques."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        stats = {'text_score': 0, 'transparency_score': 0, 'color_score': 0}
        
        # 1. Text pattern detection in corners/edges
        thresh = cv2.adaptiveThreshold(
            cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8)),
            255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        contours, _ = cv2.findContours(~thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        corner_text = 0
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if self.min_text_area < area < self.max_text_area and 0.2 < cw/ch < 8:
                # Check if in watermark positions (corners, edges)
                in_edge = (y < h*0.2 or y > h*0.8) and (x < w*0.2 or x > w*0.8 or w*0.3 < x < w*0.7)
                if in_edge:
                    corner_text += 1
        stats['text_score'] = min(corner_text / 3, 1.0)
        
        # 2. Transparency pattern (histogram analysis)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        total = hist.sum()
        if total > 0:
            black_r, white_r, mid_r = hist[:30].sum()/total, hist[225:].sum()/total, hist[30:225].sum()/total
            stats['transparency_score'] = 1.0 if (black_r < 0.3 and white_r < 0.5 and mid_r > 0.4) else 0.0
        
        # 3. Gray color pattern (watermarks are often gray)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
        gray_ratio = np.count_nonzero(gray_mask) / (h * w)
        stats['color_score'] = 1.0 if 0.05 < gray_ratio < 0.5 else 0.0
        
        # AGGRESSIVE: Detect light/white watermarks and strong text patterns
        # Previous conservative: text >= 0.6 AND (color >= 0.8 OR transparency >= 0.8)
        # New aggressive: Accept strong text even without perfect color/transparency match
        has_watermark = (
            # Strong text pattern alone (catches light watermarks)
            stats['text_score'] >= 0.5 or
            # Moderate text with some color/transparency evidence
            (stats['text_score'] >= 0.3 and 
             (stats['color_score'] >= 0.6 or stats['transparency_score'] >= 0.6))
        )
        return has_watermark, stats
    
    # ==================== WATERMARK/TEXT MASK GENERATION ====================
    
    def build_text_mask(self, img: np.ndarray) -> np.ndarray:
        """Build mask for text/watermark regions using multiple methods."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        masks = []
        
        # Method 1: Adaptive threshold for DARK text on light background
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        inverted = ~thresh
        kernel = np.ones((3, 3), np.uint8)
        mask1 = cv2.dilate(inverted, kernel, iterations=1)
        masks.append(mask1)
        
        # Method 1b: Inverse threshold for LIGHT text on dark background
        thresh_inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        inverted_inv = ~thresh_inv
        mask1b = cv2.dilate(inverted_inv, kernel, iterations=1)
        masks.append(mask1b)
        
        # Method 2: MSER with tuned parameters for text detection
        # Configured to catch text overlays while avoiding full-image capture
        mser = cv2.MSER_create()
        mser.setMinArea(100)  # Slightly larger min to avoid tiny noise
        mser.setMaxArea(int(h * w * 0.08))  # Reduced from 0.15 - don't capture huge regions
        regions, _ = mser.detectRegions(gray)
        mask2 = np.zeros((h, w), dtype=np.uint8)
        for region in regions:
            # Filter by aspect ratio - text is usually elongated
            x, y, rw, rh = cv2.boundingRect(region)
            aspect_ratio = max(rw, rh) / (min(rw, rh) + 1e-6)
            # Keep text-like shapes (not huge square blobs)
            if aspect_ratio > 1.5 and cv2.contourArea(region) < h * w * 0.05:
                hull = cv2.convexHull(region.reshape(-1, 1, 2))
                cv2.drawContours(mask2, [hull], -1, 255, -1)
        masks.append(mask2)
        
        # Method 3: Morphological top-hat/black-hat for overlays
        kernel_lg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_lg)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_lg)
        combined = cv2.add(tophat, blackhat)
        _, mask3 = cv2.threshold(combined, 30, 255, cv2.THRESH_BINARY)
        masks.append(mask3)
        
        # Method 4: OCR-based detection (optional)
        if self.use_ocr:
            try:
                data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config='--psm 11')
                mask4 = np.zeros((h, w), dtype=np.uint8)
                for i, conf in enumerate(data['conf']):
                    if int(conf) > 40:
                        x, y, bw, bh = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                        x, y = max(0, x-4), max(0, y-4)
                        bw, bh = min(w-x, bw+8), min(h-y, bh+8)
                        cv2.rectangle(mask4, (x, y), (x+bw, y+bh), 255, -1)
                masks.append(mask4)
            except:
                pass
        
        # Combine all masks
        final_mask = np.zeros((h, w), dtype=np.uint8)
        for m in masks:
            final_mask = cv2.bitwise_or(final_mask, m)
        
        # Cleanup: remove small noise, close gaps
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        
        # Remove very small components
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final_mask = np.zeros((h, w), dtype=np.uint8)
        for cnt in contours:
            if cv2.contourArea(cnt) > 120:
                cv2.drawContours(final_mask, [cnt], -1, 255, -1)
        
        # REMOVED SPATIAL GATING - Allow watermark detection anywhere in image
        # Previous version limited to edges only, preventing interior watermark removal
        # Now allows full-image watermark masking including text on animals
        
        return final_mask
    
    # ==================== INPAINTING ====================
    
    def detect_border_watermark(self, mask: np.ndarray) -> Dict:
        """Detect if watermark touches borders and should be cropped instead of inpainted."""
        h, w = mask.shape
        border_thickness = 5  # pixels to check at border
        
        # Check how much of each border is masked
        top_border = mask[:border_thickness, :]
        bottom_border = mask[-border_thickness:, :]
        left_border = mask[:, :border_thickness]
        right_border = mask[:, -border_thickness:]
        
        top_coverage = np.sum(top_border > 0) / top_border.size if top_border.size > 0 else 0
        bottom_coverage = np.sum(bottom_border > 0) / bottom_border.size if bottom_border.size > 0 else 0
        left_coverage = np.sum(left_border > 0) / left_border.size if left_border.size > 0 else 0
        right_coverage = np.sum(right_border > 0) / right_border.size if right_border.size > 0 else 0
        
        # Find which edge (if any) has significant watermark coverage (>30% of border)
        border_threshold = 0.3
        
        result = {
            'has_border_watermark': False,
            'border_side': None,
            'crop_pixels': 0
        }
        
        # Check bottom (most common for watermarks)
        if bottom_coverage > border_threshold:
            # Find topmost row of mask in bottom region
            bottom_region = mask[int(h*0.7):, :]  # Check bottom 30%
            rows_with_mask = np.any(bottom_region > 0, axis=1)
            if np.any(rows_with_mask):
                first_mask_row = np.where(rows_with_mask)[0][0]
                crop_pixels = h - int(h*0.7) - first_mask_row
                result = {
                    'has_border_watermark': True,
                    'border_side': 'bottom',
                    'crop_pixels': crop_pixels
                }
        
        # Check top
        elif top_coverage > border_threshold:
            top_region = mask[:int(h*0.3), :]
            rows_with_mask = np.any(top_region > 0, axis=1)
            if np.any(rows_with_mask):
                last_mask_row = np.where(rows_with_mask)[0][-1]
                result = {
                    'has_border_watermark': True,
                    'border_side': 'top',
                    'crop_pixels': last_mask_row + 1
                }
        
        return result
    
    def crop_border_watermark(self, img: np.ndarray, border_info: Dict) -> np.ndarray:
        """Crop image to remove border watermark instead of inpainting."""
        if not border_info['has_border_watermark']:
            return img
        
        h, w = img.shape[:2]
        side = border_info['border_side']
        pixels = border_info['crop_pixels']
        
        # Add small margin for safety
        margin = 5
        pixels = min(pixels + margin, int(h * 0.2))  # Never crop more than 20%
        
        if side == 'bottom':
            return img[:h-pixels, :]
        elif side == 'top':
            return img[pixels:, :]
        elif side == 'left':
            return img[:, pixels:]
        elif side == 'right':
            return img[:, :w-pixels]
        
        return img
    
    def inpaint(self, img: np.ndarray, mask: np.ndarray, radius=4, method='ns') -> np.ndarray:
        """Remove watermark/text using inpainting.
        
        Args:
            radius: Inpainting radius (4 for aggressive, 2 for conservative)
            method: 'ns' (Navier-Stokes, better quality) or 'telea' (faster)
        """
        if np.sum(mask) == 0:
            return img
        flag = cv2.INPAINT_TELEA if method == 'telea' else cv2.INPAINT_NS
        return cv2.inpaint(img, mask, radius, flag)
    
    # ==================== MAIN PIPELINE ====================
    
    def process(self, img: np.ndarray, remove_bars=True, remove_watermark=True, save_stages=False) -> Tuple[np.ndarray, Dict]:
        """Full cleaning pipeline with optional stage tracking."""
        start_time = time.time()
        stats = {'bars_removed': False, 'watermark_detected': False, 'watermark_removed': False, 'mask_coverage': 0.0}
        stages = {}
        
        # Save original
        if save_stages:
            stages['original'] = img.copy()
        
        # Step 1: Remove black/white bars
        if remove_bars:
            orig_shape = img.shape[:2]
            img = self.remove_bars(img)
            stats['bars_removed'] = img.shape[:2] != orig_shape
            if save_stages:
                stages['after_bar_removal'] = img.copy()
        
        # Step 2: Detect and remove watermark
        mask = None
        if remove_watermark:
            has_wm, wm_stats = self.detect_watermark(img)
            stats['watermark_detected'] = has_wm
            stats.update(wm_stats)
            
            if has_wm:
                mask = self.build_text_mask(img)
                h, w = mask.shape
                coverage = np.sum(mask > 0) / mask.size
                stats['mask_coverage'] = coverage * 100
                
                # SMART FAIL-SAFE: Check if mask is edge-localized (valid watermark pattern)
                # instead of just global coverage
                
                # Define watermark zones
                bottom_zone = mask[int(h*0.8):, :]
                top_left_zone = mask[:int(h*0.25), :int(w*0.25)]
                top_right_zone = mask[:int(h*0.25), int(w*0.75):]
                center_zone = mask[int(h*0.25):int(h*0.8), int(w*0.25):int(w*0.75)]
                
                # Calculate coverage in each zone
                bottom_coverage = np.sum(bottom_zone > 0) / bottom_zone.size if bottom_zone.size > 0 else 0
                top_left_coverage = np.sum(top_left_zone > 0) / top_left_zone.size if top_left_zone.size > 0 else 0
                top_right_coverage = np.sum(top_right_zone > 0) / top_right_zone.size if top_right_zone.size > 0 else 0
                center_coverage = np.sum(center_zone > 0) / center_zone.size if center_zone.size > 0 else 0
                
                # Edge-localized: mask is primarily in edge zones, not center
                is_edge_localized = (
                    (bottom_coverage > 0.05 or top_left_coverage > 0.05 or top_right_coverage > 0.05) and
                    center_coverage < 0.10  # Center mostly clean
                )
                
                stats['edge_localized'] = is_edge_localized
                stats['bottom_coverage'] = bottom_coverage * 100
                stats['center_coverage'] = center_coverage * 100
                
                # EXTREMELY AGGRESSIVE MODE: Maximum watermark removal
                # User-approved to remove all watermarks even if risky
                should_reject = False
                rejection_reason = None
                
                # Rule 1: Only reject if truly catastrophic (>60% coverage AND not edge-based)
                if coverage > 0.60 and not is_edge_localized:
                    should_reject = True
                    rejection_reason = f'Mask catastrophic ({coverage*100:.1f}% > 60%) and not edge-localized'
                
                # Rule 2: Allow heavy center masking for large text overlays
                # Relaxed to 50% to handle "IT'S NOT JUST ABOUT ONE TIGER" style overlays
                elif center_coverage > 0.50:
                    should_reject = True
                    rejection_reason = f'Center coverage extreme ({center_coverage*100:.1f}% > 50%)'
                
                # Rule 3: Minimal text threshold
                elif stats['text_score'] < 0.3:
                    should_reject = True
                    rejection_reason = f'Text score too low ({stats["text_score"]:.2f} < 0.3)'
                
                if should_reject:
                    if save_stages:
                        stages['mask'] = mask
                        stages['rejected_reason'] = rejection_reason
                    stats['watermark_removed'] = False
                    stats['rejection_reason'] = rejection_reason
                else:
                    # Check if watermark touches borders
                    border_info = self.detect_border_watermark(mask)
                    stats['border_watermark'] = border_info['has_border_watermark']
                    stats['border_side'] = border_info['border_side']
                    
                    # AGGRESSIVE MODE: Prefer inpainting to handle interior overlays
                    # Only crop if it's a very clear bottom/top bar
                    should_crop = (
                        border_info['has_border_watermark'] and
                        border_info['border_side'] in ['bottom', 'top'] and
                        center_coverage < 0.05  # Very little interior text
                    )
                    
                    if should_crop:
                        # CROP for clear border watermarks
                        if save_stages:
                            stages['mask'] = mask
                            stages['border_detection'] = f"Border {border_info['border_side']} detected"
                            stages['before_crop'] = img.copy()
                        
                        img = self.crop_border_watermark(img, border_info)
                        stats['watermark_removed'] = True
                        stats['removal_method'] = f"cropped_{border_info['border_side']}"
                        stats['crop_pixels'] = border_info['crop_pixels']
                        
                        if save_stages:
                            stages['after_crop'] = img.copy()
                    else:
                        # INPAINT for interior/complex watermarks (AGGRESSIVE)
                        if save_stages:
                            stages['mask'] = mask
                            stages['before_inpainting'] = img.copy()
                        
                        # Use larger radius for large text overlays
                        inpaint_radius = 5 if coverage > 0.20 else 4
                        img = self.inpaint(img, mask, radius=inpaint_radius)
                        stats['watermark_removed'] = True
                        stats['removal_method'] = 'inpainted'
                        stats['inpaint_radius'] = inpaint_radius
                        
                        if save_stages:
                            stages['after_inpainting'] = img.copy()
        
        if save_stages:
            stages['final'] = img.copy()
            stats['stages'] = stages
        
        try:
            log_stage_time("Image Cleaning", time.time() - start_time, details=f"Removed: {stats.get('watermark_removed', False)}")
        except: pass
        return img, stats
    
    def plot_before_after(self, img: np.ndarray, save_path: Optional[str] = None, show_plot=True):
        """Plot simple before and after preprocessing comparison."""
        # Process the image
        result, stats = self.process(img.copy(), save_stages=False)
        
        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Plot original (before)
        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Before Pre-processing', fontsize=14, fontweight='bold', pad=15)
        axes[0].axis('off')
        h_orig, w_orig = img.shape[:2]
        axes[0].text(0.02, 0.98, f'{w_orig}x{h_orig}', transform=axes[0].transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        
        # Plot result (after)
        axes[1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[1].set_title('After Pre-processing', fontsize=14, fontweight='bold', pad=15)
        axes[1].axis('off')
        h_final, w_final = result.shape[:2]
        axes[1].text(0.02, 0.98, f'{w_final}x{h_final}', transform=axes[1].transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Add statistics text at the bottom
        stats_text = f"""Processing Statistics:
• Bars Removed: {'Yes' if stats['bars_removed'] else 'No'}
• Watermark Detected: {'Yes' if stats['watermark_detected'] else 'No'}
• Watermark Removed: {'Yes' if stats['watermark_removed'] else 'No'}
• Mask Coverage: {stats['mask_coverage']:.2f}%"""
        
        plt.figtext(0.5, 0.02, stats_text, fontsize=11, ha='center',
                   family='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.suptitle('Image Pre-processing: Before & After Comparison', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.08, 1, 0.96])
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"Before/After comparison saved to: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return fig
    
    def visualize_pipeline(self, img: np.ndarray, save_path: Optional[str] = None, show_plot=True):
        """Visualize the complete image cleaning pipeline with stage-wise plots."""
        # Process image with stage tracking
        result, stats = self.process(img.copy(), save_stages=True)
        stages = stats.get('stages', {})
        
        # Determine number of stages to display
        stage_keys = []
        stage_titles = []
        
        # Always show original
        if 'original' in stages:
            stage_keys.append('original')
            stage_titles.append('1. Original Image')
        
        # Bar removal stage
        if stats['bars_removed'] and 'after_bar_removal' in stages:
            stage_keys.append('after_bar_removal')
            stage_titles.append('2. After Bar Removal')
        
        # Watermark detection and removal stages
        if stats['watermark_detected']:
            if 'before_inpainting' in stages:
                stage_keys.append('before_inpainting')
                stage_titles.append('3. Before Watermark Removal')
            
            if 'mask' in stages:
                stage_keys.append('mask')
                stage_titles.append('4. Watermark Mask\n(Red = Text/Watermark)')
            
            if 'after_inpainting' in stages:
                stage_keys.append('after_inpainting')
                stage_titles.append('5. After Inpainting')
        
        # Always show final
        if 'final' in stages:
            stage_keys.append('final')
            stage_titles.append(f'{len(stage_keys)}. Final Output')
        
        # Create figure
        n_stages = len(stage_keys)
        fig = plt.figure(figsize=(20, 4 * ((n_stages + 2) // 3)))
        gs = GridSpec(((n_stages + 2) // 3), 3, figure=fig, hspace=0.3, wspace=0.2)
        
        # Plot each stage
        for idx, (key, title) in enumerate(zip(stage_keys, stage_titles)):
            row, col = idx // 3, idx % 3
            ax = fig.add_subplot(gs[row, col])
            
            stage_img = stages[key]
            
            # Handle grayscale mask separately
            if key == 'mask':
                # Create visualization with red overlay
                overlay = stages['before_inpainting'].copy()
                red_mask = np.zeros_like(overlay)
                red_mask[:, :, 2] = stage_img  # Red channel
                overlay = cv2.addWeighted(overlay, 0.6, red_mask, 0.4, 0)
                display_img = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            else:
                display_img = cv2.cvtColor(stage_img, cv2.COLOR_BGR2RGB)
            
            ax.imshow(display_img)
            ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
            ax.axis('off')
            
            # Add dimension info
            h, w = stage_img.shape[:2]
            info_text = f'{w}x{h}'
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Add statistics panel
        stats_text = f"""Processing Statistics:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ Bars Removed: {stats['bars_removed']}
✓ Watermark Detected: {stats['watermark_detected']}
✓ Watermark Removed: {stats['watermark_removed']}
✓ Mask Coverage: {stats['mask_coverage']:.2f}%

Detection Scores:
• Text Score: {stats.get('text_score', 0):.2f}
• Transparency Score: {stats.get('transparency_score', 0):.2f}
• Color Score: {stats.get('color_score', 0):.2f}
"""
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                   family='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.suptitle('Image Cleaning Pipeline - Stage-wise Visualization', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"Pipeline visualization saved to: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return fig
    
    def process_folder(self, input_dir: str, output_dir: str = None, separate_wm=True, visualize_first=False, before_after=False) -> Dict:
        """Process all images in folder."""
        in_path = Path(input_dir)
        
        if separate_wm:
            wm_dir = in_path / "watermark"
            no_wm_dir = in_path / "no_watermark"
            wm_dir.mkdir(exist_ok=True)
            no_wm_dir.mkdir(exist_ok=True)
        
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
        
        images = [f for f in in_path.iterdir() 
                  if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp'] 
                  and f.is_file() and 'no_watermark' not in f.name]
        
        summary = {'total': len(images), 'processed': 0, 'watermark': 0, 'no_watermark': 0, 'failed': 0}
        
        print(f"\n{'='*50}\nPhase 2: Processing {len(images)} images\n{'='*50}")
        
        for i, img_file in enumerate(images, 1):
            try:
                img = cv2.imread(str(img_file))
                if img is None:
                    raise ValueError("Cannot read")
                
                # Generate before/after comparison for first image
                if before_after and i == 1:
                    print(f"\nGenerating before/after comparison for: {img_file.name}")
                    ba_path = in_path / f"before_after_{img_file.stem}.png"
                    self.plot_before_after(img.copy(), save_path=str(ba_path), show_plot=False)
                    print(f"Before/After comparison saved to: {ba_path}\n")
                
                # Visualize first image pipeline
                if visualize_first and i == 1:
                    print(f"\nGenerating pipeline visualization for: {img_file.name}")
                    viz_path = in_path / f"pipeline_visualization_{img_file.stem}.png"
                    self.visualize_pipeline(img.copy(), save_path=str(viz_path), show_plot=False)
                    print(f"Visualization saved to: {viz_path}\n")
                
                result, stats = self.process(img)
                
                # Determine output location
                if separate_wm:
                    dest = wm_dir if stats['watermark_detected'] else no_wm_dir
                    out_file = dest / img_file.name
                    if stats['watermark_detected']:
                        summary['watermark'] += 1
                    else:
                        summary['no_watermark'] += 1
                elif output_dir:
                    out_file = out_path / img_file.name
                else:
                    out_file = img_file.parent / f"{img_file.stem}_cleaned{img_file.suffix}"
                
                cv2.imwrite(str(out_file), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
                summary['processed'] += 1
                
                status = "WM" if stats['watermark_detected'] else "OK"
                print(f"[{i}/{len(images)}] {img_file.name}: {status} | bars={stats['bars_removed']}")
                
            except Exception as e:
                summary['failed'] += 1
                print(f"[{i}/{len(images)}] {img_file.name}: FAILED - {e}")
        
        print(f"\n{'='*50}")
        print(f"Done: {summary['processed']}/{summary['total']} | WM: {summary['watermark']} | Clean: {summary['no_watermark']}")
        print(f"{'='*50}\n")
        return summary


# ==================== CLI ====================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) >= 2:
        cleaner = ImageCleaner(use_ocr=False)
        in_path = Path(sys.argv[1])
        
        # Check for visualization flags
        visualize = '--visualize' in sys.argv or '-v' in sys.argv
        before_after = '--before-after' in sys.argv or '-ba' in sys.argv
        
        if visualize:
            sys.argv = [arg for arg in sys.argv if arg not in ['--visualize', '-v']]
        if before_after:
            sys.argv = [arg for arg in sys.argv if arg not in ['--before-after', '-ba']]
        
        out_path = sys.argv[2] if len(sys.argv) >= 3 else None
        
        if in_path.is_file():
            img = cv2.imread(str(in_path))
            if img is None:
                print(f"Error: Cannot read image {in_path}")
                sys.exit(1)
            
            if before_after:
                # Show before/after comparison
                print("Generating before/after comparison...")
                ba_path = f"{in_path.stem}_before_after.png"
                cleaner.plot_before_after(img, save_path=ba_path, show_plot=True)
            elif visualize:
                # Show pipeline visualization
                print("Generating pipeline visualization...")
                viz_path = f"{in_path.stem}_pipeline_viz.png"
                cleaner.visualize_pipeline(img, save_path=viz_path, show_plot=True)
            else:
                # Normal processing
                result, stats = cleaner.process(img)
                out_file = out_path or f"{in_path.stem}_cleaned{in_path.suffix}"
                cv2.imwrite(out_file, result)
                print(f"Processed: {stats}")
                print(f"Saved to: {out_file}")
        else:
            cleaner.process_folder(str(in_path), out_path, visualize_first=visualize, before_after=before_after)
    else:
        print("Phase 2: Image Cleaning & Watermark Processing")
        print("=" * 50)
        print("Usage: python 2-image_cleaning.py <input> [output] [--visualize|-v] [--before-after|-ba]")
        print("\nOptions:")
        print("  --visualize, -v        Show stage-wise pipeline visualization")
        print("  --before-after, -ba    Show before/after comparison plot")
        print("\nExamples:")
        print("  python 2-image_cleaning.py image.jpg -ba                   # Before/After comparison")
        print("  python 2-image_cleaning.py image.jpg -v                    # Visualize pipeline")
        print("  python 2-image_cleaning.py image.jpg output.jpg            # Clean single image")
        print("  python 2-image_cleaning.py W/Lion output/ -ba              # Process folder with comparison")
        print("  python 2-image_cleaning.py samp                            # Detect & separate")
        print("\n" + "=" * 50)
        
        # Demo with before/after visualization
        print("\nRunning demo with before/after visualization...")
        for folder in ["samp", "D/cow-919", "W/AsianElephant"]:
            if Path(folder).exists():
                print(f"\nDemo on {folder}...")
                cleaner = ImageCleaner()
                imgs = list(Path(folder).glob("*.jpg")) + list(Path(folder).glob("*.png"))
                if imgs:
                    img = cv2.imread(str(imgs[0]))
                    if img is not None:
                        print(f"Processing: {imgs[0].name}")
                        # Show before/after comparison
                        cleaner.plot_before_after(img, save_path="demo_before_after.png", show_plot=True)
                        # Also save cleaned version
                        result, stats = cleaner.process(img)
                        cv2.imwrite("cleaned_demo.jpg", result)
                        print(f"Stats: {stats}")
                        print(f"Before/After comparison saved to: demo_before_after.png")
                        print(f"Cleaned image saved to: cleaned_demo.jpg")
                        break
        else:
            print("\nNo demo folders found. Please provide an input image or folder.")

