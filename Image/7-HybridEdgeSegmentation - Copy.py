import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters, morphology, measure
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score
import time

# PyTorch for DL
import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.detection import maskrcnn_resnet50_fpn

class AdvancedHybridSegmentation:
    """
    Edge-Aware Hybrid Segmentation with  Bounding Box
    Supports traditional + DL models: DeepLabv3, U-Net, Attention U-Net, Mask R-CNN
    Automatically generates ground-truth mask with GrabCut if not provided.
    """

    def __init__(self, img_path, gt_mask=None, verbose=True, device='cpu'):
        self.img = cv2.imread(img_path)
        if self.img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        self.img_rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.device = device
        self.verbose = verbose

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

    # ------------------- Ground Truth via GrabCut -------------------
    @staticmethod
    def create_grabcut_mask(img_path, output_path=None):
        img = cv2.imread(img_path)
        mask = np.zeros(img.shape[:2], np.uint8)

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        h, w = img.shape[:2]
        rect = (10, 10, w - 20, h - 20)

        cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        mask_out = mask2 * 255

        if output_path:
            cv2.imwrite(output_path, mask_out)

        return mask_out

    # ------------------- Traditional Methods -------------------
    def canny_edges(self):
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edges = morphology.dilation(edges, morphology.disk(1))
        return edges

    def sobel_edges(self):
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        sx = filters.sobel_h(gray)
        sy = filters.sobel_v(gray)
        grad = np.hypot(sx, sy)
        grad = (grad / grad.max() * 255).astype(np.uint8)
        return grad

    def threshold_segmentation(self):
        gray = cv2.cvtColor(self.img_rgb, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

    # ------------------- Deep Learning -------------------
    def deeplabv3_segmentation(self):
        model = deeplabv3_resnet50(weights='DEFAULT')
        model.to(self.device).eval()
        transform = T.Compose([T.ToTensor()])
        input_tensor = transform(self.img_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = model(input_tensor)['out'][0]
        mask = output.argmax(0).byte().cpu().numpy()
        return (mask > 0).astype(np.uint8) * 255

    def maskrcnn_segmentation(self, score_thresh=0.5):
        model = maskrcnn_resnet50_fpn(weights='DEFAULT')
        model.to(self.device).eval()
        transform = T.Compose([T.ToTensor()])
        input_tensor = transform(self.img_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = model(input_tensor)
        masks = []
        for idx, score in enumerate(outputs[0]['scores']):
            if score > score_thresh:
                masks.append(outputs[0]['masks'][idx, 0].cpu().numpy())
        if len(masks) == 0:
            return np.zeros(self.img_rgb.shape[:2], dtype=np.uint8)
        combined_mask = np.clip(np.sum(np.array(masks), axis=0), 0, 1)
        return (combined_mask * 255).astype(np.uint8)

    # Placeholder: U-Net / Attention U-Net
    def unet_segmentation(self, model=None):
        if model is None:
            return np.zeros(self.img_rgb.shape[:2], dtype=np.uint8)
        img_tensor = torch.from_numpy(self.img_rgb.transpose(2, 0, 1) / 255.0).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            pred = model(img_tensor)
        mask = pred.squeeze().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8) * 255
        return mask

    # ------------------- Hybrid Fusion -------------------
    def hybrid_mask(self, alpha=0.6, base_mask=None):
        edges = self.canny_edges().astype(np.float32) / 255.0
        if base_mask is None:
            base_mask = self.deeplabv3_segmentation().astype(np.float32) / 255.0
        else:
            base_mask = base_mask.astype(np.float32) / 255.0
        hybrid = alpha * base_mask + (1 - alpha) * edges
        hybrid = (hybrid / hybrid.max() * 255).astype(np.uint8)
        return hybrid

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
        gt = (gt_mask.flatten() > 0)
        pred = (pred_mask.flatten() > 0)
        metrics = {
            'Precision': precision_score(gt, pred, zero_division=0),
            'Recall': recall_score(gt, pred, zero_division=0),
            'F1': f1_score(gt, pred, zero_division=0),
            'IoU': jaccard_score(gt, pred, zero_division=0)
        }
        return metrics

    # ------------------- Processing -------------------
    def process_methods(self, unet_model=None, att_unet_model=None):
        method_funcs = {
            "Canny": self.canny_edges,
            "Sobel": self.sobel_edges,
            "Threshold": self.threshold_segmentation,
            "DeepLabv3": self.deeplabv3_segmentation,
            "MaskRCNN": self.maskrcnn_segmentation
        }
        
        if unet_model:
            method_funcs["UNet"] = lambda: self.unet_segmentation(unet_model)
        if att_unet_model:
            method_funcs["AttentionUNet"] = lambda: self.unet_segmentation(att_unet_model)

        methods = {}
        
        # Process initial methods with timing
        for name, func in method_funcs.items():
            if self.verbose:
                print(f"  Processing {name}...", end=" ")
            
            start_time = time.time()
            mask = func()
            end_time = time.time()
            execution_time = end_time - start_time
            
            methods[name] = mask
            self.execution_times[name] = execution_time
            
            if self.verbose:
                print(f"{execution_time:.4f}s")

        # Process hybrid method
        if self.verbose:
            print(f"  Processing Hybrid...", end=" ")
        
        start_time = time.time()
        methods["Hybrid"] = self.hybrid_mask(alpha=0.6, base_mask=methods["DeepLabv3"])
        end_time = time.time()
        self.execution_times["Hybrid"] = end_time - start_time
        
        if self.verbose:
            print(f"{self.execution_times['Hybrid']:.4f}s")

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
                print(f"  {method:15s}: {exec_time:.6f}s")
            print(f"\n  Fastest: {sorted_times[0][0]} ({sorted_times[0][1]:.6f}s)")
            print(f"  Slowest: {sorted_times[-1][0]} ({sorted_times[-1][1]:.6f}s)")

    # ------------------- Visualization -------------------
    def plot_masks(self, save_path='segmentation_masks.png'):
        """Plot all segmentation masks overlaid on original image"""
        n = len(self.masks)
        cols = 3
        rows = (n + 2) // 3
        
        # Smaller figure size to prevent overlapping
        fig = plt.figure(figsize=(15, 4 * rows))
        fig.suptitle('Segmentation Methods Comparison', fontsize=16, fontweight='bold', y=0.995)
        
        for i, (name, mask) in enumerate(self.masks.items(), 1):
            ax = plt.subplot(rows, cols, i)
            
            # Create overlay: original image with colored mask
            overlay = self.img_rgb.copy()
            # Create a colored version of the mask (green for detected regions)
            mask_colored = np.zeros_like(self.img_rgb)
            mask_colored[:, :, 1] = mask  # Green channel
            
            # Blend original with mask
            alpha = 0.4
            overlay = cv2.addWeighted(overlay, 1-alpha, mask_colored, alpha, 0)
            
            ax.imshow(overlay)
            ax.set_title(f'{name}\nTime: {self.execution_times.get(name, 0):.4f}s', 
                        fontsize=10, fontweight='bold', pad=8)
            ax.axis('off')
        
        plt.subplots_adjust(hspace=0.35, wspace=0.15, top=0.96, bottom=0.02)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved segmentation masks plot to: {save_path}")
        plt.close()  # Close instead of show to prevent display issues

    def plot_bboxes(self, save_path='segmentation_bboxes.png'):
        n = len(self.bboxes)
        cols = 3
        rows = (n + 2) // 3
        
        fig = plt.figure(figsize=(15, 4 * rows))
        fig.suptitle('Bounding Box Detection', fontsize=16, fontweight='bold', y=0.995)
        
        for i, (name, boxes) in enumerate(self.bboxes.items(), 1):
            img_box = self.draw_bboxes(self.img_rgb, boxes)
            ax = plt.subplot(rows, cols, i)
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
        # Add execution time as a metric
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
            
            # Add value labels on bars
            for j, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                             f'{val:.3f}' if val < 1 else f'{val:.2f}',
                             ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics plot to: {save_path}")
        plt.close()
    
    def analyze_best_method(self):
        """Analyze and report the best segmentation method"""
        if not self.metrics:
            print("No metrics available for analysis.")
            return
        
        print("\n" + "="*70)
        print("SEGMENTATION METHOD ANALYSIS")
        print("="*70)
        
        methods = list(self.metrics.keys())
        metric_names = list(next(iter(self.metrics.values())).keys())
        
        # Find best for each metric
        print("\nBest Method per Metric:")
        print("-"*70)
        for metric in metric_names:
            best_method = max(methods, key=lambda x: self.metrics[x][metric])
            best_value = self.metrics[best_method][metric]
            print(f"  {metric:15s}: {best_method:12s} ({best_value:.4f})")
        
        # Speed analysis
        print("\nSpeed Analysis:")
        print("-"*70)
        sorted_by_speed = sorted(self.execution_times.items(), key=lambda x: x[1])
        for method, time_val in sorted_by_speed:
            speed_indicator = "⚡" * min(3, int(3 - time_val/2))
            print(f"  {method:15s}: {time_val:8.6f}s {speed_indicator}")
        
        # Overall recommendation
        print("\nOverall Recommendation:")
        print("-"*70)
        
        # Calculate composite score (weighted: Precision 30%, Recall 30%, F1 30%, Speed 10%)
        composite_scores = {}
        for method in methods:
            if method in self.metrics and method in self.execution_times:
                precision = self.metrics[method].get('Precision', 0)
                recall = self.metrics[method].get('Recall', 0)
                f1 = self.metrics[method].get('F1', 0)
                # Normalize speed (lower is better, so invert)
                max_time = max(self.execution_times.values())
                speed_score = 1 - (self.execution_times[method] / max_time)
                
                composite = (precision * 0.3 + recall * 0.3 + f1 * 0.3 + speed_score * 0.1)
                composite_scores[method] = composite
        
        if composite_scores:
            best_overall = max(composite_scores.keys(), key=lambda x: composite_scores[x])
            print(f"\n  🏆 BEST OVERALL: {best_overall}")
            print(f"     Composite Score: {composite_scores[best_overall]:.4f}")
            print(f"     Precision: {self.metrics[best_overall]['Precision']:.4f}")
            print(f"     Recall: {self.metrics[best_overall]['Recall']:.4f}")
            print(f"     F1: {self.metrics[best_overall]['F1']:.4f}")
            print(f"     IoU: {self.metrics[best_overall]['IoU']:.4f}")
            print(f"     Speed: {self.execution_times[best_overall]:.6f}s")
        
        print("\n" + "="*70)    


# ------------------- USAGE -------------------
if __name__ == "__main__":
    img_path = "D:/Animals dataset/IMAGE/W/Bison/Bison_505.jpeg"
    gt_mask_path = "D:/Animals dataset/IMAGE/W/Bison/Bison_505_mask.png"

    gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(gt_mask_path) else None

    segmenter = AdvancedHybridSegmentation(img_path, gt_mask=gt_mask, verbose=True, device='cpu')
    segmenter.process_methods()
    segmenter.plot_masks()
    segmenter.plot_bboxes()
    segmenter.plot_metrics()
    segmenter.analyze_best_method()