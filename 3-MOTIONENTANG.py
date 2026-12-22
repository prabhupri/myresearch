import os
import glob
import numpy as np
import cv2
import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================
# CONFIGURATION
# ==============================
INPUT_ROOT = "aug--folder"
OUTPUT_ROOT = "disentangled_features"
PLOT_ROOT = "disentangled_plots"

os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(PLOT_ROOT, exist_ok=True)

# ImageNet Stats
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ==============================
# HELPERS
# ==============================
# ==============================
# HELPERS
# ==============================
def read_video_frames(video_path):
    """Reads all frames from a video file. Returns list of BGR numpy arrays."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames.append(frame)
    cap.release()
    return frames

def save_video(frames, path, fps=10):
    """Saves a list of frames (H,W,3) or (H,W) to video."""
    if not frames: return
    
    h, w = frames[0].shape[:2]
    is_color = (frames[0].ndim == 3)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (w, h), isColor=is_color)
    
    for f in frames:
        if not is_color:
            # Duplicate channels for grayscale if needed, or allow isColor=False
            # OpenCV requires isColor=False for 1-channel
            f = f.astype(np.uint8)
        else:
            f = f.astype(np.uint8)
        out.write(f)
    out.release()

def visualize_flow(flow):
    """Convert Flow [H, W, 2] -> RGB Image for visualization"""
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

# ==============================
# METRICS & PLOTTING
# ==============================
def compute_metrics(diff_tensor, flow_tensor):
    """Calculate quantitative strength of motion features."""
    # Diff Metrics
    diff_energy = torch.mean(diff_tensor).item()  # Avg intensity
    # Issue #2: Robust Threshold for Sparsity
    # For Diff, 0.1 (10% change) is decent, but percentile is safer if available. 
    # Keeping 0.1 for diff as it is bounded 0-1 and easier to reason about 
    # but could be improved. Sticking to user request for Flow specifically.
    diff_sparsity = (diff_tensor > 0.1).float().mean().item() 
    
    # Flow Metrics
    flow_mag = torch.sqrt(flow_tensor[:, 0]**2 + flow_tensor[:, 1]**2)
    flow_energy = torch.mean(flow_mag).item()
    
    # Issue #2: Scale-Independent Sparsity for Flow
    # Using 90th percentile to determine significant motion
    if flow_mag.numel() > 0:
        thr = torch.quantile(flow_mag, 0.90)
        # We ensure threshold is at least small noise floor to avoid 100% on static
        safe_thr = max(thr.item(), 0.5) 
        flow_sparsity = (flow_mag > safe_thr).float().mean().item()
    else:
        flow_sparsity = 0.0
    
    return {
        "Diff Energy (Intensity)": f"{diff_energy:.4f}",
        "Diff Sparsity (Active %)": f"{diff_sparsity*100:.1f}%",
        "Flow Energy (Avg Mag)": f"{flow_energy:.4f}",
        "Flow Sparsity (Move %)": f"{flow_sparsity*100:.1f}%"
    }

def save_comparison_plot(rgb, diff, flow, metrics, save_path):
    """
    Plot: [RGB Frame] | [Frame Diff] | [Optical Flow]
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # 1. Appearance (RGB)
    axes[0].imshow(rgb)
    axes[0].set_title("Input: Appearance (RGB)", fontsize=12, fontweight='bold')
    axes[0].axis("off")
    
    # 2. Motion (Diff)
    # Diff is [1, H, W] -> Squeeze to [H, W]
    diff_img = diff.squeeze()
    axes[1].imshow(diff_img, cmap='inferno')
    axes[1].set_title(f"Output: Frame Difference\nEnergy: {metrics['Diff Energy (Intensity)']}", fontsize=12)
    axes[1].axis("off")
    
    # 3. Motion (Flow)
    # Flow is [2, H, W] -> Transpose [H, W, 2] -> Vis
    flow_img = flow.permute(1, 2, 0).numpy()
    flow_vis = visualize_flow(flow_img)
    axes[2].imshow(flow_vis)
    axes[2].set_title(f"Output: Optical Flow\nEnergy: {metrics['Flow Energy (Avg Mag)']}", fontsize=12)
    axes[2].axis("off")
    
    # Issue #5: Correct Title Naming
    plt.suptitle(f"Frame-Level Motion–Appearance Disentanglement Verification\nMovement Detected: {metrics['Flow Sparsity (Move %)']}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ==============================
# MAIN PROCESSING
# ==============================
def extract_frame_difference(frames):
    """
    Computes absolute difference between consecutive frames.
    Input: List of BGR frames
    Output: List of Grayscale Difference Frames
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    diffs = []
    # Pad first frame with black/zeros to maintain length
    diffs.append(np.zeros_like(gray[0]))
    
    for i in range(1, len(gray)):
        diff = cv2.absdiff(gray[i], gray[i-1])
        diffs.append(diff)
    return diffs

def extract_optical_flow(frames):
    """
    Computes dense optical flow.
    Input: List of BGR frames
    Output: List of HSV Visualization Frames (BGR format for saving)
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    flow_vis_frames = []
    
    # Pad first frame
    h, w = gray[0].shape
    flow_vis_frames.append(np.zeros((h, w, 3), dtype=np.uint8))
    
    prev = gray[0]
    for i in range(1, len(gray)):
        curr = gray[i]
        # Farneback Optical Flow
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Visualize
        vis = visualize_flow(flow)
        flow_vis_frames.append(vis)
        
        prev = curr
    return flow_vis_frames

def process_all():
    print(f"Scanning {INPUT_ROOT} for videos...")
    # Find all MP4/AVI/MOV files recursively
    files = []
    for ext in ["*.mp4", "*.avi", "*.mov"]:
        files.extend(glob.glob(os.path.join(INPUT_ROOT, "**", ext), recursive=True))
        
    if not files: 
        print("❌ No video files found in preprocessed_videos.")
        return
    
    print(f"Processing {len(files)} videos...")

    for i, f_path in enumerate(tqdm(files)):
        try:
            # 1. Read Video
            frames = read_video_frames(f_path)
            if not frames:
                print(f"⚠️ Failed to read {f_path}")
                continue
            
            # Paths
            rel_path = os.path.relpath(f_path, INPUT_ROOT)
            base_dir = os.path.dirname(os.path.join(OUTPUT_ROOT, rel_path))
            base_name = os.path.splitext(os.path.basename(f_path))[0]
            
            os.makedirs(base_dir, exist_ok=True)
            
            # --- EXTRACT ---
            # Returns list of images (numpy arrays)
            motion_diff = extract_frame_difference(frames)
            motion_flow = extract_optical_flow(frames)
            
            # --- SAVE VIDEO FILES ---
            # Save Frame Difference as Grayscale Video
            save_video(motion_diff, os.path.join(base_dir, f"{base_name}_diff.mp4"), fps=10)
            
            # Save Optical Flow as RGB (HSV-Mapped) Video
            save_video(motion_flow, os.path.join(base_dir, f"{base_name}_flow.mp4"), fps=10)
            
            # Save Original Appearance (just copy or rewrite? Let's rewrite just to be safe and uniform)
            # Or just rely on input? User task implies keeping the outputs here.
            # Let's save the frames we read as the "appearance" stream to ensure sync.
            save_video(frames, os.path.join(base_dir, f"{base_name}_appearance.mp4"), fps=10)

        except Exception as e:
            print(f"Error {f_path}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n✅ Processing Complete. Check outputs in: {os.path.abspath(OUTPUT_ROOT)}")

if __name__ == "__main__":
    process_all()
