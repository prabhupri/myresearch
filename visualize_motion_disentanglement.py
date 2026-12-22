import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================
# CONFIGURATION
# ==============================
INPUT_ROOT = "aug--folder"  # Source of original videos
VISUALIZATION_DIR = "motion_disentanglement_visualizations"
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

# ==============================
# MOTION EXTRACTION HELPERS
# ==============================
def read_video_frames(video_path, max_frames=None):
    """Reads all frames from a video file. Returns list of BGR numpy arrays."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: 
            break
        frames.append(frame)
        if max_frames and frame_count >= max_frames - 1:
            break
        frame_count += 1
    cap.release()
    return frames

def extract_frame_difference_single_frame(frames, frame_idx=10):
    """
    Extracts frame difference for a single frame (comparing with previous frame).
    Returns the difference image.
    """
    if len(frames) <= 1 or frame_idx >= len(frames) or frame_idx <= 0:
        # If frame_idx is 0 or invalid, return zeros
        if len(frames) > 0:
            h, w = frames[0].shape[:2]
            return np.zeros((h, w), dtype=np.uint8)
        return None
    
    # Convert to grayscale
    gray_prev = cv2.cvtColor(frames[frame_idx-1], cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY)
    
    # Compute absolute difference
    diff = cv2.absdiff(gray_curr, gray_prev)
    return diff

def extract_optical_flow_single_frame(frames, frame_idx=10):
    """
    Extracts optical flow for a single frame (between current and previous frame).
    Returns the flow visualization.
    """
    if len(frames) <= 1 or frame_idx >= len(frames) or frame_idx <= 0:
        # If frame_idx is 0 or invalid, return zeros
        if len(frames) > 0:
            h, w = frames[0].shape[:2]
            return np.zeros((h, w, 3), dtype=np.uint8)
        return None
    
    # Convert to grayscale
    gray_prev = cv2.cvtColor(frames[frame_idx-1], cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY)
    
    # Calculate optical flow
    flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, flow=None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    
    # Visualize flow
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    
    return flow_vis

def visualize_motion_disentanglement_single_frame(video_path, frame_idx=10):
    """
    Creates a visualization showing appearance, frame difference, and optical flow for a single frame.
    """
    print(f"🔍 Analyzing video: {os.path.basename(video_path)} (frame {frame_idx})")
    
    # Load frames
    frames = read_video_frames(video_path, max_frames=frame_idx+1)
    if not frames:
        print(f"❌ Failed to load frames from: {video_path}")
        return None
    
    if frame_idx >= len(frames):
        print(f"⚠️ Frame index {frame_idx} exceeds video length ({len(frames)} frames)")
        frame_idx = min(frame_idx, len(frames)-1)
    
    # Extract the specific frame
    original_frame = frames[frame_idx]
    
    # Extract motion features for this frame
    diff_frame = extract_frame_difference_single_frame(frames, frame_idx)
    flow_frame = extract_optical_flow_single_frame(frames, frame_idx)
    
    if diff_frame is None or flow_frame is None:
        print(f"❌ Failed to extract motion features for frame {frame_idx}")
        return None
    
    # Convert BGR to RGB for original frame
    original_rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'Motion Disentanglement Analysis - {os.path.basename(video_path)} (Frame {frame_idx})', 
                 fontsize=16, fontweight='bold')
    
    # 1. Original Appearance
    axes[0].imshow(original_rgb)
    axes[0].set_title('Appearance (RGB)', fontweight='bold', fontsize=12)
    axes[0].axis('off')
    
    # 2. Frame Difference (Motion)
    axes[1].imshow(diff_frame, cmap='inferno')
    axes[1].set_title('Frame Difference (Motion)', fontweight='bold', fontsize=12)
    axes[1].axis('off')
    
    # 3. Optical Flow (Motion Vectors)
    axes[2].imshow(flow_frame)
    axes[2].set_title('Optical Flow (Motion Vectors)', fontweight='bold', fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # Save visualization
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    save_path = os.path.join(VISUALIZATION_DIR, f"{video_name}_frame_{frame_idx}_motion_disentanglement.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved motion disentanglement visualization: {os.path.basename(save_path)}")
    return save_path

def create_detailed_motion_analysis(video_path, frame_idx=10):
    """
    Create detailed analysis plots showing various aspects of motion extraction.
    """
    # Load frames
    frames = read_video_frames(video_path, max_frames=frame_idx+1)
    if not frames or frame_idx >= len(frames):
        return
    
    original_frame = frames[frame_idx]
    
    # Get previous frame for comparison
    prev_frame = frames[max(0, frame_idx-1)]
    
    # Extract motion features
    diff_frame = extract_frame_difference_single_frame(frames, frame_idx)
    flow_frame = extract_optical_flow_single_frame(frames, frame_idx)
    
    # Convert to RGB
    original_rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
    prev_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
    
    # Create detailed analysis
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Detailed Motion Analysis - {os.path.basename(video_path)} (Frame {frame_idx})', 
                 fontsize=16, fontweight='bold')
    
    # Row 1: Original frames
    axes[0, 0].imshow(prev_rgb)
    axes[0, 0].set_title(f'Previous Frame ({frame_idx-1})', fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(original_rgb)
    axes[0, 1].set_title(f'Current Frame ({frame_idx})', fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(diff_frame, cmap='inferno')
    axes[0, 2].set_title('Frame Difference (Δ)', fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Motion analysis
    axes[1, 0].imshow(original_rgb)
    axes[1, 0].set_title('Current Frame (Reference)', fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(flow_frame)
    axes[1, 1].set_title('Optical Flow Visualization', fontweight='bold')
    axes[1, 1].axis('off')
    
    # Show just the magnitude of flow as a separate view
    gray_prev = cv2.cvtColor(frames[max(0, frame_idx-1)], cv2.COLOR_BGR2GRAY)
    gray_curr = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, flow=None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    axes[1, 2].imshow(mag, cmap='viridis')
    axes[1, 2].set_title('Flow Magnitude', fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    # Save detailed analysis
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    save_path = os.path.join(VISUALIZATION_DIR, f"{video_name}_frame_{frame_idx}_detailed_motion_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved detailed motion analysis: {os.path.basename(save_path)}")
    return save_path

def find_sample_video(input_root, category="Wild", species="AsianElephant", video_name="1.mp4"):
    """
    Find a sample video to analyze.
    """
    sample_path = os.path.join(input_root, category, species, video_name)
    if os.path.exists(sample_path):
        return sample_path
    
    # If the specific video doesn't exist, find any video
    for root, dirs, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith(('.mp4', '.avi', '.mov')):
                return os.path.join(root, file)
    
    return None

def main():
    """
    Main function - visualize motion disentanglement for a sample video.
    """
    print("="*60)
    print("MOTION DISENTANGLEMENT VISUALIZATION TOOL")
    print("="*60)
    
    # Check directories exist
    if not os.path.exists(INPUT_ROOT):
        print(f"❌ Input directory not found: {INPUT_ROOT}")
        print("Please ensure the aug--folder exists with processed videos.")
        return
    
    # Find a sample video (you can customize these)
    sample_video = find_sample_video(INPUT_ROOT, "Wild", "AsianElephant", "1.mp4")
    
    if not sample_video:
        print(f"❌ No video files found in {INPUT_ROOT}")
        return
    
    print(f"Sample video: {os.path.relpath(sample_video, INPUT_ROOT)}")
    print("Change category/species/video_name in find_sample_video() to visualize different videos.")
    print("="*60)
    
    # Visualize motion disentanglement for a single frame
    main_viz_path = visualize_motion_disentanglement_single_frame(sample_video, frame_idx=10)
    
    if main_viz_path:
        # Create detailed analysis
        detailed_viz_path = create_detailed_motion_analysis(sample_video, frame_idx=10)
    
    print(f"\n✅ Motion disentanglement visualization complete!")
    print(f"📁 Results saved to: {os.path.abspath(VISUALIZATION_DIR)}")
    print(f"📎 Main visualization: {os.path.basename(main_viz_path) if main_viz_path else 'Failed'}")
    print(f"📎 Detailed analysis: {os.path.basename(detailed_viz_path) if 'detailed_viz_path' in locals() and detailed_viz_path else 'Failed'}")

if __name__ == "__main__":
    main()