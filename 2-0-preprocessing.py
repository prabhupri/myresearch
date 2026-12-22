import os
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from tqdm import tqdm
import psutil
import gc
from PIL import Image
import random
import matplotlib.pyplot as plt

# ===============================
# CONFIGURATION
# ===============================
WILD_PATH = r"D:\Animals dataset\Video\Wild"
DOMESTIC_PATH = r"D:\Animals dataset\Video\Domestic"

OUTPUT_DIR = "preprocessed_videos"
VISUALIZATION_DIR = "preprocessing_visualizations"

TARGET_SIZE = (224, 224)
TARGET_FPS = 10
MAX_FRAMES = 32

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

# ===============================
# VISUALIZATION HELPERS
# ===============================
def visualize_preprocessing_stages(original_frame: np.ndarray, 
                                 denoised_frame: np.ndarray,
                                 enhanced_frame: np.ndarray,
                                 resized_frame: np.ndarray,
                                 video_name: str,
                                 frame_idx: int):
    """
    Create comprehensive visualization showing all preprocessing stages.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{video_name} - Frame {frame_idx}: Preprocessing Pipeline', fontsize=16, fontweight='bold')
    
    # Convert BGR to RGB for matplotlib display
    original_rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
    denoised_rgb = cv2.cvtColor(denoised_frame, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
    resized_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    
    # Stage 1: Original
    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title('1. Original Frame', fontweight='bold')
    axes[0, 0].axis('off')
    
    # Stage 2: After Denoising
    axes[0, 1].imshow(denoised_rgb)
    axes[0, 1].set_title('2. After Gaussian Blur (Denoising)', fontweight='bold')
    axes[0, 1].axis('off')
    
    # Stage 3: After CLAHE
    axes[1, 0].imshow(enhanced_rgb)
    axes[1, 0].set_title('3. After CLAHE (Contrast Enhancement)', fontweight='bold')
    axes[1, 0].axis('off')
    
    # Stage 4: After Resize
    axes[1, 1].imshow(resized_rgb)
    axes[1, 1].set_title(f'4. After Resize {TARGET_SIZE}', fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    # Save visualization
    viz_filename = f"{video_name}_frame_{frame_idx:03d}_preprocessing.png"
    viz_path = os.path.join(VISUALIZATION_DIR, viz_filename)
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  📊 Saved visualization: {viz_filename}")

def visualize_histograms(original_frame: np.ndarray,
                        enhanced_frame: np.ndarray,
                        video_name: str,
                        frame_idx: int):
    """
    Create histogram comparison showing contrast enhancement effect.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f'{video_name} - Frame {frame_idx}: Histogram Analysis', fontsize=14)
    
    # Convert to grayscale for histogram analysis
    original_gray = cv2.cvtColor(original_frame, cv2.COLOR_BGR2GRAY)
    enhanced_gray = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2GRAY)
    
    # Original histogram
    axes[0].hist(original_gray.ravel(), bins=256, range=[0, 256], alpha=0.7, color='blue')
    axes[0].set_title('Original Frame - Grayscale Histogram')
    axes[0].set_xlabel('Pixel Intensity')
    axes[0].set_ylabel('Frequency')
    axes[0].grid(True, alpha=0.3)
    
    # Enhanced histogram
    axes[1].hist(enhanced_gray.ravel(), bins=256, range=[0, 256], alpha=0.7, color='red')
    axes[1].set_title('After CLAHE - Grayscale Histogram')
    axes[1].set_xlabel('Pixel Intensity')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save histogram visualization
    hist_filename = f"{video_name}_frame_{frame_idx:03d}_histogram.png"
    hist_path = os.path.join(VISUALIZATION_DIR, hist_filename)
    plt.savefig(hist_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  📈 Saved histogram: {hist_filename}")

# ===============================
# PREPROCESSING OPS
# ===============================
def apply_advanced_preprocessing_with_visualization(frame: np.ndarray, 
                                                   video_name: str,
                                                   frame_idx: int) -> np.ndarray:
    """
    Applies Gaussian Blur (Denoising) and CLAHE (Contrast Enhancement) with visualization.
    Expects BGR frame.
    """
    # Store original for visualization
    original_frame = frame.copy()
    
    # 1. Denoise with Gaussian Blur
    # Kernel size (3,3) is mild enough to remove sensor noise without blurring edges too much
    denoised = cv2.GaussianBlur(frame, (3, 3), 0)
    
    # 2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # We apply it on the L channel of LAB color space to verify brightness w/o shifting colors
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    
    # For visualization, we'll create a dummy resized frame
    resized_dummy = cv2.resize(enhanced, TARGET_SIZE)
    
    # Create comprehensive visualization
    visualize_preprocessing_stages(original_frame, denoised, enhanced, resized_dummy, video_name, frame_idx)
    visualize_histograms(original_frame, enhanced, video_name, frame_idx)
    
    return enhanced

# ===============================
# MEMORY MONITORING
# ===============================
def print_memory_usage(prefix=""):
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"{prefix}Memory usage: {memory_mb:.1f} MB")

# ===============================
# VIDEO PREPROCESSING
# ===============================
def get_fourcc(extension: str):
    ext = extension.lower()
    if ext == ".mp4" or ext == ".mov":
        return cv2.VideoWriter_fourcc(*'mp4v')
    elif ext == ".avi":
        return cv2.VideoWriter_fourcc(*'MJPG')
    else:
        return cv2.VideoWriter_fourcc(*'mp4v')

# ===============================
# VIDEO PREPROCESSING
# ===============================
def preprocess_video(video_path: str, save_path: str) -> bool:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {video_path}")
        return False

    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if input_fps <= 0: input_fps = 30 # Fallback

    ext = os.path.splitext(save_path)[1]
    fourcc = get_fourcc(ext)
    
    # Initialize Video Writer
    writer = cv2.VideoWriter(save_path, fourcc, TARGET_FPS, TARGET_SIZE)
    
    if not writer.isOpened():
        print(f"❌ Failed to init VideoWriter: {save_path}")
        cap.release()
        return False

    skip = max(1, int(round(input_fps / TARGET_FPS)))

    # Random temporal offset (prevents bias)
    start_offset = random.randint(0, skip - 1)

    frames_written = 0
    frame_idx = 0

    # Decide augmentation ONCE per clip
    # apply_aug = clip_augmentation # REMOVED
    
    last_frame_bgr = None

    while frames_written < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx >= start_offset and (frame_idx - start_offset) % skip == 0:
            # Apply Preprocessing (Blur + CLAHE) with visualization
            processed_frame = apply_advanced_preprocessing_with_visualization(frame, os.path.basename(video_path), frames_written + 1)

            # Resize using OpenCV (more efficient than PIL switch)
            # TARGET_SIZE is (224, 224)
            processed_frame = cv2.resize(processed_frame, TARGET_SIZE)
            
            writer.write(processed_frame)
            last_frame_bgr = processed_frame
            frames_written += 1

        frame_idx += 1

    cap.release()

    if frames_written == 0:
        print(f"⚠️ No frames extracted: {video_path}")
        writer.release()
        # Clean up empty file if created
        if os.path.exists(save_path):
            os.remove(save_path)
        return False

    # Pad if video is too short
    if frames_written < MAX_FRAMES and last_frame_bgr is not None:
        while frames_written < MAX_FRAMES:
            writer.write(last_frame_bgr)
            frames_written += 1

    writer.release()
    return True

# ===============================
# DATASET PROCESSING
# ===============================
def process_dataset(root_path: str, label: str):
    print(f"\n📂 Processing {label} videos...")

    for species in os.listdir(root_path):
        species_path = os.path.join(root_path, species)
        if not os.path.isdir(species_path):
            continue

        save_dir = os.path.join(OUTPUT_DIR, label, species)
        os.makedirs(save_dir, exist_ok=True)

        videos = [
            v for v in os.listdir(species_path)
            if v.lower().endswith((".mp4", ".avi", ".mov"))
        ]

        for i, video in enumerate(tqdm(videos, desc=species)):
            if i % 5 == 0:
                print_memory_usage(f"[{label}/{species}] ")

            video_path = os.path.join(species_path, video)
            name = os.path.splitext(video)[0]
            
            print(f"\n🎬 Processing: {video} (Frame sampling visualization enabled)")

            try:
                # Use original extension
                ext = os.path.splitext(video)[1]
                save_path = os.path.join(save_dir, name + ext)
                
                success = preprocess_video(video_path, save_path)
                
                gc.collect()

            except Exception as e:
                print(f"❌ Error processing {video}: {e}")
                gc.collect()

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    process_dataset(WILD_PATH, "Wild")
    process_dataset(DOMESTIC_PATH, "Domestic")

    print("\n✅ Video preprocessing complete.")
    print(f"📁 Saved to: {os.path.abspath(OUTPUT_DIR)}")
