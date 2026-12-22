import os
import cv2
import numpy as np
from vidaug import augmentors as va
from tqdm import tqdm
import gc
import psutil
import shutil

# ===============================
# CONFIGURATION
# ===============================
INPUT_DIR = "preprocessed_videos"  # Read from preprocessed videos
OUTPUT_DIR = "aug--folder"  # Store augmented videos
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Augmentation probability
AUGMENTATION_PROBABILITY = 0.5

# ===============================
# AUGMENTATION PIPELINE
# ===============================
sometimes = lambda aug: va.Sometimes(AUGMENTATION_PROBABILITY, aug)

# Define augmentation sequence with requested augmentations
seq = va.Sequential([
      va.InvertColor(), 
])

# Additional augmentation variants for more diversity
seq_geometric = va.Sequential([
    va.PiecewiseAffineTransform(displacement=15, displacement_kernel=5, displacement_magnification=2)
])

seq_color = va.Sequential([
    va.Multiply(value=1.2),              # Brightness multiplier (single value)
    va.Add(value=-40)                    # Add constant (single value)
   # va.GammaCorrection(gamma=1.1)         # Gamma correction (single value)
])

seq_deformation = va.Sequential([
    va.ElasticTransformation(alpha=60, sigma=6)
])

# List of augmentation sequences for iteration
AUGMENTATION_SEQUENCES = [
    ("aug1", seq),
    ("aug2", seq_geometric),
    ("aug3", seq_color),
    ("aug4", seq_deformation)
]

# ===============================
# HELPER FUNCTIONS
# ===============================
def print_memory_usage(prefix=""):
    """Monitor memory usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"{prefix}Memory usage: {memory_mb:.1f} MB")

def get_video_fps(video_path):
    """Get the FPS of a video file"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 10  # Default fallback
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else 10

def load_video_as_frames(video_path):
    """
    Load video as a list of numpy arrays (frames).
    Returns list of frames in RGB format as uint8.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {video_path}")
        return None
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB (vidaug expects RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Ensure uint8 dtype
        frame_rgb = frame_rgb.astype(np.uint8)
        frames.append(frame_rgb)
    
    cap.release()
    
    if len(frames) == 0:
        print(f"⚠️ No frames loaded from: {video_path}")
        return None
    
    return frames

def save_frames_as_video(frames, save_path, fps=10):
    """
    Save list of frames as video.
    Expects frames in RGB format.
    """
    if not frames or len(frames) == 0:
        print(f"⚠️ No frames to save for: {save_path}")
        return False
    
    # Get frame dimensions from first frame
    first_frame = frames[0]
    
    # Handle different data types from vidaug (may return float64)
    if first_frame.dtype != np.uint8:
        # Convert from float [0, 1] or other ranges to uint8 [0, 255]
        if first_frame.max() <= 1.0:
            first_frame = (first_frame * 255).astype(np.uint8)
        else:
            first_frame = np.clip(first_frame, 0, 255).astype(np.uint8)
    
    height, width = first_frame.shape[:2]
    
    # Determine codec based on extension
    ext = os.path.splitext(save_path)[1].lower()
    if ext == ".mp4" or ext == ".mov":
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    elif ext == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    else:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        print(f"❌ Failed to initialize VideoWriter: {save_path}")
        return False
    
    for frame in frames:
        # Ensure frame is uint8
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        
        # Convert RGB back to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)
    
    writer.release()
    return True

# ===============================
# AUGMENTATION PROCESSING
# ===============================
def augment_video(video_path, save_path, augmentation_seq, fps):
    """
    Apply augmentation to a video and save result.
    """
    # Load video as frames
    frames = load_video_as_frames(video_path)
    if frames is None:
        return False
    
    try:
        # Apply augmentation
        frames_aug = augmentation_seq(frames)
        
        # Convert augmented frames to proper format
        # vidaug may return different types, ensure all are uint8 numpy arrays
        frames_processed = []
        for frame in frames_aug:
            # Convert to numpy array if needed
            if not isinstance(frame, np.ndarray):
                frame = np.array(frame)
            
            # Handle different dtypes
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                # If normalized [0, 1]
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
            elif frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            
            frames_processed.append(frame)
        
        # Save augmented video
        success = save_frames_as_video(frames_processed, save_path, fps=fps)
        
        # Explicit cleanup
        del frames
        del frames_aug
        del frames_processed
        gc.collect()
        
        return success
    
    except Exception as e:
        print(f"❌ Augmentation failed for {video_path}: {e}")
        # Cleanup on error
        if 'frames' in locals():
            del frames
        if 'frames_aug' in locals():
            del frames_aug
        gc.collect()
        return False

def copy_original_video(video_path, output_path):
    """
    Copy original video to output directory.
    """
    try:
        shutil.copy2(video_path, output_path)
        return True
    except Exception as e:
        print(f"❌ Failed to copy original video: {e}")
        return False

def process_dataset(input_root, output_root):
    """
    Process all videos in the dataset.
    Copies original and creates multiple augmented versions per video.
    """
    print(f"\n📂 Processing videos from: {input_root}")
    
    total_videos = 0
    successful_copies = 0
    successful_augs = {name: 0 for name, _ in AUGMENTATION_SEQUENCES}
    
    # Iterate through category folders (Wild/Domestic)
    for category in sorted(os.listdir(input_root)):
        category_path = os.path.join(input_root, category)
        if not os.path.isdir(category_path):
            continue
        
        print(f"\n📁 Category: {category}")
        
        # Iterate through species folders
        for species in sorted(os.listdir(category_path)):
            species_path = os.path.join(category_path, species)
            if not os.path.isdir(species_path):
                continue
            
            # Create output directory
            output_species_dir = os.path.join(output_root, category, species)
            os.makedirs(output_species_dir, exist_ok=True)
            
            # Get all video files
            videos = [
                v for v in os.listdir(species_path)
                if v.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".flv"))
            ]
            videos.sort()
            
            print(f"\n  🐾 Species: {species} ({len(videos)} videos)")
            
            for i, video in enumerate(tqdm(videos, desc=f"  {species}")):
                if i % 10 == 0:
                    print_memory_usage(f"    [{category}/{species}] ")
                
                video_path = os.path.join(species_path, video)
                video_name = os.path.splitext(video)[0]
                video_ext = os.path.splitext(video)[1]
                total_videos += 1
                
                # Get original video FPS
                fps = get_video_fps(video_path)
                
                try:
                    # 1. COPY ORIGINAL VIDEO FIRST
                    original_save_path = os.path.join(output_species_dir, video)
                    if not os.path.exists(original_save_path):
                        success = copy_original_video(video_path, original_save_path)
                        if success:
                            successful_copies += 1
                            # print(f"    ✅ Copied original: {video}")
                        else:
                            print(f"    ❌ Failed to copy original: {video}")
                    else:
                        successful_copies += 1  # Already exists, count as success
                    
                    # 2. CREATE AUGMENTED VERSIONS
                    for aug_name, aug_seq in AUGMENTATION_SEQUENCES:
                        save_path = os.path.join(output_species_dir, f"{video_name}_{aug_name}{video_ext}")
                        
                        # Skip if already exists
                        if os.path.exists(save_path):
                            successful_augs[aug_name] += 1
                            continue
                        
                        success = augment_video(video_path, save_path, aug_seq, fps)
                        if success:
                            successful_augs[aug_name] += 1
                            # print(f"    ✅ Created {aug_name}: {os.path.basename(save_path)}")
                        else:
                            print(f"    ❌ Failed {aug_name} for: {video}")
                    
                    # Periodic cleanup
                    if i % 5 == 0:
                        gc.collect()
                
                except Exception as e:
                    print(f"    ❌ Error processing {video}: {e}")
                    gc.collect()
                    continue
    
    # Print summary
    print("\n" + "="*60)
    print("PROCESSING SUMMARY")
    print("="*60)
    print(f"Total videos found: {total_videos}")
    print(f"Original videos copied: {successful_copies}/{total_videos}")
    for aug_name, count in successful_augs.items():
        print(f"{aug_name} videos created: {count}/{total_videos}")
    print("="*60)

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    print("="*60)
    print("VIDEO AUGMENTATION PIPELINE")
    print("="*60)
    print(f"\nInput: {INPUT_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"\nAugmentations:")
    print("  1. Elastic Transformation")
    print("  2. Multiply (Brightness)")
    print("  3. Invert Color")
    print("  4. Superpixel")
    print("  5. Piecewise Affine Transform")
    print(f"\nFor each video:")
    print(f"  - Copy original (preserves original name)")
    print(f"  - Create 4 augmented versions (originalname_aug1, _aug2, etc.)")
    print("="*60)
    
    # Verify input directory exists
    if not os.path.exists(INPUT_DIR):
        print(f"\n❌ ERROR: Input directory not found: {INPUT_DIR}")
        print("Please ensure the preprocessed_videos folder exists.")
        exit(1)
    
    process_dataset(INPUT_DIR, OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("✅ Video augmentation complete!")
    print(f"📁 Saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("="*60)