import os
import cv2
import numpy as np
from tqdm import tqdm
import gc
import psutil
import shutil
from scipy.ndimage import map_coordinates, gaussian_filter

# ===============================
# CONFIGURATION
# ===============================
INPUT_DIR = "preprocessed_videos"
OUTPUT_DIR = "aug--folder"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# AUGMENTATION FUNCTIONS
# ===============================
def elastic_transform(image, alpha=50, sigma=5, random_state=None):
    """Elastic deformation of images"""
    if random_state is None:
        random_state = np.random.RandomState(None)
    
    shape = image.shape
    dx = gaussian_filter((random_state.rand(*shape[:2]) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((random_state.rand(*shape[:2]) * 2 - 1), sigma) * alpha
    
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y+dy, (-1, 1)), np.reshape(x+dx, (-1, 1))
    
    if len(shape) == 3:
        result = np.zeros_like(image)
        for i in range(shape[2]):
            result[:,:,i] = map_coordinates(image[:,:,i], indices, order=1, mode='reflect').reshape(shape[:2])
        return result
    else:
        return map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)

def multiply_brightness(image, factor=1.2):
    """Multiply pixel values by a factor"""
    result = image.astype(np.float32) * factor
    return np.clip(result, 0, 255).astype(np.uint8)

def invert_color(image):
    """Invert all pixel values"""
    return 255 - image

def apply_superpixel(image, n_segments=100, p_replace=0.3):
    """Simple superpixel effect using color quantization"""
    # Simplified version - use color quantization
    h, w = image.shape[:2]
    
    # Resize down and up for pixelation effect
    small_h, small_w = max(1, h // 10), max(1, w // 10)
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Blend with original
    if np.random.random() < p_replace:
        alpha = np.random.uniform(0.3, 0.7)
        return cv2.addWeighted(image, 1-alpha, pixelated, alpha, 0)
    return image

def piecewise_affine(image, displacement=10):
    """Apply piecewise affine transformation"""
    h, w = image.shape[:2]
    
    # Create random displacement field
    dx = np.random.uniform(-displacement, displacement, (h, w)).astype(np.float32)
    dy = np.random.uniform(-displacement, displacement, (h, w)).astype(np.float32)
    
    # Create meshgrid
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    
    # Remap
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def random_rotate(image, max_degrees=10):
    """Randomly rotate image"""
    h, w = image.shape[:2]
    angle = np.random.uniform(-max_degrees, max_degrees)
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def horizontal_flip(image):
    """Flip image horizontally"""
    return cv2.flip(image, 1)

# ===============================
# AUGMENTATION SEQUENCES
# ===============================
def augment_seq1(frame):
    """Main augmentation: Elastic + Multiply + Invert + Superpixel + Affine"""
    if np.random.random() < 0.5:
        frame = elastic_transform(frame, alpha=50, sigma=5)
    if np.random.random() < 0.5:
        frame = multiply_brightness(frame, factor=1.2)
    if np.random.random() < 0.5:
        frame = invert_color(frame)
    if np.random.random() < 0.5:
        frame = apply_superpixel(frame, n_segments=100, p_replace=0.3)
    if np.random.random() < 0.5:
        frame = piecewise_affine(frame, displacement=10)
    return frame

def augment_seq2(frame):
    """Geometric augmentation: Rotate + Flip + Affine"""
    if np.random.random() < 0.5:
        frame = random_rotate(frame, max_degrees=10)
    if np.random.random() < 0.5:
        frame = horizontal_flip(frame)
    if np.random.random() < 0.5:
        frame = piecewise_affine(frame, displacement=15)
    return frame

def augment_seq3(frame):
    """Color augmentation: Multiply + Invert + Superpixel"""
    if np.random.random() < 0.5:
        frame = multiply_brightness(frame, factor=0.8)
    if np.random.random() < 0.5:
        frame = invert_color(frame)
    if np.random.random() < 0.5:
        frame = apply_superpixel(frame, n_segments=80, p_replace=0.4)
    return frame

def augment_seq4(frame):
    """Deformation augmentation: Elastic + Affine"""
    if np.random.random() < 0.5:
        frame = elastic_transform(frame, alpha=60, sigma=6)
    if np.random.random() < 0.5:
        frame = piecewise_affine(frame, displacement=12)
    return frame

AUGMENTATION_SEQUENCES = [
    ("aug1", augment_seq1),
    ("aug2", augment_seq2),
    ("aug3", augment_seq3),
    ("aug4", augment_seq4)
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
        return 10
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else 10

def augment_video(video_path, save_path, augment_func, fps):
    """Apply augmentation to a video frame-by-frame"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open: {video_path}")
        return False
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Determine codec
    ext = os.path.splitext(save_path)[1].lower()
    if ext in [".mp4", ".mov"]:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    elif ext == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    else:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"❌ Failed to init writer: {save_path}")
        cap.release()
        return False
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Apply augmentation
            aug_frame = augment_func(frame)
            
            # Ensure uint8
            if aug_frame.dtype != np.uint8:
                aug_frame = np.clip(aug_frame, 0, 255).astype(np.uint8)
            
            writer.write(aug_frame)
        
        cap.release()
        writer.release()
        return True
    
    except Exception as e:
        print(f"❌ Augmentation error: {e}")
        cap.release()
        writer.release()
        return False

def copy_original_video(video_path, output_path):
    """Copy original video"""
    try:
        shutil.copy2(video_path, output_path)
        return True
    except Exception as e:
        print(f"❌ Copy failed: {e}")
        return False

# ===============================
# MAIN PROCESSING
# ===============================
def process_dataset(input_root, output_root):
    """Process all videos"""
    print(f"\n📂 Processing: {input_root}")
    
    total_videos = 0
    successful_copies = 0
    successful_augs = {name: 0 for name, _ in AUGMENTATION_SEQUENCES}
    
    for category in sorted(os.listdir(input_root)):
        category_path = os.path.join(input_root, category)
        if not os.path.isdir(category_path):
            continue
        
        print(f"\n📁 {category}")
        
        for species in sorted(os.listdir(category_path)):
            species_path = os.path.join(category_path, species)
            if not os.path.isdir(species_path):
                continue
            
            output_species_dir = os.path.join(output_root, category, species)
            os.makedirs(output_species_dir, exist_ok=True)
            
            videos = [v for v in os.listdir(species_path) 
                     if v.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
            videos.sort()
            
            print(f"  🐾 {species} ({len(videos)} videos)")
            
            for i, video in enumerate(tqdm(videos, desc=f"  {species}")):
                video_path = os.path.join(species_path, video)
                video_name = os.path.splitext(video)[0]
                video_ext = os.path.splitext(video)[1]
                total_videos += 1
                
                fps = get_video_fps(video_path)
                
                try:
                    # Copy original
                    original_save = os.path.join(output_species_dir, video)
                    if not os.path.exists(original_save):
                        if copy_original_video(video_path, original_save):
                            successful_copies += 1
                    else:
                        successful_copies += 1
                    
                    # Create augmented versions
                    for aug_name, aug_func in AUGMENTATION_SEQUENCES:
                        save_path = os.path.join(output_species_dir, f"{video_name}_{aug_name}{video_ext}")
                        
                        if os.path.exists(save_path):
                            successful_augs[aug_name] += 1
                            continue
                        
                        if augment_video(video_path, save_path, aug_func, fps):
                            successful_augs[aug_name] += 1
                    
                    if i % 5 == 0:
                        gc.collect()
                
                except Exception as e:
                    print(f"    ❌ Error: {video}: {e}")
                    gc.collect()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total videos: {total_videos}")
    print(f"Originals copied: {successful_copies}/{total_videos}")
    for aug_name, count in successful_augs.items():
        print(f"{aug_name}: {count}/{total_videos}")
    print("="*60)

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    print("="*60)
    print("VIDEO AUGMENTATION (OpenCV-based)")
    print("="*60)
    print(f"Input: {INPUT_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print("\nAugmentations:")
    print("  1. Elastic Transformation")
    print("  2. Multiply Brightness")
    print("  3. Invert Color")
    print("  4. Superpixel Effect")
    print("  5. Piecewise Affine Transform")
    print("  6. Random Rotation")
    print("  7. Horizontal Flip")
    print("="*60)
    
    if not os.path.exists(INPUT_DIR):
        print(f"\n❌ ERROR: {INPUT_DIR} not found")
        exit(1)
    
    process_dataset(INPUT_DIR, OUTPUT_DIR)
    
    print("\n✅ Complete!")
    print(f"📁 Saved to: {os.path.abspath(OUTPUT_DIR)}")
