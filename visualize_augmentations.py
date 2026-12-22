import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from vidaug import augmentors as va

# ===============================
# CONFIGURATION
# ===============================
INPUT_DIR = "preprocessed_videos"  # Source of original videos
AUGMENTED_DIR = "aug--folder"      # Source of augmented videos
VISUALIZATION_DIR = "augmentation_visualizations"
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

# Same augmentation sequences as in 2-1-videaug.py
AUGMENTATION_SEQUENCES = [
    ("aug1", va.Sequential([va.InvertColor()])),
    ("aug2", va.Sequential([va.PiecewiseAffineTransform(displacement=3, displacement_kernel=4, displacement_magnification=2)])),
    ("aug3", va.Sequential([va.Multiply(value=1.2), va.Add(value=-40)])),
    ("aug4", va.Sequential([va.ElasticTransformation(alpha=30, sigma=6)]))
]

# ===============================
# HELPER FUNCTIONS
# ===============================
def load_single_frame(video_path, frame_index=10):
    """
    Load a specific frame from video (default: 10th frame).
    Returns frame in RGB format.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open video: {video_path}")
        return None
    
    # Seek to desired frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"⚠️ Failed to read frame {frame_index} from: {video_path}")
        return None
    
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb.astype(np.uint8)

def apply_augmentation_to_frame(frame, augmentation_seq):
    """
    Apply augmentation sequence to a single frame.
    Expects and returns RGB frame as numpy array.
    """
    # vidaug expects list of frames
    frames_list = [frame]
    try:
        augmented_frames = augmentation_seq(frames_list)
        # Return first (and only) frame
        return augmented_frames[0]
    except Exception as e:
        print(f"❌ Augmentation failed: {e}")
        return frame  # Return original on failure

def create_augmentation_comparison_plot(original_frame, augmented_frames, aug_names, video_name):
    """
    Create a comprehensive plot showing original and all augmentations.
    """
    # Total plots: 1 original + 4 augmentations = 5 plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Augmentation Visualization - {video_name}', fontsize=16, fontweight='bold')
    
    # Flatten axes for easier indexing
    axes_flat = axes.flatten()
    
    # 1. Original frame (top-left)
    axes_flat[0].imshow(original_frame)
    axes_flat[0].set_title('Original Frame', fontweight='bold', fontsize=12)
    axes_flat[0].axis('off')
    
    # 2-5. Augmented frames
    for i, (aug_name, aug_frame) in enumerate(zip(aug_names, augmented_frames)):
        axes_flat[i+1].imshow(aug_frame)
        axes_flat[i+1].set_title(f'{aug_name}', fontweight='bold', fontsize=12)
        axes_flat[i+1].axis('off')
    
    # Hide the last subplot (6th position)
    axes_flat[5].axis('off')
    
    plt.tight_layout()
    
    # Save visualization
    save_path = os.path.join(VISUALIZATION_DIR, f"{video_name}_augmentation_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved augmentation visualization: {os.path.basename(save_path)}")
    return save_path

def create_detailed_augmentation_plots(original_frame, augmented_frames, aug_names, video_name):
    """
    Create individual detailed plots for each augmentation type.
    """
    augmentation_descriptions = {
        'aug1': 'Invert Color (RGB channel inversion)',
        'aug2': 'Piecewise Affine Transform (Geometric deformation)',
        'aug3': 'Brightness/Contrast Adjustment (Multiply + Add)',
        'aug4': 'Elastic Transformation (Non-rigid deformation)'
    }
    
    for i, (aug_name, aug_frame) in enumerate(zip(aug_names, augmented_frames)):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle(f'{video_name} - {augmentation_descriptions.get(aug_name, aug_name)}', 
                     fontsize=14, fontweight='bold')
        
        # Original frame
        axes[0].imshow(original_frame)
        axes[0].set_title('Original', fontweight='bold')
        axes[0].axis('off')
        
        # Augmented frame
        axes[1].imshow(aug_frame)
        axes[1].set_title(f'After {aug_name}', fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        # Save individual plot
        save_path = os.path.join(VISUALIZATION_DIR, f"{video_name}_{aug_name}_detail.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Saved detailed plot: {os.path.basename(save_path)}")

def visualize_single_video_augmentations(category="Wild", species="AsianElephant", video_name="1.mp4"):
    """
    Visualize augmentations for a single video example.
    """
    print(f"🔍 Analyzing video: {category}/{species}/{video_name}")
    
    # Paths
    original_path = os.path.join(INPUT_DIR, category, species, video_name)
    augmented_base_path = os.path.join(AUGMENTED_DIR, category, species)
    
    # Check if files exist
    if not os.path.exists(original_path):
        print(f"❌ Original video not found: {original_path}")
        return
    
    # Load original frame
    print("📄 Loading original frame...")
    original_frame = load_single_frame(original_path)
    if original_frame is None:
        return
    
    # Apply each augmentation to the original frame
    print("🎨 Applying augmentations...")
    augmented_frames = []
    aug_names = []
    
    for aug_name, aug_seq in AUGMENTATION_SEQUENCES:
        print(f"  Applying {aug_name}...")
        aug_frame = apply_augmentation_to_frame(original_frame.copy(), aug_seq)
        augmented_frames.append(aug_frame)
        aug_names.append(aug_name)
    
    # Create comprehensive comparison plot
    print("📊 Creating comparison visualization...")
    comparison_path = create_augmentation_comparison_plot(
        original_frame, augmented_frames, aug_names, 
        f"{category}_{species}_{os.path.splitext(video_name)[0]}"
    )
    
    # Create detailed individual plots
    print("🔍 Creating detailed plots...")
    create_detailed_augmentation_plots(
        original_frame, augmented_frames, aug_names,
        f"{category}_{species}_{os.path.splitext(video_name)[0]}"
    )
    
    print(f"\n✅ Visualization complete!")
    print(f"📁 Results saved to: {os.path.abspath(VISUALIZATION_DIR)}")
    print(f"📎 Main comparison: {os.path.basename(comparison_path)}")

def main():
    """
    Main function - visualize augmentations for a sample video.
    """
    print("="*60)
    print("AUGMENTATION VISUALIZATION TOOL")
    print("="*60)
    
    # Check directories exist
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Input directory not found: {INPUT_DIR}")
        return
    
    if not os.path.exists(AUGMENTED_DIR):
        print(f"❌ Augmented directory not found: {AUGMENTED_DIR}")
        print("Please run 2-1-videaug.py first to generate augmented videos.")
        return
    
    # Example video (you can change these)
    example_category = "Wild"
    example_species = "AsianElephant" 
    example_video = "1.mp4"
    
    print(f"Example video: {example_category}/{example_species}/{example_video}")
    print("Change example_category, example_species, example_video in main() to visualize different videos.")
    print("="*60)
    
    visualize_single_video_augmentations(example_category, example_species, example_video)

if __name__ == "__main__":
    main()