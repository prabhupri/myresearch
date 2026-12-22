import os
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from tqdm import tqdm
import glob
import pandas as pd
import cv2

# ===============================
# 3D CONVOLUTIONAL FEATURE EXTRACTOR FOR TEMPORAL PATTERNS
# ===============================
class Conv3DExtractor(nn.Module):
    def __init__(self):
        super(Conv3DExtractor, self).__init__()
        # 3D Conv layers to capture temporal patterns
        # Use smaller kernel sizes to avoid dimension issues
        self.conv3d_1 = nn.Conv3d(in_channels=3, out_channels=16, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.conv3d_2 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        # Use adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool3d((32, 1, 1))  # Fixed output size
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Input x shape: [batch, channels, time, height, width] -> [B, 3, T, H, W]
        x = self.relu(self.conv3d_1(x))
        x = self.relu(self.conv3d_2(x))
        
        # Adaptive pooling to ensure consistent output size
        x = self.adaptive_pool(x)  # [B, 32, 32, 1, 1]
        
        # Remove spatial dimensions
        x = x.squeeze(-1).squeeze(-1)  # [B, 32, 32]
        
        # Return temporal features [B, channels, time]
        return x

# ===============================
# TRAJECTORY ANALYSIS FOR ANIMAL MOVEMENT
# ===============================
class TrajectoryAnalyzer:
    def __init__(self):
        pass
    
    def compute_optical_flow_trajectories(self, video_tensor):
        """
        Compute optical flow based trajectories for animal movement analysis
        video_tensor: [T, C, H, W] where T is number of frames
        """
        T, C, H, W = video_tensor.shape
        video_np = video_tensor.permute(0, 2, 3, 1).numpy()  # [T, H, W, C]
        
        # Convert to grayscale for motion analysis
        gray_frames = []
        for i in range(T):
            gray = cv2.cvtColor((video_np[i] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            gray_frames.append(gray)
        
        # Compute simple motion differences between consecutive frames (alternative to optical flow)
        trajectories = []
        for i in range(1, T):
            prev_frame = gray_frames[i-1]
            curr_frame = gray_frames[i]
            
            # Calculate motion by frame differencing (simpler alternative to optical flow)
            motion_diff = cv2.absdiff(prev_frame, curr_frame)
            
            # Extract motion statistics
            motion_stats = {
                'motion_mean': np.mean(motion_diff),
                'motion_std': np.std(motion_diff),
                'motion_max': np.max(motion_diff),
                'motion_min': np.min(motion_diff)
            }
            trajectories.append(motion_stats)
        
        if trajectories:
            # Aggregate trajectory statistics across all frame pairs
            agg_traj_stats = {}
            for key in trajectories[0].keys():
                values = [traj[key] for traj in trajectories]
                agg_traj_stats[f'traj_{key}_mean'] = np.mean(values)
                agg_traj_stats[f'traj_{key}_std'] = np.std(values)
                agg_traj_stats[f'traj_{key}_max'] = np.max(values)
                agg_traj_stats[f'traj_{key}_min'] = np.min(values)
        else:
            # Fallback if no trajectories could be computed
            agg_traj_stats = {f'traj_motion_mean_mean': 0, f'traj_motion_mean_std': 0, 
                             f'traj_motion_mean_max': 0, f'traj_motion_mean_min': 0}
        
        return agg_traj_stats

# ===============================
# MOTION RHYTHM/CYCLE DETECTION
# ===============================
class MotionRhythmDetector:
    def __init__(self):
        pass
    
    def detect_motion_cycles(self, video_tensor):
        """
        Detect motion rhythms and cycles in video sequences
        video_tensor: [T, C, H, W] where T is number of frames
        """
        T, C, H, W = video_tensor.shape
        video_np = video_tensor.permute(0, 2, 3, 1).numpy()  # [T, H, W, C]
        
        # Convert to grayscale for motion analysis
        gray_frames = []
        for i in range(T):
            gray = cv2.cvtColor((video_np[i] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            gray_frames.append(gray)
        
        # Compute frame differences to measure motion intensity
        motion_intensities = []
        for i in range(1, T):
            diff = cv2.absdiff(gray_frames[i-1], gray_frames[i])
            motion_intensity = np.mean(diff)
            motion_intensities.append(motion_intensity)
        
        # Analyze motion rhythm using FFT
        if len(motion_intensities) > 2:
            # Apply FFT to detect periodic patterns
            fft_result = np.fft.fft(motion_intensities)
            magnitudes = np.abs(fft_result)
            
            # Find dominant frequencies (skip DC component and ensure valid range)
            freq_range = magnitudes[1:len(magnitudes)//2]
            if len(freq_range) > 0:
                dominant_freq_idx = np.argmax(freq_range) + 1  # +1 because we skipped DC
                dominant_frequency = float(dominant_freq_idx) / len(motion_intensities)
                rhythm_strength = float(magnitudes[dominant_freq_idx])
            else:
                dominant_frequency = 0.0
                rhythm_strength = 0.0
            
            # Calculate rhythm statistics
            rhythm_stats = {
                'motion_intensity_mean': np.mean(motion_intensities),
                'motion_intensity_std': np.std(motion_intensities),
                'motion_intensity_max': np.max(motion_intensities),
                'motion_intensity_min': np.min(motion_intensities),
                'dominant_rhythm_frequency': dominant_frequency,
                'rhythm_strength': rhythm_strength,
                'motion_variance': np.var(motion_intensities)
            }
        else:
            # Fallback if insufficient frames for rhythm analysis
            rhythm_stats = {
                'motion_intensity_mean': 0,
                'motion_intensity_std': 0,
                'motion_intensity_max': 0,
                'motion_intensity_min': 0,
                'dominant_rhythm_frequency': 0,
                'rhythm_strength': 0,
                'motion_variance': 0
            }
        
        return rhythm_stats

# ===============================
# DEEP FEATURE EXTRACTORS
# ===============================
class DeepFeatureExtractor:
    def __init__(self):
        # Load pre-trained models
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Remove classification heads
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])  # Remove FC layer
        self.efficientnet = nn.Sequential(*list(self.efficientnet.children())[:-1])  # Remove classifier
        
        # Move to device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        self.resnet = self.resnet.to(self.device)
        self.efficientnet = self.efficientnet.to(self.device)
        
        self.resnet.eval()
        self.efficientnet.eval()
        
        # Feature dimensions
        self.resnet_dim = 2048  # ResNet50 output
        self.efficientnet_dim = 1280  # EfficientNet-B0 output
        
        # Initialize motion analysis modules
        self.trajectory_analyzer = TrajectoryAnalyzer()
        self.rhythm_detector = MotionRhythmDetector()
        
    def extract_features(self, video_tensor):
        """
        Extract deep features from video tensor [T, 3, H, W]
        Returns temporal statistics of deep features
        """
        T, C, H, W = video_tensor.shape
        
        # Move to device
        frames = video_tensor.to(self.device)
        
        resnet_features = []
        efficientnet_features = []
        
        with torch.no_grad():
            # Process in small batches to save memory
            batch_size = min(8, T)  # Process up to 8 frames at once
            for i in range(0, T, batch_size):
                batch_frames = frames[i:i+batch_size]  # [batch_size, 3, H, W]
                
                # Extract ResNet features
                res_feat = self.resnet(batch_frames)  # [batch_size, 2048, 1, 1]
                res_feat = res_feat.squeeze(-1).squeeze(-1)  # [batch_size, 2048]
                resnet_features.append(res_feat.cpu().numpy())
                
                # Extract EfficientNet features  
                eff_feat = self.efficientnet(batch_frames)  # [batch_size, 1280, 1, 1]
                eff_feat = eff_feat.squeeze(-1).squeeze(-1)  # [batch_size, 1280]
                efficientnet_features.append(eff_feat.cpu().numpy())
        
        # Concatenate batch results
        resnet_features = np.concatenate(resnet_features, axis=0)  # [T, 2048]
        efficientnet_features = np.concatenate(efficientnet_features, axis=0)  # [T, 1280]
        
        # Compute temporal statistics
        resnet_stats = self.compute_temporal_stats(resnet_features, "resnet")
        efficientnet_stats = self.compute_temporal_stats(efficientnet_features, "efficientnet")
        
        # Extract 3D convolutional features for temporal patterns
        conv3d_features = self.extract_conv3d_features(video_tensor)
        
        # Extract trajectory analysis features
        trajectory_features = self.trajectory_analyzer.compute_optical_flow_trajectories(video_tensor)
        
        # Extract motion rhythm features
        rhythm_features = self.rhythm_detector.detect_motion_cycles(video_tensor)
        
        # Combine all features
        deep_features = {**resnet_stats, **efficientnet_stats, **conv3d_features, **trajectory_features, **rhythm_features}
        return deep_features
    
    def compute_temporal_stats(self, features, prefix):
        """Compute temporal statistics for deep features"""
        T, D = features.shape
        stats = {}
        
        # Mean over time for each dimension
        mean_features = np.mean(features, axis=0)  # [D]
        std_features = np.std(features, axis=0)    # [D]
        max_features = np.max(features, axis=0)    # [D]
        min_features = np.min(features, axis=0)    # [D]
        
        # Add statistics as features
        for i in range(min(D, 64)):  # Limit to first 64 dimensions for efficiency
            stats[f"{prefix}_mean_{i}"] = mean_features[i]
            stats[f"{prefix}_std_{i}"] = std_features[i]
            stats[f"{prefix}_max_{i}"] = max_features[i]
            stats[f"{prefix}_min_{i}"] = min_features[i]
            
        return stats

    def extract_conv3d_features(self, video_tensor):
        """
        Extract 3D convolutional features for temporal pattern analysis
        """
        # Ensure video tensor is in the right shape for 3D conv [B, C, T, H, W]
        video_for_conv3d = video_tensor.permute(1, 0, 2, 3).unsqueeze(0)  # [1, C, T, H, W]
        
        # Initialize 3D conv extractor
        conv3d_extractor = Conv3DExtractor()
        conv3d_extractor = conv3d_extractor.to(self.device)
        video_for_conv3d = video_for_conv3d.to(self.device)
        
        # Extract temporal features
        with torch.no_grad():
            temporal_features = conv3d_extractor(video_for_conv3d)  # [1, 32, 32]
        
        # Global average pooling over temporal dimension
        temporal_pooled = torch.mean(temporal_features, dim=2)  # [1, 32]
        
        # Flatten and convert to dict format
        temporal_flat = temporal_pooled.squeeze(0).cpu().numpy()  # [32]
        
        # Create feature dictionary
        conv3d_features = {}
        for i, feat_val in enumerate(temporal_flat):  # All 32 features
            conv3d_features[f"conv3d_temporal_{i}"] = float(feat_val)
        
        return conv3d_features

# ===============================
# VIDEO DATASET
# ===============================
class VideoDataset(Dataset):
    def __init__(self, video_files):
        self.video_files = video_files
        
    def __len__(self):
        return len(self.video_files)
        
    def __getitem__(self, idx):
        file_path = self.video_files[idx]
        video_tensor = torch.tensor(np.load(file_path))
        return video_tensor, file_path

# ===============================
# MAIN PROCESSING
# ===============================
def extract_deep_features():
    print("EXTRACTING DEEP FEATURES FROM VIDEOS")
    print("=" * 50)
    
    # Configuration
    INPUT_DIR = "disentangled_features"
    OUTPUT_CSV = "spatiotemporal_features/deep_features.csv"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create output directory
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    
    # Find all preprocessed video files
    video_files = glob.glob(os.path.join(INPUT_DIR, "**", "*_appearance.npy"), recursive=True)
    print(f"Found {len(video_files)} preprocessed videos")
    
    # Initialize feature extractor
    extractor = DeepFeatureExtractor()
    print(f"Using device: {DEVICE}")
    
    # Process videos
    results = []
    
    print("Starting feature extraction loop...")
    successful_extractions = 0
    failed_extractions = 0
    
    for i, video_file in enumerate(tqdm(video_files, desc="Extracting deep features")):
        try:
            if i % 20 == 0:  # Print progress every 20 videos
                print(f"\nProcessing video {i+1}/{len(video_files)}: {os.path.basename(video_file)}")
            
            # Load video
            video_tensor = torch.tensor(np.load(video_file))
            if i == 0:  # Print shape for first video
                print(f"Loaded video tensor with shape: {video_tensor.shape}")
            
            # Extract deep features
            deep_feats = extractor.extract_features(video_tensor)
            if i == 0:  # Print feature count for first video
                print(f"Extracted {len(deep_feats)} features")
            
            successful_extractions += 1
            
            # Extract metadata
            rel_path = os.path.relpath(video_file, INPUT_DIR)
            parts = rel_path.split(os.sep)
            
            video_name = os.path.basename(video_file).replace("_appearance.npy", "")
            category = parts[0] if len(parts) > 1 else "Unknown"
            species = parts[1] if len(parts) > 2 else "Unknown"
            
            # Create result row
            row = {
                "video_name": video_name,
                "category": category,
                "species": species
            }
            row.update(deep_feats)
            results.append(row)
            
            if i == 0:  # Print success for first video
                print(f"Successfully processed: {video_name}")
            
        except Exception as e:
            print(f"Error processing {video_file}: {e}")
            failed_extractions += 1
            continue
    
    # Save to CSV
    if results:
        print(f"\n=== PROCESSING COMPLETE ===")
        print(f"Successfully processed: {successful_extractions} videos")
        print(f"Failed to process: {failed_extractions} videos")
        print(f"Saving {len(results)} results to {OUTPUT_CSV}")
        
        df = pd.DataFrame(results)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"\n✅ Saved {len(results)} deep feature vectors to {OUTPUT_CSV}")
        print(f"Feature dimensions: {len(df.columns) - 3} deep features")
        
        # Print sample
        print("\nSample features:")
        sample_features = df.iloc[0][3:10]  # Show first few features
        for feature_name, value in sample_features.items():
            print(f"  {feature_name}: {value:.4f}")
        
        # Feature breakdown
        resnet_features = len([col for col in df.columns if col.startswith("resnet_")])
        efficientnet_features = len([col for col in df.columns if col.startswith("efficientnet_")])
        conv3d_features = len([col for col in df.columns if col.startswith("conv3d_")])
        trajectory_features = len([col for col in df.columns if col.startswith("traj_")])
        rhythm_features = len([col for col in df.columns if col.startswith("motion_") and "rhythm" in col])
        
        print(f"\nFeature breakdown:")
        print(f"  ResNet50 features: {resnet_features}")
        print(f"  EfficientNet-B0 features: {efficientnet_features}")
        print(f"  3D Conv features: {conv3d_features}")
        print(f"  Trajectory features: {trajectory_features}")
        print(f"  Rhythm features: {rhythm_features}")
        
    else:
        print("❌ No features extracted")
        print(f"Successful extractions: {successful_extractions}")
        print(f"Failed extractions: {failed_extractions}")

if __name__ == "__main__":
    extract_deep_features()