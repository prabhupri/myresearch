import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ===============================
# CONFIGURATION
# ===============================
INPUT_CSV =  r"spatiotemporal_features\features_fast.csv"
OUTPUT_CSV = r"spatiotemporal_features\features_augmented.csv"
TARGET_SAMPLES_PER_CLASS = 50  # Target number of samples per class after augmentation
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)

# ===============================
# DATA AUGMENTATION TECHNIQUES
# ===============================

def remove_problematic_features(df, feature_cols):
    """Remove features with extreme values that break augmentation"""
    problematic_patterns = ['grad0_energy', 'grad1_energy', 'grad2_energy']
    clean_features = [c for c in feature_cols if not any(p in c for p in problematic_patterns)]
    return clean_features

def add_gaussian_noise(X, noise_factor=0.05):
    """Add Gaussian noise to features"""
    X_noisy = X.copy()
    noise = np.random.normal(0, noise_factor, X.shape)
    X_noisy = X_noisy + noise * np.std(X, axis=0)
    return X_noisy

def random_scaling(X, scale_range=(0.9, 1.1)):
    """Randomly scale features"""
    scales = np.random.uniform(scale_range[0], scale_range[1], X.shape[1])
    return X * scales

def feature_masking(X, mask_prob=0.1):
    """Randomly mask (set to mean) some features"""
    X_masked = X.copy()
    mask = np.random.random(X.shape) < mask_prob
    col_means = np.mean(X, axis=0)
    X_masked[mask] = np.tile(col_means, (X.shape[0], 1))[mask]
    return X_masked

def mixup_augmentation(X, y, alpha=0.2):
    """Mixup: blend pairs of samples"""
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    lam = np.random.beta(alpha, alpha, n_samples)
    lam = np.maximum(lam, 1 - lam).reshape(-1, 1)
    
    X_mixed = lam * X + (1 - lam) * X[indices]
    return X_mixed

def feature_permutation(X, n_swaps=5):
    """Randomly swap values between features within each sample"""
    X_perm = X.copy()
    for i in range(len(X_perm)):
        for _ in range(n_swaps):
            idx1, idx2 = np.random.choice(X.shape[1], 2, replace=False)
            X_perm[i, [idx1, idx2]] = X_perm[i, [idx2, idx1]]
    return X_perm

def jitter_time_features(X, feature_names, jitter_factor=0.1):
    """Add jitter specifically to temporal features"""
    X_jittered = X.copy()
    temporal_patterns = ['traj', 'autocorr', 'mdiff', 'motion', 'flow']
    
    temporal_indices = [i for i, name in enumerate(feature_names) 
                       if any(p in name for p in temporal_patterns)]
    
    if len(temporal_indices) > 0:
        noise = np.random.normal(0, jitter_factor, (X.shape[0], len(temporal_indices)))
        X_jittered[:, temporal_indices] += noise * np.std(X[:, temporal_indices], axis=0)
    
    return X_jittered

def augment_sample(X_orig, feature_names, aug_strategy='combined'):
    """
    Apply augmentation strategy to a single sample or batch
    """
    X = X_orig.copy()
    
    if aug_strategy == 'noise':
        X = add_gaussian_noise(X, noise_factor=0.05)
    
    elif aug_strategy == 'scaling':
        X = random_scaling(X, scale_range=(0.9, 1.1))
    
    elif aug_strategy == 'masking':
        X = feature_masking(X, mask_prob=0.05)
    
    elif aug_strategy == 'jitter':
        X = jitter_time_features(X, feature_names, jitter_factor=0.1)
    
    elif aug_strategy == 'combined':
        # Apply multiple augmentations with probability
        if np.random.random() > 0.3:
            X = add_gaussian_noise(X, noise_factor=np.random.uniform(0.02, 0.08))
        if np.random.random() > 0.5:
            X = random_scaling(X, scale_range=(0.95, 1.05))
        if np.random.random() > 0.7:
            X = jitter_time_features(X, feature_names, jitter_factor=0.05)
    
    return X

def augment_class(X_class, feature_names, n_target, video_prefix, category, species):
    """
    Augment samples for a single class to reach target count
    """
    n_original = len(X_class)
    n_to_generate = n_target - n_original
    
    if n_to_generate <= 0:
        # Just return original with modified video names
        video_names = [f"{video_prefix}_orig_{i}" for i in range(n_original)]
        return X_class, video_names
    
    augmented_samples = [X_class]  # Keep originals
    video_names = [f"{video_prefix}_orig_{i}" for i in range(n_original)]
    
    # Generate augmented samples
    aug_count = 0
    strategies = ['noise', 'scaling', 'masking', 'jitter', 'combined']
    
    while aug_count < n_to_generate:
        # Randomly select augmentation strategy
        strategy = np.random.choice(strategies)
        
        # Sample random base sample(s)
        if strategy == 'mixup' and n_original >= 2:
            idx1, idx2 = np.random.choice(n_original, 2, replace=False)
            X_base = mixup_augmentation(X_class[[idx1]], X_class[[idx2]])
        else:
            idx = np.random.choice(n_original)
            X_base = X_class[[idx]]
        
        # Apply augmentation
        X_aug = augment_sample(X_base, feature_names, strategy)
        
        augmented_samples.append(X_aug)
        video_names.append(f"{video_prefix}_aug_{aug_count}")
        aug_count += 1
    
    X_augmented = np.vstack(augmented_samples)
    return X_augmented, video_names

# ===============================
# MAIN AUGMENTATION PIPELINE
# ===============================

def create_augmented_dataset():
    print("="*60)
    print("DATA AUGMENTATION PIPELINE")
    print("="*60)
    
    # Load data
    df = pd.read_csv(INPUT_CSV)
    print(f"\nOriginal dataset: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Clean feature columns
    drop_cols = ['video', 'category', 'species', 'n_feats']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    feature_cols = remove_problematic_features(df, feature_cols)
    
    print(f"Clean features (removed problematic): {len(feature_cols)}")
    
    # Convert to numeric and handle NaN
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').values
    valid_mask = ~np.isnan(X).any(axis=1)
    X = X[valid_mask]
    
    # Log transform high-variance features
    feature_vars = np.var(X, axis=0)
    high_var_idx = np.where(feature_vars > np.percentile(feature_vars, 90))[0]
    print(f"Log-transforming {len(high_var_idx)} high-variance features")
    for idx in high_var_idx:
        X[:, idx] = np.sign(X[:, idx]) * np.log1p(np.abs(X[:, idx]))
    
    # Get metadata
    categories = df['category'].values[valid_mask]
    species = df['species'].values[valid_mask]
    videos = df['video'].values[valid_mask]
    
    # Augment per class
    all_X = []
    all_video_names = []
    all_categories = []
    all_species = []
    
    unique_species = np.unique(species)
    print(f"\nAugmenting {len(unique_species)} classes to {TARGET_SAMPLES_PER_CLASS} samples each...")
    
    for spec in unique_species:
        mask = (species == spec)
        X_class = X[mask]
        cat_class = categories[mask][0]  # All same category
        vid_class = videos[mask]
        
        n_original = len(X_class)
        print(f"\n  {spec}: {n_original} -> {TARGET_SAMPLES_PER_CLASS} samples")
        
        # Augment this class
        video_prefix = f"{spec.replace(' ', '_').replace('(', '').replace(')', '')}"
        X_aug, vid_names = augment_class(
            X_class, feature_cols, TARGET_SAMPLES_PER_CLASS, 
            video_prefix, cat_class, spec
        )
        
        all_X.append(X_aug)
        all_video_names.extend(vid_names)
        all_categories.extend([cat_class] * len(X_aug))
        all_species.extend([spec] * len(X_aug))
    
    # Combine all augmented data
    X_final = np.vstack(all_X)
    
    # Reverse log transform for saving (optional - can keep transformed)
    # for idx in high_var_idx:
    #     X_final[:, idx] = np.expm1(np.abs(X_final[:, idx])) * np.sign(X_final[:, idx])
    
    # Create augmented dataframe
    df_augmented = pd.DataFrame(X_final, columns=feature_cols)
    df_augmented['video'] = all_video_names
    df_augmented['category'] = all_categories
    df_augmented['species'] = all_species
    df_augmented['n_feats'] = len(feature_cols)
    
    # Reorder columns to match original
    col_order = ['video', 'category', 'species', 'n_feats'] + feature_cols
    df_augmented = df_augmented[col_order]
    
    # Save
    df_augmented.to_csv(OUTPUT_CSV, index=False)
    
    print(f"\n{'='*60}")
    print("AUGMENTATION COMPLETE")
    print(f"{'='*60}")
    print(f"Original samples: {len(df)}")
    print(f"Augmented samples: {len(df_augmented)}")
    print(f"Saved to: {OUTPUT_CSV}")
    print(f"\nNew class distribution:")
    print(df_augmented['species'].value_counts())
    
    return df_augmented

if __name__ == "__main__":
    create_augmented_dataset()