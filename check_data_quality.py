import os
import numpy as np
import time
import glob

# Path to the preprocessed data
DATA_ROOT = "preprocessed_videos"

def check_data_quality():
    print("Checking processed data quality...\n")
    
    # Find all .npy files
    files = glob.glob(os.path.join(DATA_ROOT, "**", "*.npy"), recursive=True)
    
    if not files:
        print(f"❌ No .npy files found in {DATA_ROOT}. Did you run 2-preprocessing.py?")
        return

    print(f"Found {len(files)} preprocessed video tensors.")
    
    # 1. METRIC: CONSISTENCY CHECK
    # Check shape of a few random files
    shapes = []
    sample_files = files[:5] # Check first 5
    
    print("\n--- 1. Structure & Consistency Check ---")
    for f in sample_files:
        t0 = time.time()
        data = np.load(f) # <--- THIS IS HOW YOU USE IT FOR NEXT PROCESS
        load_time = (time.time() - t0) * 1000
        
        print(f"File: {os.path.basename(f)}")
        print(f"  Shape: {data.shape}  (Expected: [32, 3, 224, 224])")
        print(f"  Type:  {data.dtype}")
        print(f"  Load Time: {load_time:.2f} ms  (Video decoding would obtain ~500ms+)")
        
        shapes.append(data.shape)

    # Verify all shapes match expectation
    expected_shape = shapes[0]
    if all(s == expected_shape for s in shapes):
        print(f"\n✅ CONSISTENCY PASS: All samples have shape {expected_shape}")
    else:
        print("\n⚠️ CONSISTENCY WARNING: Shapes vary!")

    # 2. METRIC: NORMALIZATION CHECK
    # Check if values look normalized (approx mean 0, std 1 usually, or close to ImageNet stats)
    # ImageNet Mean ~0.485, Std ~0.229. 
    # Normalized data should have mean approx 0 and std approx 1 across the dataset.
    print("\n--- 2. Normalization Stats Check ---")
    
    # Stack samples to get better stats
    all_data = []
    for f in sample_files:
        all_data.append(np.load(f))
    
    batch = np.concatenate(all_data, axis=0) # [N*T, 3, H, W]
    
    print(f"Computing stats on {batch.shape[0]} frames...")
    mean = np.mean(batch, axis=(0, 2, 3))
    std = np.std(batch, axis=(0, 2, 3))
    
    print(f"  Pixel Mean (per channel): {mean} (Should be close to 0)")
    print(f"  Pixel Std  (per channel): {std}  (Should be close to 1)")
    
    if np.abs(mean).mean() < 1.0 and np.abs(std).mean() > 0.5:
        print("\n✅ NORMALIZATION PASS: Data range is suitable for Neural Network training.")
    else:
        print("\n⚠️ NORMALIZATION WARNING: Values might be raw pixels (0-255) instead of normalized.")

if __name__ == "__main__":
    check_data_quality()
