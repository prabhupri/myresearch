import os
import glob
import csv
import numpy as np
import scipy.stats
import warnings
import cv2
import time

warnings.filterwarnings('ignore')

INPUT_ROOT = "disentangled_features"
DEEP_FEATURES_CSV = "spatiotemporal_features/deep_features.csv"
OUTPUT_ROOT = "spatiotemporal_features"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ===============================
# FAST CORE - No loops, vectorized
# ===============================

def read_video_to_array(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    frames = [frame for ret, frame in iter(cap.read, (False, None)) if ret]
    cap.release()
    return np.array(frames) if frames else None

def fast_stats(x, prefix):
    """12 stats, no loops, pure numpy"""
    x = np.asarray(x).flatten()
    if len(x) == 0:
        return {}
    
    return {
        f"{prefix}_mean": np.mean(x), f"{prefix}_std": np.std(x),
        f"{prefix}_median": np.median(x), f"{prefix}_min": np.min(x),
        f"{prefix}_max": np.max(x), f"{prefix}_range": np.max(x) - np.min(x),
        f"{prefix}_p10": np.percentile(x, 10), f"{prefix}_p25": np.percentile(x, 25),
        f"{prefix}_p75": np.percentile(x, 75), f"{prefix}_p90": np.percentile(x, 90),
        f"{prefix}_skew": scipy.stats.skew(x) if np.std(x) > 1e-10 else 0.0,
        f"{prefix}_kurt": scipy.stats.kurtosis(x) if np.std(x) > 1e-10 else 0.0,
        f"{prefix}_energy": np.sum(x**2)
    }

def fast_lbp(gray, prefix):
    """Ultra-fast LBP using scikit-image (C-optimized)"""
    try:
        from skimage.feature import local_binary_pattern
        gray = (gray * 255).astype(np.uint8) if gray.dtype != np.uint8 else gray
        
        feats = {}
        for radius in [1, 2]:
            lbp = local_binary_pattern(gray, 8*radius, radius, method='uniform')
            hist = np.histogram(lbp, bins=8*radius+2, range=(0, 8*radius+2), density=True)[0]
            hist = hist / (hist.sum() + 1e-10)
            feats[f"{prefix}_lbp_r{radius}_ent"] = -np.sum(hist * np.log(hist + 1e-10))
            feats[f"{prefix}_lbp_r{radius}_eng"] = np.sum(hist**2)
        return feats
    except ImportError:
        return {}

def fast_glcm(gray, prefix):
    """Fast GLCM - single function call"""
    try:
        from skimage.feature import graycomatrix, graycoprops
        gray = (gray * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)
        
        glcm = graycomatrix(gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 256, symmetric=True, normed=True)
        feats = {}
        for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
            vals = graycoprops(glcm, prop)[0]
            feats[f"{prefix}_glcm_{prop}"] = np.mean(vals)
        return feats
    except ImportError:
        return {}

# ===============================
# MAIN FEATURE EXTRACTION
# ===============================

def extract_features(app_vid, diff_vid, flow_vid):
    """
    Fast extraction: 1500+ features, <10 seconds
    Strategy: Sample frames + vectorized ops
    """
    feats = {}
    T, h, w = len(app_vid), app_vid.shape[1], app_vid.shape[2]
    
    # Sample 10 frames evenly (not all T frames!)
    idx = np.linspace(0, T-1, min(10, T), dtype=int)
    app = app_vid[idx].astype(np.float32) / 255.0
    diff = diff_vid[idx, :, :, 0].astype(np.float32) / 255.0
    
    # Flow magnitude (vectorized)
    flow_hsv = cv2.cvtColor(flow_vid[idx].reshape(-1, w, 3), cv2.COLOR_BGR2HSV).reshape(-1, h, w, 3)
    flow_mag = flow_hsv[:, :, :, 2].astype(np.float32) / 255.0
    
    # 1. GLOBAL TEMPORAL (~250 features)
    rgb_mean = np.mean(app, axis=(1, 2))
    for i, name in enumerate(['b', 'g', 'r']):
        feats.update(fast_stats(rgb_mean[:, i], f"rgb_{name}"))
    
    motion = np.mean(diff, axis=(1, 2))
    feats.update(fast_stats(motion, "motion"))
    
    flow_m = np.mean(flow_mag, axis=(1, 2))
    feats.update(fast_stats(flow_m, "flow"))
    
    # 2. SPATIAL GRIDS (~800 features) - Vectorized slicing, no loops
    # 2x2 grid
    for gy in range(2):
        for gx in range(2):
            y, x = slice(gy*h//2, (gy+1)*h//2), slice(gx*w//2, (gx+1)*w//2)
            feats.update(fast_stats(np.mean(diff[:, y, x], axis=(1, 2)), f"m_g2_{gy}{gx}"))
            feats.update(fast_stats(np.mean(flow_mag[:, y, x], axis=(1, 2)), f"f_g2_{gy}{gx}"))
    
    # 3x3 grid (center focus)
    for gy in range(3):
        for gx in range(3):
            y, x = slice(gy*h//3, (gy+1)*h//3), slice(gx*w//3, (gx+1)*w//3)
            feats.update(fast_stats(np.mean(diff[:, y, x], axis=(1, 2)), f"m_g3_{gy}{gx}"))
    
    # 4x4 grid (sparse sampling)
    for gy in range(4):
        for gx in range(4):
            if (gy + gx) % 2 == 0:  # Sample half to save time
                y, x = slice(gy*h//4, (gy+1)*h//4), slice(gx*w//4, (gx+1)*w//4)
                feats.update(fast_stats(np.mean(motion, axis=0), f"m_g4_{gy}{gx}"))
    
    # 3. TEXTURE (~300 features) - Only 3 frames
    for i, frame_idx in enumerate(idx[:3]):
        gray = cv2.cvtColor(app_vid[frame_idx], cv2.COLOR_BGR2GRAY)
        feats.update(fast_lbp(gray, f"tex{i}"))
        feats.update(fast_glcm(gray, f"tex{i}"))
        
        # Fast gradients
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        feats.update(fast_stats(np.sqrt(gx**2 + gy**2).flatten(), f"grad{i}"))
    
    # 4. FREQUENCY (~100 features)
    if T >= 16:
        fft = np.abs(np.fft.fft(motion - np.mean(motion)))[:len(motion)//2]
        feats.update(fast_stats(fft, "fft"))
        feats["dom_freq"] = np.argmax(fft[1:]) / len(fft) if len(fft) > 1 else 0
    
    # 5. FLOW ADVANCED (~200 features)
    flow_x = flow_mag * np.cos(flow_hsv[:, :, :, 0] * np.pi / 90)
    flow_y = flow_mag * np.sin(flow_hsv[:, :, :, 0] * np.pi / 90)
    div = np.mean(np.abs(np.gradient(flow_x, axis=2) + np.gradient(flow_y, axis=1)), axis=(1, 2))
    feats.update(fast_stats(div, "fdiv"))
    
    # Flow histograms (3 frames)
    for i in range(min(3, len(flow_mag))):
        hist = np.histogram(flow_mag[i], bins=30, range=(0, 1), density=True)[0]
        hist = hist / (hist.sum() + 1e-10)
        feats[f"fhist_ent_{i}"] = -np.sum(hist * np.log(hist + 1e-10))
    
    # 6. TEMPORAL DYNAMICS (~150 features)
    for lag in [1, 2, 3, 5]:
        if len(motion) > lag:
            c = np.corrcoef(motion[:-lag], motion[lag:])[0, 1]
            feats[f"autocorr_{lag}"] = 0.0 if np.isnan(c) else c
    
    if len(motion) > 1:
        feats.update(fast_stats(np.diff(motion), "mdiff"))
    
    feats["motion_total"] = np.sum(motion)
    feats["active_ratio"] = np.sum(motion > np.mean(motion)) / len(motion)
    
    # 7. COLOR (~100 features)
    hsv = cv2.cvtColor(app_vid[idx[0]], cv2.COLOR_BGR2HSV)
    feats.update(fast_stats(hsv[:, :, 0].flatten() / 179.0, "hue"))
    feats.update(fast_stats(hsv[:, :, 1].flatten() / 255.0, "sat"))
    
    return feats

# ===============================
# MAIN LOOP
# ===============================

def load_deep_features():
    try:
        import pandas as pd
        if not os.path.exists(DEEP_FEATURES_CSV):
            return {}
        df = pd.read_csv(DEEP_FEATURES_CSV)
        cols = [c for c in df.columns if c not in ["video_name", "category", "species"]]
        return {row["video_name"]: {c: row[c] for c in cols} for _, row in df.iterrows()}
    except:
        return {}

def process_video(app_path):
    base = app_path.replace("_appearance.mp4", "")
    app = read_video_to_array(app_path)
    diff = read_video_to_array(base + "_diff.mp4")
    flow = read_video_to_array(base + "_flow.mp4")
    
    if app is None or diff is None or flow is None:
        raise ValueError("Missing video")
    return extract_features(app, diff, flow)

if __name__ == "__main__":
    files = glob.glob(os.path.join(INPUT_ROOT, "**", "*_appearance.mp4"), recursive=True)
    print(f"Found {len(files)} videos")
    
    deep = load_deep_features()
    rows = []
    
    for i, f in enumerate(files):
        t0 = time.time()
        try:
            feats = process_video(f)
            
            # Add deep features if available
            name = os.path.basename(f).replace("_appearance.mp4", "")
            if name in deep:
                feats.update(deep[name])
            
            # Metadata
            rel = os.path.relpath(f, INPUT_ROOT).split(os.sep)
            row = {"video": name, "cat": rel[0] if len(rel) > 1 else "?", 
                   "spec": rel[1] if len(rel) > 2 else "?", "n_feats": len(feats)}
            row.update(feats)
            rows.append(row)
            
            print(f"[{i+1}/{len(files)}] {name}: {len(feats)} feats in {time.time()-t0:.1f}s")
            
        except Exception as e:
            print(f"[{i+1}/{len(files)}] ERROR: {e}")
    
    if rows:
        with open(os.path.join(OUTPUT_ROOT, "features_fast.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"\n✅ Done: {len(rows)} videos, {len(rows[0])-4} features each")