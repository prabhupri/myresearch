print("Testing basic functionality...")

# Simple test to see if there are any import issues
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

print("Imports successful!")

# Test loading the CSV file
try:
    df = pd.read_csv("spatiotemporal_features/features_fast.csv")
    print(f"Successfully loaded CSV: {df.shape}")
except FileNotFoundError:
    print("File not found: spatiotemporal_features/features_fast.csv")
    # Try alternative locations
    import os
    if os.path.exists("../spatiotemporal_features/features_fast.csv"):
        df = pd.read_csv("../spatiotemporal_features/features_fast.csv")
        print(f"Loaded from parent directory: {df.shape}")
    elif os.path.exists("./spatiotemporal_features/features_fast.csv"):
        df = pd.read_csv("./spatiotemporal_features/features_fast.csv")
        print(f"Loaded from current directory: {df.shape}")
    else:
        print("Could not find features_fast.csv anywhere")
        exit()

# Extract feature columns (exclude metadata)
drop_cols = ["video", "category", "species", "n_feats", "feature_type"]
feature_cols = [c for c in df.columns if c not in drop_cols]

# Prepare data
X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
y = df["species"].values  # or "category" for binary classification

# Clean: remove rows with NaN/Inf
valid_mask = np.isfinite(X).all(axis=1)
X, y = X[valid_mask], y[valid_mask]

print(f"Final data shape: {X.shape}, classes: {len(np.unique(y))}")

# Run a simple test with a small subset for speed
if X.shape[0] > 100:  # Downsample if too large
    indices = np.random.choice(X.shape[0], 100, replace=False)
    X = X[indices]
    y = y[indices]

print("Running basic classifier test...")
clf = RandomForestClassifier(n_estimators=10, random_state=42)  # Small forest for quick test
score = cross_val_score(clf, X, y, cv=3).mean()  # Use fewer folds for speed
print(f"Basic RF accuracy: {score:.4f}")