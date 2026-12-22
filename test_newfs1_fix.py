import numpy as np
import pandas as pd
from newfs1 import HASTIRGNN
import os

# Test the fixed implementation
print("Testing HASTIRGNN fix...")

csv_file = "spatiotemporal_features/features_fast.csv"
if not os.path.exists(csv_file):
    print(f"File not found: {csv_file}")
    exit(1)

print(f"Loading data from: {csv_file}")
df = pd.read_csv(csv_file)
drop_cols = ["video", "category", "species", "n_feats", "feature_type"]
feature_cols = [c for c in df.columns if c not in drop_cols]

print(f"Feature columns: {len(feature_cols)}")
print(f"Total columns: {len(df.columns)}")

X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
y = df["species"].values

print(f"Data shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")

# Test the fixed implementation
print("Testing HASTIRGNN with fixed sklearn interface...")
sel = HASTIRGNN(n_features=None)  # Will select 1/3 features
X_sel = sel.fit(X, y, feature_cols).transform(X)

print(f"Original features: {X.shape[1]}")
print(f"Selected features: {X_sel.shape[1]}")
print(f"Selection ratio: {X_sel.shape[1]/X.shape[1]:.3f}")
print("✓ Fix successful - no sklearn interface error!")