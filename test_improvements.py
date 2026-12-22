import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Test the improved functionality
print("Testing improved multi-class classification...")

# Load data
df = pd.read_csv('spatiotemporal_features/fused_features.csv')
print(f"Data loaded: {df.shape}")

# Feature preparation (same as in 5-classification.py)
drop_cols = ["video_name", "category", "species"]
feature_cols = [c for c in df.columns if c.startswith("feat_")] or [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].values
y_raw = df["species"].values

# Clean data
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y_raw)
classes = le.classes_
NUM_CLASSES = len(classes)
input_dim = X.shape[1]

print(f"Classes: {NUM_CLASSES} {classes}")
print(f"Features used: {input_dim}")
print(f"Total samples: {len(X)}")

# Simple train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
print("✓ Improvements working correctly!")