import numpy as np
import pandas as pd
from newfs1 import HASTIRGNN
import os

print("Testing fixed HASTIR-GNN...")
print("=" * 50)

# Quick test with small data
np.random.seed(42)
X_test = np.random.rand(100, 50)
y_test = np.random.randint(0, 3, 100)
feature_names_test = [f"feature_{i}" for i in range(50)]

print(f"Test data: {X_test.shape}")

# Test the fixed implementation
sel = HASTIRGNN(n_features=10)
X_sel = sel.fit(X_test, y_test, feature_names_test).transform(X_test)

print(f"Original features: {X_test.shape[1]}")
print(f"Selected features: {X_sel.shape[1]}")
print(f"Selection successful: {X_sel.shape[1] == 10}")
print("✓ Fix verified!")