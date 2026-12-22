import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('spatiotemporal_features/fused_features.csv')

print("=== DATASET OVERVIEW ===")
print(f"Shape: {df.shape}")
print(f"Columns: {len(df.columns)}")
print(f"Video samples: {len(df)}")

print("\n=== CLASS DISTRIBUTION ===")
print("Species distribution:")
species_counts = df['species'].value_counts()
print(species_counts)
print(f"\nCategory distribution:")
print(df['category'].value_counts())

print("\n=== FEATURE STATISTICS ===")
# Get numeric columns (excluding the first 3 which are metadata)
numeric_cols = df.select_dtypes(include=[np.number]).columns
print(f"Number of feature columns: {len(numeric_cols)}")

# Basic statistics
feature_means = df[numeric_cols].mean()
feature_stds = df[numeric_cols].std()
feature_maxs = df[numeric_cols].max()
feature_mins = df[numeric_cols].min()

print(f"Average feature mean: {feature_means.mean():.4f}")
print(f"Average feature std: {feature_stds.mean():.4f}")
print(f"Max feature value: {feature_maxs.max():.4f}")
print(f"Min feature value: {feature_mins.min():.4f}")

# Check for outliers and extreme values
print("\n=== OUTLIER DETECTION ===")
outliers_info = []
for col in numeric_cols[:10]:  # Check first 10 features
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    outliers_info.append({
        'feature': col,
        'outliers': outliers,
        'outlier_percentage': (outliers/len(df)) * 100
    })

outliers_df = pd.DataFrame(outliers_info)
print("Outliers in first 10 features:")
print(outliers_df)

print("\n=== EXTREME VALUES ANALYSIS ===")
# Find features with very high values
high_value_features = []
for col in numeric_cols:
    max_val = df[col].max()
    if max_val > 10:  # Features with max values > 10
        high_value_features.append((col, max_val, df[col].std()))

print("Features with max values > 10:")
for feature, max_val, std_val in sorted(high_value_features, key=lambda x: x[1], reverse=True)[:10]:
    print(f"  {feature}: max={max_val:.2f}, std={std_val:.2f}")

print("\n=== FEATURE CORRELATION ===")
# Check correlation between some features
sample_features = numeric_cols[:5]  # First 5 features
correlation_matrix = df[sample_features].corr()
print("Correlation matrix for first 5 features:")
print(correlation_matrix)

print("\n=== DATA QUALITY ISSUES ===")
# Check for NaN values
nan_counts = df[numeric_cols].isnull().sum()
print(f"Total NaN values in features: {nan_counts.sum()}")

# Check for infinite values
inf_counts = np.isinf(df[numeric_cols]).sum().sum()
print(f"Total infinite values in features: {inf_counts}")

# Check feature ranges
feature_ranges = feature_maxs - feature_mins
print(f"Average feature range: {feature_ranges.mean():.4f}")
print(f"Max feature range: {feature_ranges.max():.4f}")

print("\n=== RECOMMENDATIONS ===")
print("1. Features need normalization/standardization")
print("2. Outlier detection and handling required")
print("3. Consider feature selection to remove highly correlated features")
print("4. Class imbalance needs to be addressed for species classification")
print("5. Extreme values should be capped or transformed")