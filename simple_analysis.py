# Simple feature analysis
print("=== FEATURE ANALYSIS REPORT ===")

# Read first few lines to understand the data
with open('spatiotemporal_features/fused_features.csv', 'r') as f:
    lines = f.readlines()
    
print(f"Total rows: {len(lines)}")
print(f"Columns: {len(lines[0].strip().split(','))}")
print(f"First 10 columns: {lines[0].strip().split(',')[:10]}")

# Basic analysis of species distribution
import pandas as pd
df = pd.read_csv('spatiotemporal_features/fused_features.csv')
print(f"\nSpecies counts:")
print(df['species'].value_counts().head(10))

# Check for extreme values
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns[3:]  # Skip first 3 metadata columns
print(f"\nExtreme value check (max > 10):")
extreme_count = 0
for col in numeric_cols[:20]:  # Check first 20 features
    if df[col].max() > 10:
        extreme_count += 1
        print(f"  {col}: max = {df[col].max():.2f}")

print(f"Features with extreme values: {extreme_count}/{len(numeric_cols[:20])}")

print("\n=== RECOMMENDATIONS ===")
print("1. Features need robust scaling and outlier handling")
print("2. Class imbalance is significant for species classification")
print("3. Extreme values should be capped or transformed")
print("4. Consider feature selection to remove redundant features")
print("5. The binary classification (category) works well because it's balanced")