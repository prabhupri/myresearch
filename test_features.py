import pandas as pd
import numpy as np

# Test if we can read the CSV file
try:
    df = pd.read_csv('spatiotemporal_features/fused_features.csv')
    print("✅ Successfully loaded feature file")
    print(f"Shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")
    print(f"Videos: {len(df)}")
    print("\nFirst few columns:")
    print(df.columns[:10].tolist())
    print("\nSpecies distribution:")
    print(df['species'].value_counts())
    
    # Check feature ranges
    numeric_cols = df.select_dtypes(include=[np.number]).columns[3:]  # Skip first 3 metadata columns
    print(f"\nFeature statistics:")
    print(f"Mean of features: {df[numeric_cols].mean().mean():.4f}")
    print(f"Std of features: {df[numeric_cols].std().mean():.4f}")
    print(f"Max feature value: {df[numeric_cols].max().max():.4f}")
    print(f"Min feature value: {df[numeric_cols].min().min():.4f}")
    
except Exception as e:
    print(f"❌ Error: {e}")