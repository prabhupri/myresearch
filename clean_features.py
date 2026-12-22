import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold
import warnings
warnings.filterwarnings('ignore')

def clean_and_improve_features():
    """Clean the feature dataset and improve data quality"""
    
    # Load the dataset
    df = pd.read_csv('spatiotemporal_features/fused_features.csv')
    print(f"Original shape: {df.shape}")
    
    # Separate metadata and features
    metadata_cols = ['video_name', 'category', 'species']
    feature_cols = [col for col in df.columns if col not in metadata_cols]
    
    # Convert to numeric and handle errors
    X = df[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors='coerce')
    
    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Remove columns with too many NaN values (>50%)
    nan_threshold = len(X) * 0.5
    cols_to_drop = X.columns[X.isnull().sum() > nan_threshold]
    if len(cols_to_drop) > 0:
        print(f"Dropping {len(cols_to_drop)} columns with too many NaN values")
        X = X.drop(columns=cols_to_drop)
    
    # Impute remaining NaN values with median
    X = X.fillna(X.median())
    
    # Remove constant features (zero variance)
    selector = VarianceThreshold(threshold=0.01)
    X_selected = selector.fit_transform(X)
    selected_features = X.columns[selector.get_support()]
    X = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    # Apply robust scaling to handle outliers
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    
    # Cap extreme values (winsorization)
    for col in X_scaled.columns:
        # Cap at 95th percentile
        upper_cap = X_scaled[col].quantile(0.95)
        lower_cap = X_scaled[col].quantile(0.05)
        X_scaled[col] = X_scaled[col].clip(lower=lower_cap, upper=upper_cap)
    
    # Combine with metadata
    df_clean = pd.concat([df[metadata_cols], X_scaled], axis=1)
    
    # Save cleaned dataset
    output_path = 'spatiotemporal_features/fused_features_cleaned.csv'
    df_clean.to_csv(output_path, index=False)
    
    print(f"Cleaned dataset saved to: {output_path}")
    print(f"Final shape: {df_clean.shape}")
    print(f"Features after cleaning: {len(X_scaled.columns)}")
    
    # Print data quality report
    print("\n=== DATA QUALITY REPORT ===")
    print(f"Original features: {len(feature_cols)}")
    print(f"Features after cleaning: {len(X_scaled.columns)}")
    print(f"Removed features: {len(feature_cols) - len(X_scaled.columns)}")
    print(f"NaN values: {df_clean.isnull().sum().sum()}")
    print(f"Infinite values: {np.isinf(df_clean.select_dtypes(include=[np.number])).sum().sum()}")
    
    # Feature statistics
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    print(f"\nFeature statistics after cleaning:")
    print(f"Mean: {df_clean[numeric_cols].mean().mean():.4f}")
    print(f"Std: {df_clean[numeric_cols].std().mean():.4f}")
    print(f"Min: {df_clean[numeric_cols].min().min():.4f}")
    print(f"Max: {df_clean[numeric_cols].max().max():.4f}")
    
    return df_clean

if __name__ == "__main__":
    clean_and_improve_features()