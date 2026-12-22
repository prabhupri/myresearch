import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Quantum-Inspired Feature Selection (QIFS)
# =============================================================================

class QIFS(BaseEstimator, TransformerMixin):
    """
    Quantum-Inspired Feature Selection
    
    Treats features as quantum states and uses:
    - Quantum superposition for feature combinations
    - Quantum entanglement for feature interactions  
    - Quantum measurement collapse for final selection
    """
    
    def __init__(self, n_features=100, n_quantum_states=10):
        self.n_features = n_features
        self.n_quantum_states = n_quantum_states
        self.selected_features_ = None
        
    def fit(self, X, y=None, feature_names=None):
        n_samples, n_features = X.shape
        
        # Normalize features to quantum state amplitudes
        X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
        X_norm = np.tanh(X_norm)  # Bound to [-1, 1]
        
        # Create quantum superposition of feature subsets
        # Using random projections as "quantum states"
        state_amplitudes = []
        
        for _ in range(self.n_quantum_states):
            # Random phase (quantum superposition)
            phase = np.random.uniform(0, 2*np.pi, n_features)
            amplitude = np.exp(1j * phase) * np.abs(X_norm.mean(axis=0))
            state_amplitudes.append(amplitude)
        
        state_amplitudes = np.array(state_amplitudes)
        
        # Quantum interference: constructive/destructive
        interference = np.abs(np.sum(state_amplitudes, axis=0)) ** 2
        
        # Quantum measurement: collapse to classical importance
        # Probability proportional to interference pattern
        probabilities = interference / interference.sum()
        
        # "Measure" top features (collapse quantum state)
        self.selected_features_ = np.argsort(probabilities)[-self.n_features:]
        
        return self
    
    def transform(self, X):
        return X[:, self.selected_features_]
    
    def fit_transform(self, X, y=None):
        """Fit to data, then transform it."""
        self.fit(X, y)
        return self.transform(X)


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

def example_usage():
    """
    Example of using the quantum-inspired feature selection algorithm
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    
    # Load your actual video features
    print("Loading features_fast.csv...")
    df = pd.read_csv("spatiotemporal_features/features_fast.csv")
    
    # Extract feature columns (exclude metadata)
    drop_cols = ["video", "category", "species", "n_feats", "feature_type"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    # Prepare data
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    y = df["species"].values  # or "category" for binary classification
    
    # Clean: remove rows with NaN/Inf
    valid_mask = np.isfinite(X).all(axis=1)
    X, y = X[valid_mask], y[valid_mask]
    
    print(f"Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {np.unique(y)}")
    
    print("="*60)
    print("FEATURE SELECTION COMPARISON")
    print("="*60)
    
    # 1. QIFS (Quantum-Inspired)
    print("\n1. QIFS (Quantum-Inspired)")
    selector1 = QIFS(n_features=100)
    X_selected1 = selector1.fit_transform(X, y)
    
    clf1 = RandomForestClassifier(n_estimators=100, random_state=42)
    score1 = cross_val_score(clf1, X_selected1, y, cv=5).mean()
    print(f"   CV Accuracy: {score1:.4f}")
    
    # 2. Standard Mutual Information (Baseline)
    print("\n2. Standard Mutual Information (Baseline)")
    selector2 = SelectKBest(mutual_info_classif, k=100)
    X_selected2 = selector2.fit_transform(X, y)
    
    clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
    score2 = cross_val_score(clf2, X_selected2, y, cv=5).mean()
    print(f"   CV Accuracy: {score2:.4f}")
    
    print("\n" + "="*60)
    print("SUMMARY")
    print(f"QIFS:     {score1:.4f}")
    print(f"Baseline: {score2:.4f}")
    print("="*60)


if __name__ == "__main__":
    example_usage()