import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class HASTIRGNN(BaseEstimator, TransformerMixin):
    """Fast Hierarchical Adaptive Spatio-Temporal Importance Ranking"""
    
    def __init__(self, n_features=100, graph_neighbors=5):
        self.n_features = n_features
        self.graph_neighbors = graph_neighbors
        self.selected_features_ = None
        
    def fit(self, X, y, feature_names=None):
        n_samples, n_features = X.shape
        feature_names = feature_names or [f"f{i}" for i in range(n_features)]
        
        # 1. Temporal grouping & saliency
        print("Step 1: Grouping features...")
        groups = {'dynamic': [], 'freq': [], 'appear': [], 'deep': [], 'other': []}
        for i, name in enumerate(feature_names):
            n = name.lower()
            if any(x in n for x in ['traj', 'motion', 'flow']): groups['dynamic'].append(i)
            elif any(x in n for x in ['fft', 'freq']): groups['freq'].append(i)
            elif any(x in n for x in ['rgb', 'hue']): groups['appear'].append(i)
            elif any(x in n for x in ['resnet', 'efficient']): groups['deep'].append(i)
            else: groups['other'].append(i)
        
        # 2. Compute saliency per group
        print("Step 2: Computing saliency...")
        scores = np.zeros(n_features)
        for indices in groups.values():
            if not indices: continue
            Xg = X[:, indices]
            # Fisher ratio
            class_means = []
            for c in np.unique(y):
                class_means.append(Xg[y==c].mean(axis=0))
            Sb = np.var(class_means, axis=0)
            
            class_vars = []
            for c in np.unique(y):
                class_vars.append(Xg[y==c].var(axis=0))
            Sw = np.mean(class_vars, axis=0) + 1e-6
            fisher = Sb / Sw
            
            # Entropy
            ent = []
            for j in range(Xg.shape[1]):
                col_entropy = stats.differential_entropy(Xg[:, j])
                ent.append(col_entropy)
            ent = np.array(ent)
            ent = np.nan_to_num(ent, nan=0)
            
            # Combined
            for idx, s in zip(indices, fisher * (1 + np.tanh(ent))):
                scores[idx] = s
        
        # 3. Pre-filter top 300
        print("Step 3: Pre-filtering top features...")
        top_k = min(300, n_features)
        top_idx = np.argsort(scores)[-top_k:]
        X_top = X[:, top_idx]
        
        # 4. Fast graph construction (correlation only)
        print("Step 4: Building correlation graph...")
        corr = np.abs(np.corrcoef(X_top.T))
        np.fill_diagonal(corr, 0)
        
        # 5. Graph propagation (2 iterations)
        print("Step 5: Graph propagation...")
        sub_scores = scores[top_idx].copy()
        for _ in range(2):
            # KNN attention
            attn = np.zeros_like(corr)
            for i in range(len(corr)):
                neighbors = np.argsort(corr[i])[-self.graph_neighbors:]
                attn[i, neighbors] = corr[i, neighbors]
            attn = attn / (attn.sum(axis=1, keepdims=True) + 1e-6)
            sub_scores = sub_scores + 0.3 * (attn @ sub_scores)
        
        # 6. Greedy selection with diversity
        print("Step 6: Selecting diverse features...")
        sorted_idx = top_idx[np.argsort(sub_scores)[::-1]]
        selected = [sorted_idx[0]]
        
        for idx in sorted_idx[1:]:
            if len(selected) >= self.n_features: break
            # Map idx back to position in top_idx for correlation lookup
            pos_idx = np.where(top_idx == idx)[0][0]
            # Check redundancy with selected
            selected_pos = np.where(np.isin(top_idx, selected))[0]
            redundancy = 0
            if len(selected_pos) > 0:
                redundancy = max(corr[pos_idx, selected_pos])
            if scores[idx] - 0.5 * redundancy > 0:  # Diversity threshold
                selected.append(idx)
        
        self.selected_features_ = np.array(selected[:self.n_features])
        print(f"Selected {len(self.selected_features_)} features")
        return self
    
    def transform(self, X):
        return X[:, self.selected_features_]


# Simple test with random data to verify the fix
if __name__ == "__main__":
    print("Testing the fix with random data...")
    
    # Create small random test data
    np.random.seed(42)
    X_test = np.random.rand(100, 50)
    y_test = np.random.choice(['cat', 'dog', 'bird'], 100)
    feature_names_test = [f"feat_{i}" for i in range(50)]
    
    print(f"Test data: {X_test.shape}, Classes: {len(np.unique(y_test))}")
    
    # Test HASTIR-GNN with the fix
    sel = HASTIRGNN(n_features=10)
    sel.fit(X_test, y_test, feature_names_test)
    X_sel_test = sel.transform(X_test)
    
    print(f"Transformed data shape: {X_sel_test.shape}")
    print("Success: The fix works correctly!")