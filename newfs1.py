import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class HASTIRGNN(BaseEstimator, TransformerMixin):
    """Fast Hierarchical Adaptive Spatio-Temporal Importance Ranking"""
    
    def __init__(self, n_features=None, graph_neighbors=5):
        """
        n_features: number of features to select. If None, selects 1/3 of total features
        """
        self.n_features = n_features
        self.graph_neighbors = graph_neighbors
        self.selected_features_ = None
        
    def fit(self, X, y, feature_names=None):
        n_samples, n_features = X.shape
        
        # AUTO-SELECT 1/3 of features if not specified
        if self.n_features is None:
            self.n_features = max(1, n_features // 3)
        
        self.feature_names_ = feature_names or [f"f{i}" for i in range(n_features)]
        
        print(f"Selecting {self.n_features} features from {n_features} (1/3 ratio)")
        
        # 1. Temporal grouping & saliency
        groups = {'dynamic': [], 'freq': [], 'appear': [], 'deep': [], 'other': []}
        for i, name in enumerate(self.feature_names_):
            n = name.lower()
            if any(x in n for x in ['traj', 'motion', 'flow']): groups['dynamic'].append(i)
            elif any(x in n for x in ['fft', 'freq']): groups['freq'].append(i)
            elif any(x in n for x in ['rgb', 'hue']): groups['appear'].append(i)
            elif any(x in n for x in ['resnet', 'efficient']): groups['deep'].append(i)
            else: groups['other'].append(i)
        
        # 2. Compute saliency per group
        scores = np.zeros(n_features)
        for indices in groups.values():
            if not indices: continue
            Xg = X[:, indices]
            Sb = np.var([Xg[y==c].mean(axis=0) for c in np.unique(y)], axis=0)
            Sw = np.mean([Xg[y==c].var(axis=0) for c in np.unique(y)], axis=0) + 1e-6
            fisher = Sb / Sw
            ent = stats.differential_entropy(Xg, axis=0)
            ent = np.nan_to_num(ent, nan=0)
            for idx, s in zip(indices, fisher * (1 + np.tanh(ent))):
                scores[idx] = s
        
        # 3. Pre-filter top candidates (2x target)
        top_k = min(self.n_features * 2, n_features)
        top_idx = np.argsort(scores)[-top_k:]
        X_top = X[:, top_idx]
        
        # 4. Fast graph construction
        corr = np.abs(np.corrcoef(X_top.T))
        np.fill_diagonal(corr, 0)
        
        # 5. Graph propagation (with NaN handling)
        sub_scores = scores[top_idx].copy()
        # Handle potential NaN values in scores
        sub_scores = np.nan_to_num(sub_scores, nan=0.0)
        
        for _ in range(2):
            attn = np.zeros_like(corr)
            for i in range(top_k):
                neighbors = np.argsort(corr[i])[-self.graph_neighbors:]
                attn[i, neighbors] = corr[i, neighbors]
            # Handle division by zero and NaN
            row_sums = attn.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0, 1e-6, row_sums)
            attn = attn / row_sums
            # Apply attention with NaN handling
            new_scores = attn @ sub_scores
            new_scores = np.nan_to_num(new_scores, nan=0.0)
            sub_scores = sub_scores + 0.3 * new_scores
        
        # 6. Greedy selection with diversity (relaxed criteria)
        # Handle NaN values in sub_scores
        sub_scores = np.nan_to_num(sub_scores, nan=0.0)
        sorted_idx = top_idx[np.argsort(sub_scores)[::-1]]
        selected = [sorted_idx[0]]
        
        # Use a more lenient selection criterion
        redundancy_weight = 0.1  # Reduced from 0.5 to be less aggressive
        min_score_threshold = 1e-6  # Minimum score to consider
        
        for idx in sorted_idx[1:]:
            if len(selected) >= self.n_features: break
            pos_idx = np.where(top_idx == idx)[0][0]
            selected_positions = [np.where(top_idx == s)[0][0] for s in selected]
            redundancy = max(corr[pos_idx, selected_positions]) if selected_positions else 0
            
            # More lenient selection criteria
            current_score = scores[idx]
            adjusted_score = current_score - redundancy_weight * redundancy
            
            # Accept if score is above threshold OR if it's among top features
            if adjusted_score > min_score_threshold or len(selected) < max(10, self.n_features // 10):
                selected.append(idx)
        
        self.selected_features_ = np.array(selected[:self.n_features])
        print(f"Selected {len(self.selected_features_)} features")
        return self
    
    def transform(self, X):
        return X[:, self.selected_features_]


# Usage
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    import os
    
    csv_file = "spatiotemporal_features/features_fast.csv"
    if not os.path.exists(csv_file):
        possible_paths = ["features_fast.csv", "../features_fast.csv", "./features_fast.csv"]
        for path in possible_paths:
            if os.path.exists(path):
                csv_file = path
                break
    
    df = pd.read_csv(csv_file)
    drop_cols = ["video", "category", "species", "n_feats", "feature_type"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
    y = df["species"].values
    
    print(f"Data: {X.shape}, Classes: {len(np.unique(y))}")
    
    # PASS None TO AUTO-SELECT 1/3 FEATURES
    sel = HASTIRGNN(n_features=None)  # Will select 1095 // 3 = 365 features
    X_sel = sel.fit(X, y, feature_cols).transform(X)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    score = cross_val_score(clf, X_sel, y, cv=5).mean()
    print(f"HASTIR-GNN (1/3 features) Accuracy: {score:.4f}")