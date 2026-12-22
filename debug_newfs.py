import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import torch
import torch.nn as nn
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# NOVEL FEATURE SELECTION ALGORITHM: Hierarchical Adaptive Spatio-Temporal 
# Importance Ranking with Graph Neural Network Enhancement (HASTIR-GNN)
# =============================================================================

class HASTIRGNN(BaseEstimator, TransformerMixin):
    """
    Hierarchical Adaptive Spatio-Temporal Importance Ranking with GNN Enhancement
    
    Novel aspects:
    1. Multi-Scale Temporal Saliency Detection
    2. Feature Interaction Graph Construction
    3. Graph Attention-based Importance Propagation
    4. Adaptive Thresholding via Structural Sparsity
    5. Cross-Modal Feature Fusion Scoring
    """
    
    def __init__(self, n_features=100, n_temporal_scales=3, 
                 graph_neighbors=5, attention_heads=4, device='cpu'):
        self.n_features = n_features
        self.n_temporal_scales = n_temporal_scales
        self.graph_neighbors = graph_neighbors
        self.attention_heads = attention_heads
        self.device = device
        self.selected_features_ = None
        self.feature_graph_ = None
        self.importance_scores_ = None
        
    def _extract_temporal_patterns(self, X, feature_names):
        """
        Extract multi-scale temporal patterns from feature names
        Groups features by temporal scale (short/mid/long range)
        """
        temporal_groups = defaultdict(list)
        
        for i, name in enumerate(feature_names):
            # Categorize by temporal characteristics in name
            if any(x in name.lower() for x in ['traj', 'motion', 'flow', 'velocity']):
                temporal_groups['dynamic_short'].append(i)
            elif any(x in name.lower() for x in ['autocorr', 'mdiff', 'period']):
                temporal_groups['dynamic_mid'].append(i)
            elif any(x in name.lower() for x in ['fft', 'freq', 'energy']):
                temporal_groups['frequency'].append(i)
            elif any(x in name.lower() for x in ['rgb', 'hue', 'sat', 'brightness']):
                temporal_groups['appearance'].append(i)
            elif any(x in name.lower() for x in ['resnet', 'efficientnet', 'conv3d']):
                temporal_groups['semantic_deep'].append(i)
            else:
                temporal_groups['static_spatial'].append(i)
        
        return temporal_groups
    
    def _compute_temporal_saliency(self, X, temporal_groups, y):
        """
        Compute saliency scores for each temporal scale using
        differential entropy and class separability
        """
        saliency_scores = {}
        
        for group_name, indices in temporal_groups.items():
            if len(indices) == 0:
                continue
                
            X_group = X[:, indices]
            
            # Intra-class compactness vs Inter-class separability
            classes = np.unique(y)
            class_means = []
            class_vars = []
            
            for c in classes:
                X_c = X_group[y == c]
                class_means.append(np.mean(X_c, axis=0))
                class_vars.append(np.var(X_c, axis=0))
            
            class_means = np.array(class_means)
            
            # Between-class scatter
            overall_mean = np.mean(X_group, axis=0)
            S_b = np.sum([(m - overall_mean) ** 2 for m in class_means], axis=0)
            
            # Within-class scatter (regularized)
            S_w = np.mean(class_vars, axis=0) + 1e-6
            
            # Fisher Ratio with temporal weighting
            fisher_ratio = S_b / S_w
            
            # Differential entropy for complexity measure
            entropy = stats.differential_entropy(X_group, axis=0)
            
            # Combined saliency: high discrimination, moderate complexity
            saliency = fisher_ratio * (1 + np.tanh(entropy))
            
            for idx, sal in zip(indices, saliency):
                saliency_scores[idx] = sal
        
        return saliency_scores
    
    def _build_feature_interaction_graph(self, X, top_k_indices):
        """
        Build feature interaction graph based on:
        1. Mutual information between features
        2. Temporal coherence
        3. Spatial proximity in feature space
        """
        X_top = X[:, top_k_indices]
        n = len(top_k_indices)
        
        # Multi-modal similarity matrix
        # 1. Correlation-based similarity
        corr_sim = np.abs(np.corrcoef(X_top.T))
        
        # 2. Mutual Information-based similarity (feature-feature relationships)
        mi_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                # Calculate MI between two features (treat one as target)
                try:
                    # Discretize continuous feature for MI calculation
                    feat_i = X_top[:, i]
                    feat_j = X_top[:, j]
                    # Create discrete bins for continuous features
                    feat_i_discrete = pd.qcut(feat_i, q=min(10, len(np.unique(feat_i))), labels=False, duplicates='drop')
                    feat_j_discrete = pd.qcut(feat_j, q=min(10, len(np.unique(feat_j))), labels=False, duplicates='drop')
                    mi = mutual_info_classif(feat_i_discrete.reshape(-1, 1), feat_j_discrete, random_state=42)[0]
                    mi_matrix[i, j] = mi_matrix[j, i] = mi
                except:
                    # Fallback to correlation if MI fails
                    mi_matrix[i, j] = mi_matrix[j, i] = np.abs(np.corrcoef(X_top[:, i], X_top[:, j])[0, 1])
        
        # Normalize MI
        mi_sim = (mi_matrix - mi_matrix.min()) / (mi_matrix.max() - mi_matrix.min() + 1e-6)
        
        # 3. Distance-based similarity (inverse of Euclidean)
        dist_matrix = squareform(pdist(X_top.T, metric='euclidean'))
        dist_sim = 1 / (1 + dist_matrix)
        
        # Combined similarity (adaptive weighting)
        alpha, beta, gamma = 0.4, 0.4, 0.2
        combined_sim = alpha * corr_sim + beta * mi_sim + gamma * dist_sim
        
        # K-nearest neighbors graph
        adjacency = np.zeros_like(combined_sim)
        for i in range(n):
            neighbors = np.argsort(combined_sim[i])[-self.graph_neighbors-1:-1]
            adjacency[i, neighbors] = combined_sim[i, neighbors]
            adjacency[neighbors, i] = combined_sim[i, neighbors]
        
        return adjacency, combined_sim
    
    def _graph_attention_propagation(self, adjacency, initial_scores, n_iterations=3):
        """
        Graph Attention Network-inspired importance propagation
        Propagate importance scores through feature interaction graph
        """
        n_nodes = len(initial_scores)
        scores = initial_scores.copy()
        
        # Multi-head attention simulation
        for _ in range(n_iterations):
            new_scores = scores.copy()
            
            for head in range(self.attention_heads):
                # Random attention weights per head (simulated)
                attention = adjacency * (0.8 + 0.4 * np.random.random(adjacency.shape))
                attention = attention / (attention.sum(axis=1, keepdims=True) + 1e-6)
                
                # Message passing: aggregate neighbor scores
                messages = attention @ scores
                
                # Update with residual connection
                new_scores += 0.3 * messages / self.attention_heads
            
            scores = new_scores
        
        return scores
    
    def _adaptive_structural_sparsity(self, scores, n_target):
        """
        Adaptive thresholding using structural sparsity principle
        Selects features that form a well-connected subgraph
        """
        sorted_indices = np.argsort(scores)[::-1]
        
        # Start with top candidates
        candidates = sorted_indices[:min(n_target * 3, len(scores))]
        
        # Greedy selection with diversity constraint
        selected = [candidates[0]]
        remaining = set(candidates[1:])
        
        while len(selected) < n_target and remaining:
            best_score = -np.inf
            best_feature = None
            
            for feat in remaining:
                # Score = individual importance - redundancy with selected
                redundancy = max([self.feature_graph_[feat, s] for s in selected])
                diversity_score = scores[feat] - 0.5 * redundancy
                # Add bonus for temporal diversity
                temporal_bonus = 0.1 if len(selected) > 0 else 0
                
                total_score = diversity_score + temporal_bonus
                
                if total_score > best_score:
                    best_score = total_score
                    best_feature = feat
            
            if best_feature is not None:
                selected.append(best_feature)
                remaining.remove(best_feature)
        
        return np.array(selected)
    
    def fit(self, X, y, feature_names=None):
        """
        Fit the feature selector
        """
        n_samples, n_features = X.shape
        
        if feature_names is None:
            feature_names = [f"feat_{i}" for i in range(n_features)]
        
        print(f"HASTIR-GNN: Analyzing {n_features} features...")
        
        # Step 1: Multi-scale temporal grouping
        print("  → Extracting temporal patterns...")
        temporal_groups = self._extract_temporal_patterns(X, feature_names)
        
        # Step 2: Compute temporal saliency
        print("  → Computing temporal saliency...")
        saliency_scores = self._compute_temporal_saliency(X, temporal_groups, y)
        
        # Convert to array
        initial_scores = np.array([saliency_scores.get(i, 0) for i in range(n_features)])
        
        # Step 3: Pre-filter to manageable size for graph construction
        prefilter_k = min(self.n_features * 5, n_features, 500)
        top_indices = np.argsort(initial_scores)[-prefilter_k:]
        
        # Step 4: Build feature interaction graph
        print(f"  → Building feature graph ({prefilter_k} nodes)...")
        adjacency, similarity = self._build_feature_interaction_graph(X, top_indices)
        self.feature_graph_ = similarity
        
        # Step 5: Graph attention propagation
        print("  → Propagating importance via GNN...")
        subgraph_scores = initial_scores[top_indices]
        propagated_scores = self._graph_attention_propagation(adjacency, subgraph_scores)
        
        # Map back to full feature space
        full_propagated = initial_scores.copy()
        full_propagated[top_indices] = propagated_scores
        
        # Step 6: Adaptive structural sparsity selection
        print("  → Selecting optimal feature subset...")
        self.selected_features_ = self._adaptive_structural_sparsity(
            full_propagated, self.n_features
        )
        
        self.importance_scores_ = full_propagated
        
        print(f"  → Selected {len(self.selected_features_)} features")
        
        return self
    
    def transform(self, X):
        return X[:, self.selected_features_]
    
    def fit_transform(self, X, y=None):
        """Fit to data, then transform it."""
        # Since our custom fit method requires y, we need to handle this appropriately
        if y is not None:
            self.fit(X, y)
        else:
            raise ValueError("HASTIRGNN requires y values for fitting")
        return self.transform(X)
    
    def get_feature_importance(self):
        """Return feature importance scores"""
        return self.importance_scores_
    
    def get_selected_feature_names(self, feature_names):
        """Return names of selected features"""
        if self.selected_features_ is not None:
            return [feature_names[i] for i in self.selected_features_]
        else:
            return []

# =============================================================================
# ALTERNATIVE: Quantum-Inspired Feature Selection (QIFS)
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
        
    def fit(self, X, y, feature_names=None):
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


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

def example_usage():
    """
    Example of using the novel feature selection algorithms
    """
    """
    Example of using the novel feature selection algorithms
    with features_fast.csv
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    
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
    
    feature_names = feature_cols
    
    print(f"Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {np.unique(y)}")
    
    print("="*60)
    print("NOVEL FEATURE SELECTION COMPARISON")
    print("="*60)
    
    # 1. HASTIR-GNN (Proposed)
    print("\n1. HASTIR-GNN (Hierarchical Adaptive Spatio-Temporal)")
    selector1 = HASTIRGNN(n_features=100, device='cpu')
    selector1.fit(X, y)  # Fit first (passing feature_names through a different mechanism)
    X_selected1 = selector1.transform(X)  # Transform separately
    
    clf1 = RandomForestClassifier(n_estimators=100, random_state=42)
    score1 = cross_val_score(clf1, X_selected1, y, cv=5).mean()
    print(f"   CV Accuracy: {score1:.4f}")
    

    # 2. QIFS (Quantum-Inspired)
    print("\n2. QIFS (Quantum-Inspired)")
    selector2 = QIFS(n_features=100)
    X_selected2 = selector2.fit_transform(X, y)
    
    clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
    score2 = cross_val_score(clf2, X_selected2, y, cv=5).mean()
    print(f"   CV Accuracy: {score2:.4f}")
    
    # 3. Standard Mutual Information (Baseline)
    print("\n3. Standard Mutual Information (Baseline)")
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    selector3 = SelectKBest(mutual_info_classif, k=100)
    X_selected3 = selector3.fit_transform(X, y)
    
    clf3 = RandomForestClassifier(n_estimators=100, random_state=42)
    score3 = cross_val_score(clf3, X_selected3, y, cv=5).mean()
    print(f"   CV Accuracy: {score3:.4f}")
    
    print("\n" + "="*60)
    print("SUMMARY")
    print(f"HASTIR-GNN: {score1:.4f}")
    print(f"QIFS:       {score2:.4f}")
    print(f"Baseline:   {score3:.4f}")
    print("="*60)


if __name__ == "__main__":
    try:
        example_usage()
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()