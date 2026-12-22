import numpy as np
import pandas as pd
from newfs1 import HASTIRGNN
import os

# Debug the feature selection process
print("Debugging HASTIR-GNN feature selection...")

csv_file = "spatiotemporal_features/features_fast.csv"
df = pd.read_csv(csv_file)
drop_cols = ["video", "category", "species", "n_feats", "feature_type"]
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
y = df["species"].values

print(f"Data shape: {X.shape}")
print(f"Target features: {X.shape[1] // 3} (1/3 ratio)")

# Create a debug version to see what's happening
sel = HASTIRGNN(n_features=None)
n_samples, n_features = X.shape
sel.n_features = max(1, n_features // 3)

print(f"\n=== DEBUGGING FEATURE SELECTION ===")
print(f"Pre-filtering to top {sel.n_features * 2} candidates...")

# Run the selection process step by step
feature_names = feature_cols or [f"f{i}" for i in range(n_features)]

# 1. Temporal grouping & saliency
groups = {'dynamic': [], 'freq': [], 'appear': [], 'deep': [], 'other': []}
for i, name in enumerate(feature_names):
    n = name.lower()
    if any(x in n for x in ['traj', 'motion', 'flow']): groups['dynamic'].append(i)
    elif any(x in n for x in ['fft', 'freq']): groups['freq'].append(i)
    elif any(x in n for x in ['rgb', 'hue']): groups['appear'].append(i)
    elif any(x in n for x in ['resnet', 'efficient']): groups['deep'].append(i)
    else: groups['other'].append(i)

print(f"Group sizes: {[(k, len(v)) for k, v in groups.items()]}")

# 2. Compute saliency per group
scores = np.zeros(n_features)
for indices in groups.values():
    if not indices: continue
    Xg = X[:, indices]
    Sb = np.var([Xg[y==c].mean(axis=0) for c in np.unique(y)], axis=0)
    Sw = np.mean([Xg[y==c].var(axis=0) for c in np.unique(y)], axis=0) + 1e-6
    fisher = Sb / Sw
    from scipy import stats
    ent = stats.differential_entropy(Xg, axis=0)
    ent = np.nan_to_num(ent, nan=0)
    for idx, s in zip(indices, fisher * (1 + np.tanh(ent))):
        scores[idx] = s

# 3. Pre-filter top candidates (2x target)
top_k = min(sel.n_features * 2, n_features)
top_idx = np.argsort(scores)[-top_k:]
X_top = X[:, top_idx]

print(f"Top {top_k} candidates selected")
print(f"Score range: [{scores[top_idx].min():.4f}, {scores[top_idx].max():.4f}]")
print(f"Average score: {scores[top_idx].mean():.4f}")

# 4. Fast graph construction
corr = np.abs(np.corrcoef(X_top.T))
np.fill_diagonal(corr, 0)

# 5. Graph propagation
sub_scores = scores[top_idx].copy()
for _ in range(2):
    attn = np.zeros_like(corr)
    for i in range(top_k):
        neighbors = np.argsort(corr[i])[-sel.graph_neighbors:]
        attn[i, neighbors] = corr[i, neighbors]
    attn = attn / (attn.sum(axis=1, keepdims=True) + 1e-6)
    sub_scores = sub_scores + 0.3 * (attn @ sub_scores)

print(f"Sub-scores range after propagation: [{sub_scores.min():.4f}, {sub_scores.max():.4f}]")
print(f"Sub-scores mean: {sub_scores.mean():.4f}")

# 6. Greedy selection with diversity - THIS IS THE PROBLEMATIC PART
sorted_idx = top_idx[np.argsort(sub_scores)[::-1]]
selected = [sorted_idx[0]]

print(f"\n=== GREEDY SELECTION ANALYSIS ===")
print(f"First selected feature (index {sorted_idx[0]}): score = {scores[sorted_idx[0]]:.4f}")

# Analyze why features are being rejected
rejection_count = 0
acceptance_count = 0
rejection_reasons = []

for i, idx in enumerate(sorted_idx[1:]):
    if len(selected) >= sel.n_features: 
        print(f"Reached target of {sel.n_features} features")
        break
    
    pos_idx = np.where(top_idx == idx)[0][0]
    selected_positions = [np.where(top_idx == s)[0][0] for s in selected]
    redundancy = max(corr[pos_idx, selected_positions]) if selected_positions else 0
    
    score_term = scores[idx]
    redundancy_term = 0.5 * redundancy
    final_score = score_term - redundancy_term
    
    if final_score > 0:
        selected.append(idx)
        acceptance_count += 1
        if acceptance_count <= 5:  # Show first few acceptances
            print(f"Accepted feature {len(selected)} (index {idx}): score={score_term:.4f}, redundancy={redundancy_term:.4f}, final={final_score:.4f}")
    else:
        rejection_count += 1
        if rejection_count <= 10:  # Show first few rejections
            rejection_reasons.append(f"Feature {idx}: score={score_term:.4f}, redundancy={redundancy_term:.4f}, final={final_score:.4f}")
        elif rejection_count == 11:
            print(f"... and {rejection_count-10} more rejections")

print(f"\n=== SUMMARY ===")
print(f"Total candidates: {len(sorted_idx)}")
print(f"Features selected: {len(selected)}")
print(f"Features rejected: {rejection_count}")
print(f"Target features: {sel.n_features}")

if rejection_reasons:
    print(f"\nFirst 10 rejection reasons:")
    for reason in rejection_reasons[:10]:
        print(f"  {reason}")

# Show the actual selected features
print(f"\nSelected feature indices: {selected}")
print(f"Selected feature scores: {[scores[i] for i in selected]}")