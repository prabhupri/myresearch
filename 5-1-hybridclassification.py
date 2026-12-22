import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (classification_report, accuracy_score, f1_score, 
                            confusion_matrix, balanced_accuracy_score)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ===============================
# CONFIGURATION
# ===============================
INPUT_CSV = "spatiotemporal_features/features_augmented.csv"
OUTPUT_ROOT = "classification_results_flat"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 300
BATCH_SIZE = 32
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.6  # Increased for small dataset
PATIENCE = 50  # Increased patience

# ===============================
# MODEL DEFINITIONS
# ===============================
class ImprovedTabularNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=[256, 128, 64], dropout=DROPOUT):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        self.network = nn.Sequential(*layers)
        self.out = nn.Linear(prev_dim, output_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.out(self.network(x))


class FlatClassifier:
    """
    Flat classifier that predicts species directly.
    Uses category as a feature instead of hierarchical structure.
    """
    def __init__(self, input_dim, output_dim, device="cpu"):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.device = device
        self.model = None
        self.history = {'train_loss': [], 'val_acc': [], 'val_f1': []}
        
    def fit(self, X, y, class_weights=None, sample_weights=None):
        # Split with stratification
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        # Convert to tensors
        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.long)
        
        # Create weighted sampler for imbalanced data
        if sample_weights is not None:
            # Get sample weights for training set
            train_weights = sample_weights[y_train]
            sampler = WeightedRandomSampler(train_weights, len(train_weights), replacement=True)
            train_loader = DataLoader(
                TensorDataset(X_train_t, y_train_t),
                batch_size=BATCH_SIZE, sampler=sampler
            )
        else:
            train_loader = DataLoader(
                TensorDataset(X_train_t, y_train_t),
                batch_size=BATCH_SIZE, shuffle=True
            )
        
        val_loader = DataLoader(
            TensorDataset(X_val_t, y_val_t),
            batch_size=BATCH_SIZE, shuffle=False
        )
        
        # Model
        self.model = ImprovedTabularNN(self.input_dim, self.output_dim).to(self.device)
        
        # Loss with class weights
        if class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, 
                               weight_decay=WEIGHT_DECAY)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LEARNING_RATE, epochs=EPOCHS,
            steps_per_epoch=len(train_loader), pct_start=0.3
        )
        
        # Training loop with early stopping
        best_f1 = 0
        patience_counter = 0
        best_state = None
        
        for epoch in range(EPOCHS):
            # Train
            self.model.train()
            train_loss = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
            
            # Validate
            self.model.eval()
            val_preds = []
            val_true = []
            val_loss = 0
            
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    logits = self.model(xb)
                    val_loss += criterion(logits, yb).item()
                    
                    preds = torch.argmax(logits, dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_true.extend(yb.cpu().numpy())
            
            val_acc = accuracy_score(val_true, val_preds)
            val_f1 = f1_score(val_true, val_preds, average='macro')
            
            self.history['train_loss'].append(train_loss / len(train_loader))
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            
            # Early stopping based on F1 (better for imbalanced data)
            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
            
            if patience_counter >= PATIENCE:
                print(f"    Early stopping at epoch {epoch+1}")
                break
        
        if best_state:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        
        return self
    
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
    
    def predict_proba(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()


# ===============================
# PREPROCESSING
# ===============================
def preprocess_data(df):
    print("--- Preprocessing ---")
    
    # Identify columns
    drop_cols = ["video", "category", "species", "n_feats"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    # Remove problematic features with extreme values
    problematic = ['grad0_energy', 'grad1_energy', 'grad2_energy']
    feature_cols = [c for c in feature_cols if not any(p in c for p in problematic)]
    
    print(f"Features after removing problematic ones: {len(feature_cols)}")
    
    # Convert to numeric
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').values
    y_cat = df["category"].values
    y_spec = df["species"].values
    
    # Remove rows with NaN
    valid_mask = ~np.isnan(X).any(axis=1)
    X = X[valid_mask]
    y_cat = y_cat[valid_mask]
    y_spec = y_spec[valid_mask]
    
    # Log transform high-variance features
    feature_vars = np.var(X, axis=0)
    high_var_idx = np.where(feature_vars > np.percentile(feature_vars, 90))[0]
    print(f"Log-transforming {len(high_var_idx)} high-variance features")
    for idx in high_var_idx:
        X[:, idx] = np.sign(X[:, idx]) * np.log1p(np.abs(X[:, idx]))
    
    # Encode labels
    le_cat = LabelEncoder()
    y_cat_enc = le_cat.fit_transform(y_cat)
    
    le_spec = LabelEncoder()
    y_spec_enc = le_spec.fit_transform(y_spec)
    
    # Add category as a one-hot feature (key improvement!)
    # This gives the model direct access to category information
    cat_onehot = np.zeros((len(y_cat_enc), len(le_cat.classes_)))
    cat_onehot[np.arange(len(y_cat_enc)), y_cat_enc] = 1
    
    X = np.hstack([X, cat_onehot])
    print(f"Final feature dimension (with category): {X.shape[1]}")
    
    return X, y_spec_enc, le_spec, feature_cols


def select_features(X_train, y_train, X_test, n_features=150):
    """Select features using mutual information"""
    selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)
    
    # Get selected feature mask
    selected_mask = selector.get_support()
    
    return X_train_sel, X_test_sel, selected_mask


# ===============================
# MAIN CLASSIFICATION
# ===============================
def run_flat_classification():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found")
        return
    
    # Load data
    df = pd.read_csv(INPUT_CSV)
    X, y, le_spec, feature_names = preprocess_data(df)
    species_names = le_spec.classes_
    n_classes = len(species_names)
    
    print(f"\nSpecies: {species_names}")
    print(f"Total samples: {len(X)}")
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    fold_results = []
    all_y_true = []
    all_y_pred = []
    
    print("\n" + "="*60)
    print("STARTING 5-FOLD CROSS-VALIDATION")
    print("="*60)
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold+1}/5")
        print(f"{'='*60}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Feature selection (keep category features - last 2 columns)
        print(f"\n  Feature selection...")
        n_features = min(850, X_train.shape[1] - 2)  # Reserve last 2 for category
        X_train_fs, X_test_fs, mask = select_features(
            X_train[:, :-2], y_train, X_test[:, :-2], n_features
        )
        
        # Re-append category features
        X_train_final = np.hstack([X_train_fs, X_train[:, -2:]])
        X_test_final = np.hstack([X_test_fs, X_test[:, -2:]])
        
        print(f"  Using {X_train_final.shape[1]} features")
        
        # Scale features (don't scale one-hot category features)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_final[:, :-2])
        X_test_scaled = scaler.transform(X_test_final[:, :-2])
        
        # Re-append unscaled category features
        X_train_scaled = np.hstack([X_train_scaled, X_train_final[:, -2:]])
        X_test_scaled = np.hstack([X_test_scaled, X_test_final[:, -2:]])
        
        # Compute class weights (inverse frequency)
        class_counts = np.bincount(y_train)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * n_classes
        
        # Compute sample weights for weighted sampling
        sample_weights = class_weights[y_train]
        
        print(f"  Class weights: {dict(zip(range(n_classes), class_weights.round(3)))}")
        
        # Train flat classifier
        print(f"  Training flat classifier...")
        clf = FlatClassifier(X_train_scaled.shape[1], n_classes, DEVICE)
        clf.fit(X_train_scaled, y_train, class_weights=class_weights, sample_weights=sample_weights)
        
        # Predict
        y_pred = clf.predict(X_test_scaled)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"\n  Results:")
        print(f"    Accuracy: {acc:.4f}")
        print(f"    Balanced Accuracy: {bal_acc:.4f}")
        print(f"    F1 Macro: {f1:.4f}")
        
        fold_results.append({'accuracy': acc, 'balanced_acc': bal_acc, 'f1_macro': f1})
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
    
    # Final summary
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    results_df = pd.DataFrame(fold_results)
    print("\nCross-Validation Metrics (mean ± std):")
    for col in results_df.columns:
        print(f"  {col}: {results_df[col].mean():.4f} ± {results_df[col].std():.4f}")
    
    # Classification report
    print("\nClassification Report:")
    report = classification_report(all_y_true, all_y_pred, target_names=species_names)
    print(report)
    
    # Save
    df_report = pd.DataFrame(classification_report(
        all_y_true, all_y_pred, target_names=species_names, output_dict=True
    )).transpose()
    df_report.to_csv(os.path.join(OUTPUT_ROOT, "classification_report.csv"))
    
    # Confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=species_names, yticklabels=species_names)
    plt.title('Confusion Matrix (Flat Classifier)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_ROOT, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(species_names)), per_class_acc)
    plt.xticks(range(len(species_names)), species_names, rotation=45, ha='right')
    plt.ylabel('Accuracy')
    plt.title('Per-Class Accuracy')
    plt.ylim(0, 1)
    
    # Color bars by accuracy
    for i, bar in enumerate(bars):
        if per_class_acc[i] < 0.3:
            bar.set_color('red')
        elif per_class_acc[i] < 0.6:
            bar.set_color('orange')
        else:
            bar.set_color('green')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_ROOT, "per_class_accuracy.png"), dpi=300)
    plt.close()
    
    print(f"\nSaved results to {OUTPUT_ROOT}/")
    
    return results_df


if __name__ == "__main__":
    run_flat_classification()