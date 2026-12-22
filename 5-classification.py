import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                            roc_auc_score, confusion_matrix)
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===============================
# CONFIGURATION
# ===============================
INPUT_CSV = "spatiotemporal_features/features_fast.csv"
BASE_OUTPUT_ROOT = "classification_results"
os.makedirs(BASE_OUTPUT_ROOT, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 30
BATCH_SIZE = 64

# ===============================
# MODELS
# ===============================
class SklearnPyTorchWrapper:
    def __init__(self, model, device="cpu", epochs=EPOCHS, lr=1e-3, weight_decay=1e-3):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay

    def fit(self, X, y):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.long).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            return torch.softmax(self.model(X_tensor), dim=1).cpu().numpy()


class TabResNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.ReLU()
        )
        self.out = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        return self.out(self.net(x))


# BUG FIX: FT-Transformer - replaced inefficient per-feature embeddings with shared embedding
class FTTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, d_token=16, n_layers=2):
        super().__init__()
        # BUG WAS HERE: Using ModuleList with input_dim separate Linear layers (1095 layers!)
        # FIX: Use a single shared embedding layer that projects all features at once
        self.feature_embedding = nn.Linear(1, d_token)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
        
        encoder = nn.TransformerEncoderLayer(d_model=d_token, nhead=2, dim_feedforward=32, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers=n_layers)
        self.head = nn.Linear(d_token, output_dim)

    def forward(self, x):
        B, N = x.shape
        # Reshape to [B*N, 1] for shared embedding, then back to [B, N, d_token]
        x_reshaped = x.reshape(B * N, 1)  # [B*N, 1]
        tokens = self.feature_embedding(x_reshaped).reshape(B, N, -1)  # [B, N, d_token]
        
        cls = self.cls.expand(B, -1, -1)
        out = self.transformer(torch.cat([cls, tokens], dim=1))
        return self.head(out[:, 0, :])


class DCNv2(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.w = nn.Parameter(torch.randn(input_dim))
        self.b = nn.Parameter(torch.zeros(input_dim))
        self.deep = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU())
        self.head = nn.Linear(input_dim + 64, output_dim)

    def forward(self, x):
        cross = x * (x @ self.w).unsqueeze(1) + self.b
        return self.head(torch.cat([cross, self.deep(x)], dim=1))


# ===============================
# METRICS & PLOTTING
# ===============================
def compute_metrics(y_true, y_pred, y_prob):
    unique_classes = len(np.unique(y_true))
    if unique_classes == 2:
        roc_auc = roc_auc_score(y_true, y_prob[:, 1])
    elif unique_classes > 2:
        roc_auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
    else:
        roc_auc = 0
    
    # Use string value for zero_division to satisfy type checker
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average='weighted', zero_division='warn'),
        "Recall": recall_score(y_true, y_pred, average='weighted', zero_division='warn'),
        "F1": f1_score(y_true, y_pred, average='weighted', zero_division='warn'),
        "ROC-AUC": roc_auc
    }


def plot_curves(results, y_test, classes, save_dir):
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        if len(classes) == 2:
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, _ = roc_curve(y_test, res['prob'][:, 1])
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.legend()
    plt.savefig(os.path.join(save_dir, "roc.png"))
    plt.close()
    
    for name, res in results.items():
        cm = confusion_matrix(y_test, res['pred'])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        plt.title(f"CM: {name}")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"cm_{name}.png"))
        plt.close()


# ===============================
# VISUALIZATION FUNCTIONS
# ===============================
def load_video_frames(video_path, max_frames=10):
    """Load a subset of frames from video for visualization"""
    import cv2
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or frame_count >= max_frames:
            break
        # Convert BGR to RGB for matplotlib
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        frame_count += 1
    
    cap.release()
    return frames

def visualize_predictions_with_frames(df, y_true, y_pred, y_prob, model_name, target_name, save_dir, video_col='video'):
    """Create visualizations showing frames with expected and predicted labels"""
    import cv2
    from pathlib import Path
    
    # Create output directory for visualizations
    viz_dir = os.path.join(save_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    
    # Get unique videos in this subset
    unique_videos = df[video_col].unique()
    
    for i, video_path in enumerate(unique_videos[:5]):  # Process first 5 videos to avoid too many files
        # Get the corresponding data for this video
        video_mask = df[video_col] == video_path
        video_indices = df[video_mask].index.tolist()
        
        if len(video_indices) == 0:
            continue
            
        # Take the first occurrence of this video in the test set
        sample_idx = video_indices[0]
        if sample_idx >= len(y_true):
            continue
            
        # Extract video filename without extension for identification
        video_filename = Path(video_path).stem
        if video_filename.endswith('_appearance'):
            video_filename = video_filename[:-11]  # Remove '_appearance' suffix to get original identifier
        
        # Try to load actual video frames (look for original video file)
        original_video_path = None
        possible_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_dir = os.path.dirname(video_path)
        video_base_name = os.path.splitext(os.path.basename(video_path))[0]
        if video_base_name.endswith('_appearance'):
            video_base_name = video_base_name[:-11]  # Remove '_appearance' suffix
            
        # Look for original video file in the same directory
        for ext in possible_extensions:
            candidate_path = os.path.join(video_dir, video_base_name + ext)
            if os.path.exists(candidate_path):
                original_video_path = candidate_path
                break
        
        # If original video not found, try to load from features file name
        if not original_video_path:
            # Look in the main video directories based on the dataset structure
            main_dirs = [r"D:\Animals dataset\Video\Wild", r"D:\Animals dataset\Video\Domestic"]
            for main_dir in main_dirs:
                for root, dirs, files in os.walk(main_dir):
                    for file in files:
                        if video_base_name in file and any(file.lower().endswith(ext) for ext in possible_extensions):
                            original_video_path = os.path.join(root, file)
                            break
                    if original_video_path:
                        break
                if original_video_path:
                    break

        frames = []
        if original_video_path and os.path.exists(original_video_path):
            frames = load_video_frames(original_video_path, max_frames=5)
        else:
            print(f"Warning: Original video file not found for {video_path}, using placeholder frames")
            # Create placeholder frames if original video not found
            frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(3)]

        # Get predictions for this video's data
        true_label = y_true[sample_idx]
        pred_label = y_pred[sample_idx]
        
        # Define pred_prob here to avoid the unbound variable error
        if len(y_prob) > sample_idx:
            pred_prob = y_prob[sample_idx]
        else:
            pred_prob = [0] * len(np.unique(y_true))
        
        # Create visualization
        fig, axes = plt.subplots(2, len(frames) if frames else 1, figsize=(5*len(frames) if frames else 5, 10))
        if len(frames) == 1:
            axes = axes.reshape(-1, 1)
        elif len(frames) == 0:
            print(f"No frames to display for {video_path}")
            continue

        # Display frames in top row
        for j, frame in enumerate(frames):
            axes[0, j].imshow(frame)
            axes[0, j].set_title(f"Frame {j+1}\nVideo: {video_filename}", fontsize=10)
            axes[0, j].axis('off')

        # Display prediction info in bottom row
        for j in range(len(frames)):
            # Show prediction confidence
            conf_text = f"True: {true_label}\nPred: {pred_label}\nConf: {np.max(pred_prob):.2f}"
            axes[1, j].text(0.1, 0.5, conf_text, transform=axes[1, j].transAxes, 
                           fontsize=12, verticalalignment='center',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
            axes[1, j].set_xlim(0, 1)
            axes[1, j].set_ylim(0, 1)
            axes[1, j].axis('off')

        plt.suptitle(f"{model_name} - {target_name} Prediction Visualization\nVideo: {video_filename}\n"
                     f"True Label: {true_label}, Predicted: {pred_label}", fontsize=14)
        plt.tight_layout()
        
        # Save with original video identifier to comply with project spec
        output_filename = f"predictions_with_frames_{video_filename}_{model_name.replace(' ', '_')}.png"
        output_path = os.path.join(viz_dir, output_filename)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization: {output_filename}")

def visualize_predictions_comparison(df, y_true, y_pred, y_prob, model_name, target_name, save_dir, video_col='video'):
    """Create a comprehensive visualization comparing predictions with ground truth"""
    import cv2
    from pathlib import Path
    
    # Create output directory for visualizations
    viz_dir = os.path.join(save_dir, "comparisons")
    os.makedirs(viz_dir, exist_ok=True)
    
    # Sample some examples to visualize
    n_samples = min(12, len(y_true))  # Max 12 samples to avoid overcrowding
    indices = np.random.choice(len(y_true), n_samples, replace=False)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        if i >= len(axes):
            break
            
        # Get video path for this sample
        video_path = df.iloc[idx][video_col]
        video_filename = Path(video_path).stem
        if video_filename.endswith('_appearance'):
            video_filename = video_filename[:-11]  # Remove '_appearance' suffix to get original identifier
        
        # Try to get a frame from the video
        frames = []
        original_video_path = None
        possible_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_dir = os.path.dirname(video_path)
        video_base_name = os.path.splitext(os.path.basename(video_path))[0]
        if video_base_name.endswith('_appearance'):
            video_base_name = video_base_name[:-11]  # Remove '_appearance' suffix
            
        # Look for original video file in the same directory
        for ext in possible_extensions:
            candidate_path = os.path.join(video_dir, video_base_name + ext)
            if os.path.exists(candidate_path):
                original_video_path = candidate_path
                break
        
        # If original video not found, try to load from features file name
        if not original_video_path:
            # Look in the main video directories based on the dataset structure
            main_dirs = [r"D:\Animals dataset\Video\Wild", r"D:\Animals dataset\Video\Domestic"]
            for main_dir in main_dirs:
                for root, dirs, files in os.walk(main_dir):
                    for file in files:
                        if video_base_name in file and any(file.lower().endswith(ext) for ext in possible_extensions):
                            original_video_path = os.path.join(root, file)
                            break
                    if original_video_path:
                        break
                if original_video_path:
                    break

        frame = None
        if original_video_path and os.path.exists(original_video_path):
            temp_frames = load_video_frames(original_video_path, max_frames=1)
            if temp_frames:
                frame = temp_frames[0]
        else:
            # Create a colored rectangle representing the video
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
            color_map = {'Domestic': [255, 100, 100], 'Wild': [100, 255, 100]}  # Red for Domestic, Green for Wild
            # Simple heuristic to assign color based on label if it's binary classification
            if 'cat' in str(y_true[idx]).lower() or 'dom' in str(y_true[idx]).lower():
                frame[:, :] = [255, 100, 100]  # Domestic red
            else:
                frame[:, :] = [100, 255, 100]  # Wild green

        if frame is not None:
            axes[i].imshow(frame)
            # Add prediction info as text overlay
            true_label = y_true[idx]
            pred_label = y_pred[idx]
            conf = np.max(y_prob[idx]) if len(y_prob) > idx else 0
            
            # Color code based on correctness
            color = 'green' if true_label == pred_label else 'red'
            axes[i].text(0.05, 0.95, f'True: {true_label}\nPred: {pred_label}\nConf: {conf:.2f}', 
                        transform=axes[i].transAxes, fontsize=9, color=color,
                        verticalalignment='top',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
            axes[i].set_title(f'Video: {video_filename}', fontsize=9)
            axes[i].axis('off')
        else:
            axes[i].text(0.5, 0.5, f'No Frame\nTrue: {y_true[idx]}\nPred: {y_pred[idx]}', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[i].transAxes, fontsize=10)
            axes[i].set_title(f'Video: {video_filename}', fontsize=9)
            axes[i].axis('off')

    plt.suptitle(f"{model_name} - {target_name} Prediction Comparison\nGreen=Correct, Red=Incorrect", fontsize=16)
    plt.tight_layout()
    
    # Save with original video identifier to comply with project spec
    output_filename = f"prediction_comparison_{target_name}_{model_name.replace(' ', '_')}.png"
    output_path = os.path.join(viz_dir, output_filename)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison visualization: {output_filename}")


# ===============================
# MAIN RUNNER
# ===============================
def run_experiment(target_name, output_folder, df):
    print(f"\n>>> {target_name} Classification <<<")
    save_dir = os.path.join(BASE_OUTPUT_ROOT, output_folder)
    os.makedirs(save_dir, exist_ok=True)
    
    drop_cols = ["video", "category", "species", "feature_type", "n_feats"]
    feature_cols = [c for c in df.columns if c not in drop_cols and df[c].dtype in ['float64', 'float32', 'int64']]
    
    X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y_raw = df[target_name].values
    
    counts = pd.Series(y_raw).value_counts()
    valid = counts[counts >= 5].index
    mask = df[target_name].isin(valid)
    X, y_raw, df_filtered = X[mask], y_raw[mask], df[mask].reset_index(drop=True)
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = le.classes_
    print(f"Classes: {classes}, Samples: {len(X)}")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_results = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"Fold {fold+1}/5")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        df_test = df_filtered.iloc[test_idx].reset_index(drop=True)
        
        # Feature selection - keep this, it's fast enough with k=100
        X_train = VarianceThreshold().fit_transform(X_train)
        X_test = VarianceThreshold().fit_transform(X_test)
        
        k = min(100, X_train.shape[1])
        selector = SelectKBest(mutual_info_classif, k=k)
        X_train = selector.fit_transform(X_train, y_train)
        X_test = selector.transform(X_test)
        
        try:
            X_train, y_train = SMOTE(k_neighbors=min(3, min(np.bincount(y_train))-1), random_state=42).fit_resample(X_train, y_train)
        except:
            pass
        
        scaler = QuantileTransformer(output_distribution='normal', random_state=42)
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        input_dim = X_train.shape[1]
        models = {
            "TabResNet": SklearnPyTorchWrapper(TabResNet(input_dim, len(classes)), DEVICE, EPOCHS),
            "FT-Transformer": SklearnPyTorchWrapper(FTTransformer(input_dim, len(classes)), DEVICE, 10),
            "DCNv2": SklearnPyTorchWrapper(DCNv2(input_dim, len(classes)), DEVICE, 15)
        }
        
        fold_results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            prob = model.predict_proba(X_test)
            fold_results[name] = {"pred": pred, "prob": prob}
            all_results.append({**compute_metrics(y_test, pred, prob), "Model": name, "Fold": fold+1})
            
            # Generate visualizations for each model's predictions
            if fold == 4:  # Only visualize on the last fold to reduce redundancy
                try:
                    visualize_predictions_with_frames(df_test, y_test, pred, prob, name, target_name, save_dir)
                    visualize_predictions_comparison(df_test, y_test, pred, prob, name, target_name, save_dir)
                except Exception as e:
                    print(f"Error creating visualizations for {name}: {e}")
                    continue
        
        if fold_results:
            ens_prob = np.mean([r["prob"] for r in fold_results.values()], axis=0)
            ens_pred = np.argmax(ens_prob, axis=1)
            all_results.append({**compute_metrics(y_test, ens_pred, ens_prob), "Model": "Ensemble", "Fold": fold+1})
            
            if fold == 4:
                plot_curves(fold_results, y_test, classes, save_dir)
                # Also create visualizations for ensemble
                try:
                    visualize_predictions_with_frames(df_test, y_test, ens_pred, ens_prob, "Ensemble", target_name, save_dir)
                    visualize_predictions_comparison(df_test, y_test, ens_pred, ens_prob, "Ensemble", target_name, save_dir)
                except Exception as e:
                    print(f"Error creating visualizations for Ensemble: {e}")
    
    res_df = pd.DataFrame(all_results)
    summary = res_df.groupby("Model").agg({
        "Accuracy": ["mean", "std"],
        "F1": ["mean", "std"],
        "ROC-AUC": "mean"
    })
    summary.columns = ['_'.join(c) for c in summary.columns]
    
    res_df.to_csv(os.path.join(save_dir, "results.csv"), index=False)
    summary.to_csv(os.path.join(save_dir, "summary.csv"))
    print(summary)


if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found")
        exit()
    
    df = pd.read_csv(INPUT_CSV)
    run_experiment("category", "Binary", df)
    run_experiment("species", "Species", df)
    print(f"\n✅ Done! Results in {BASE_OUTPUT_ROOT}")