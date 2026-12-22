# ============================================================
# END-TO-END VIDEO → TABULAR → CLASSIFICATION PIPELINE
# Deterministic, Mask-Aware, Stable
# ============================================================

import os, cv2, glob, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# ============================================================
# CONFIG
# ============================================================
RAW_VIDEO_ROOT = r"D:\Animals dataset\Video"
WORK_DIR = "pipeline_outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FPS = 10
CLIP_LEN = 32
CHUNKS = 4

EPOCHS = 40
BATCH = 64
LR = 1e-3

os.makedirs(WORK_DIR, exist_ok=True)

# ============================================================
# STAGE A — DETERMINISTIC SAMPLING
# ============================================================
def load_video_deterministic(path):
    cap = cv2.VideoCapture(path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    step = max(1, int(round(fps / FPS)))

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if idx % step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        idx += 1
    cap.release()

    valid_len = min(len(frames), CLIP_LEN)
    frames = frames[:CLIP_LEN]

    if len(frames) < CLIP_LEN:
        pad = frames[-1]
        frames += [pad] * (CLIP_LEN - len(frames))

    return np.array(frames), valid_len


# ============================================================
# STAGE B — MASK-AWARE MOTION
# ============================================================
def compute_motion(frames, valid_len):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames[:valid_len]]
    diffs, flows = [], []

    for i in range(1, valid_len):
        diff = cv2.absdiff(gray[i], gray[i-1]).astype(np.float32) / 255.0
        # Initialize flow for the first comparison
        if i == 1:
            flow = cv2.calcOpticalFlowFarneback(
                gray[i-1], gray[i], None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )
        else:
            # Use the previous flow as initial guess for better performance
            flow = cv2.calcOpticalFlowFarneback(
                gray[i-1], gray[i], flow,
                0.5, 3, 15, 3, 5, 1.2, 0
            )
        diffs.append(diff)
        flows.append(flow)

    return np.array(diffs), np.array(flows)


# ============================================================
# STAGE C — CHUNKED TEMPORAL FEATURES
# ============================================================
def chunk_stats(x, chunks):
    out = {}
    L = len(x)
    if L == 0:
        return out

    step = max(1, L // chunks)
    for i in range(chunks):
        seg = x[i*step:(i+1)*step]
        if len(seg) == 0: continue
        out[f"chunk{i}_mean"] = np.mean(seg)
        out[f"chunk{i}_std"] = np.std(seg)
    return out


def extract_features(frames, valid_len):
    diffs, flows = compute_motion(frames, valid_len)

    feats = {}

    if len(diffs):
        diff_energy = np.mean(diffs, axis=(1,2))
        feats.update(chunk_stats(diff_energy, CHUNKS))

    if len(flows):
        mag = np.sqrt(flows[...,0]**2 + flows[...,1]**2)
        mag_mean = np.mean(mag, axis=(1,2))
        feats.update({f"flow_{k}":v for k,v in chunk_stats(mag_mean, CHUNKS).items()})

    # Appearance (simple, stable)
    rgb_mean = np.mean(frames[:valid_len], axis=(1,2,3))
    feats.update({f"rgb_{k}":v for k,v in chunk_stats(rgb_mean, CHUNKS).items()})

    feats["valid_length"] = valid_len
    return feats


# ============================================================
# DATASET BUILD
# ============================================================
rows = []

# Look for videos in both Domestic and Wild subdirectories
for label in os.listdir(RAW_VIDEO_ROOT):
    class_dir = os.path.join(RAW_VIDEO_ROOT, label)
    if not os.path.isdir(class_dir): continue
    
    # Skip FinalCode directory and other non-animal directories
    if label in ["FinalCode", "__pycache__"]: continue

    # Iterate through species subdirectories
    for species in os.listdir(class_dir):
        species_dir = os.path.join(class_dir, species)
        if not os.path.isdir(species_dir): continue

        # Find video files in the species directory
        for vid in glob.glob(os.path.join(species_dir, "*.mp4")):
            print(f"Processing video: {vid}")
            frames, vlen = load_video_deterministic(vid)
            feats = extract_features(frames, vlen)

            row = {"label": label, "video": os.path.basename(vid)}
            row.update(feats)
            rows.append(row)

# Check if we found any videos
if len(rows) == 0:
    print("❌ No video files found in the expected directory structure!")
    print(f"Looking in: {RAW_VIDEO_ROOT}")
    print("Expected structure: RAW_VIDEO_ROOT/[label]/[species]/[video.mp4]")
    exit(1)

df = pd.DataFrame(rows).fillna(0)
df.to_csv(f"{WORK_DIR}/features.csv", index=False)

# ============================================================
# STAGE D — CLASSIFICATION
# ============================================================
X = df.drop(columns=["label","video"]).values
y = LabelEncoder().fit_transform(df["label"])

X = StandardScaler().fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Calculate number of classes once and store it before defining models
num_classes = len(np.unique(y))

# ============================================================
# MODELS
# ============================================================
class TabResNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d,128)
        self.fc2 = nn.Linear(128,128)
        self.bn = nn.BatchNorm1d(128)
        self.out = nn.Linear(128, num_classes)

    def forward(self,x):
        h = torch.relu(self.bn(self.fc1(x)))
        h = h + torch.relu(self.fc2(h))
        return self.out(h)


class DCNv2(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d))
        self.deep = nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,128))
        self.out = nn.Linear(d+128, num_classes)

    def forward(self,x):
        cross = x * torch.sum(x*self.w,dim=1,keepdim=True)
        return self.out(torch.cat([cross,self.deep(x)],1))


def train(model):
    model.to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    Xb = torch.tensor(Xtr,dtype=torch.float32).to(DEVICE)
    yb = torch.tensor(ytr).to(DEVICE)

    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = loss_fn(model(Xb), yb)
        loss.backward()
        opt.step()
    return model


def eval_model(model):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(Xte,dtype=torch.float32).to(DEVICE)),1).cpu().numpy()
    pred = probs.argmax(1)
    return pred, probs


# ============================================================
# RUN MODELS
# ============================================================
results = []

for name, M in {
    "TabResNet": TabResNet,
    "DCNv2": DCNv2
}.items():
    model = train(M(X.shape[1]))
    yp, yp_prob = eval_model(model)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(yte, yp),
        "Precision": precision_score(yte, yp, average="weighted"),
        "Recall": recall_score(yte, yp, average="weighted"),
        "F1": f1_score(yte, yp, average="weighted"),
    }
    results.append(metrics)

    cm = confusion_matrix(yte, yp)
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name)
    plt.savefig(f"{WORK_DIR}/{name}_cm.png")
    plt.close()

pd.DataFrame(results).to_csv(f"{WORK_DIR}/metrics.csv", index=False)

print("✅ PIPELINE COMPLETE")
print(f"Results saved to {WORK_DIR}")