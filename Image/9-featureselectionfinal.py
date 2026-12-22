import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

# --------------------
# Load & preprocess
# --------------------
df = pd.read_csv("multimodal_features_combined.csv")
X = df.drop("label", axis=1).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Fixed evaluator
def evaluate(Xtr, Xte, ytr, yte):
    clf = MLPClassifier(hidden_layer_sizes=(128, 64),
                        max_iter=300, random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")

results = []

# =========================================================
# 1. BorutaSHAP (FAST MODE)
# =========================================================
print("Running BorutaSHAP (fast)...")

# 🔥 Subsample training data
idx_sub = np.random.choice(len(X_train), size=min(3000, len(X_train)), replace=False)

rf = RandomForestClassifier(
    n_estimators=100,   # ↓ from 300
    max_depth=12,
    n_jobs=-1,
    random_state=42
)

from boruta import BorutaPy
boruta = BorutaPy(rf, n_estimators="auto", random_state=42)
boruta.fit(X_train[idx_sub], y_train[idx_sub])

Xtr_b = X_train[:, boruta.support_]
Xte_b = X_test[:, boruta.support_]

acc, f1 = evaluate(Xtr_b, Xte_b, y_train, y_test)
results.append(("BorutaSHAP", Xtr_b.shape[1], acc, f1))

# =========================================================
# 2. Concrete Autoencoder (FAST)
# =========================================================
print("Running Concrete AE (fast)...")

class ConcreteAE(nn.Module):
    def __init__(self, input_dim, k):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(k, input_dim))
        self.decoder = nn.Sequential(
            nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, input_dim)
        )

    def forward(self, x, temp=0.2):
        probs = torch.softmax(self.logits / temp, dim=1)
        z = torch.matmul(x, probs.t())
        return self.decoder(z), probs

k = 128
k = 128
model = ConcreteAE(X_train.shape[1], k)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

Xt = torch.tensor(X_train, dtype=torch.float32)

for _ in range(20):  # ↓ epochs
    opt.zero_grad()
    x_hat, _ = model(Xt)
    loss = loss_fn(x_hat, Xt)
    loss.backward()
    opt.step()

with torch.no_grad():
    _, probs = model(Xt)
    idx = probs.argmax(dim=1).unique().cpu().numpy()

Xtr_c = X_train[:, idx]
Xte_c = X_test[:, idx]

acc, f1 = evaluate(Xtr_c, Xte_c, y_train, y_test)
results.append(("Concrete AE", Xtr_c.shape[1], acc, f1))

# =========================================================
# 3. Deep Feature Selection (FAST)
# =========================================================
print("Running DFS (fast)...")

class DFS(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.gates = nn.Parameter(torch.ones(input_dim))
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x * self.gates)

dfs = DFS(X_train.shape[1], len(np.unique(y)))
opt = torch.optim.Adam(dfs.parameters(), lr=1e-3)
ce = nn.CrossEntropyLoss()

Xt = torch.tensor(X_train, dtype=torch.float32)
yt = torch.tensor(y_train, dtype=torch.long)

for _ in range(20):
    opt.zero_grad()
    loss = ce(dfs(Xt), yt) + 0.002 * torch.sum(torch.abs(dfs.gates))
    loss.backward()
    opt.step()

mask = dfs.gates.abs() > dfs.gates.abs().mean()
idx = mask.detach().cpu().numpy()

Xtr_d = X_train[:, idx]
Xte_d = X_test[:, idx]

acc, f1 = evaluate(Xtr_d, Xte_d, y_train, y_test)
results.append(("DFS", Xtr_d.shape[1], acc, f1))

# =====================
# Results
# =====================
res_df = pd.DataFrame(results, columns=["Method", "#Features", "Accuracy", "Macro-F1"])
print("\n=== FAST Feature Selection Comparison ===")
print(res_df.sort_values("Macro-F1", ascending=False))
