"""
Entraînement d'un GRU pour la détection d'intrusion sur IoT-23.

Exemples :
  python train_iot23.py --data data/iot23            # binaire : Benign / Malicious
  python train_iot23.py --data data/iot23 --multiclass
  python train_iot23.py --data data/iot23 --max-rows 2000000
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data_iot23 import SeqDataset, build_sequences, split_and_scale
from src.model.gru_classifier import GRUClassifier

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/iot23")
p.add_argument("--seq-len", type=int, default=10)
p.add_argument("--multiclass", action="store_true")
p.add_argument("--max-rows", type=int, default=None)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--dropout", type=float, default=0.3)
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--out", default="outputs")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- données
X, y, classes, feat_names = build_sequences(a.data, a.seq_len, not a.multiclass, a.max_rows)
(Xtr, ytr), (Xva, yva), (Xte, yte), (mean, std) = split_and_scale(X, y, seed=a.seed)
print(f"train {len(Xtr):,} | val {len(Xva):,} | test {len(Xte):,} | device {DEVICE}")

mk = lambda X_, y_, sh: DataLoader(SeqDataset(X_, y_), batch_size=a.batch, shuffle=sh,
                                   pin_memory=DEVICE.type == "cuda")
tr_loader, va_loader, te_loader = mk(Xtr, ytr, True), mk(Xva, yva, False), mk(Xte, yte, False)

# poids de classes (IoT-23 est très déséquilibré)
counts = np.bincount(ytr, minlength=len(classes)).astype(np.float32)
weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), device=DEVICE)

model = GRUClassifier(X.shape[2], len(classes), a.hidden, a.layers, a.dropout).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
crit = nn.CrossEntropyLoss(weight=weights)
print(f"Paramètres: {sum(p.numel() for p in model.parameters()):,}")


@torch.no_grad()
def evaluate(loader):
    model.eval()
    tot, preds, trues = 0.0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        lo = model(xb)
        tot += crit(lo, yb).item() * len(xb)
        preds.append(lo.argmax(1).cpu())
        trues.append(yb.cpu())
    preds, trues = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return tot / len(trues), (preds == trues).mean(), preds, trues


# ---------------- entraînement
hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
best, bad = float("inf"), 0
for ep in range(1, a.epochs + 1):
    model.train()
    tl, tc, tn = 0.0, 0, 0
    for xb, yb in tr_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        lo = model(xb)
        loss = crit(lo, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl += loss.item() * len(xb)
        tc += (lo.argmax(1) == yb).sum().item()
        tn += len(xb)
    vl, va, _, _ = evaluate(va_loader)
    sched.step(vl)
    for k, v in zip(hist, [tl / tn, vl, tc / tn, va]):
        hist[k].append(v)
    print(f"Epoch {ep:3d} | train loss {tl/tn:.4f} acc {tc/tn:.4f} | val loss {vl:.4f} acc {va:.4f}")
    if vl < best:
        best, bad = vl, 0
        torch.save({"model_state": model.state_dict(), "classes": classes, "mean": mean,
                    "std": std, "feat_names": feat_names, "args": vars(a)},
                   os.path.join(a.out, "best_model.pt"))
    else:
        bad += 1
        if bad >= a.patience:
            print("Early stopping.")
            break

# ---------------- test final (meilleur modèle)
model.load_state_dict(torch.load(os.path.join(a.out, "best_model.pt"), weights_only=False)["model_state"])
tl_, ta_, pr, tr_ = evaluate(te_loader)
print(f"\n=== TEST === loss {tl_:.4f} | accuracy {ta_:.4f} | erreur {(1-ta_)*100:.3f} %")
report = classification_report(tr_, pr, labels=range(len(classes)), target_names=classes,
                               digits=4, zero_division=0)
print(report)
cm = confusion_matrix(tr_, pr, labels=range(len(classes)))
print("Matrice de confusion:\n", cm)
with open(os.path.join(a.out, "test_report.txt"), "w") as f:
    f.write(report + "\n" + np.array2string(cm))
json.dump(hist, open(os.path.join(a.out, "history.json"), "w"))

# ---------------- courbes
for name, k1, k2 in [("loss", "tr_loss", "va_loss"), ("accuracy", "tr_acc", "va_acc")]:
    plt.figure()
    plt.plot(hist[k1], label="train")
    plt.plot(hist[k2], label="val")
    plt.xlabel("Epoch"); plt.ylabel(name); plt.legend(); plt.grid(True)
    plt.title(f"GRU IoT-23 — {name}")
    plt.savefig(os.path.join(a.out, f"{name}_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(len(classes)), classes, rotation=45, ha="right"); plt.yticks(range(len(classes)), classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.tight_layout()
plt.savefig(os.path.join(a.out, "confusion_matrix.png"), dpi=150)
print(f"Résultats enregistrés dans {a.out}/")
