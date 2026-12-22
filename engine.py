"""Training loop, SVM head with calibration, inference and metrics."""
import copy
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.svm import SVC
from torch.nn import functional as Fn
from torch.utils.data import DataLoader

INPUTS = ("mel", "hand", "physio", "env", "mask")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def modality_dropout(batch, p):
    for k in ("physio", "env"):
        drop = torch.rand(len(batch[k]), device=batch[k].device) < p
        batch[k] = batch[k] * (~drop)[:, None, None]
    return batch


def forward(model, batch, device):
    return model(*(batch[k].to(device) for k in INPUTS))


def train_network(model, train_ds, val_ds, cfg, n_classes, device):
    counts = np.bincount([s["label"] for s in train_ds.seqs], minlength=n_classes)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0)
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999),
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    loader = DataLoader(train_ds, cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, cfg["batch_size"])
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        opt.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = modality_dropout(batch, cfg["modality_dropout"])
            logits, _, _ = forward(model, batch, device)
            loss = Fn.cross_entropy(logits, batch["label"].to(device), weight=weights)
            (loss / cfg["accumulate"]).backward()
            if step % cfg["accumulate"] == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad()
        sched.step()
        model.eval()
        total = n = 0
        with torch.no_grad():
            for batch in val_loader:
                logits, _, _ = forward(model, batch, device)
                y = batch["label"].to(device)
                total += Fn.cross_entropy(logits, y, reduction="sum").item()
                n += len(y)
        val = total / n
        print(f"  epoch {epoch + 1}: val_loss {val:.4f}")
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def embed(model, ds, batch_size, device):
    model.eval()
    zs, ys = [], []
    for batch in DataLoader(ds, batch_size):
        _, z, _ = forward(model, batch, device)
        zs.append(z.cpu().numpy())
        ys.append(batch["label"].numpy())
    return np.concatenate(zs), np.concatenate(ys)


class SVMHead:
    """RBF-SVM on embeddings (Eq. 19-20) + Platt-style calibration on validation patients."""

    def __init__(self, C=1.0, gamma="scale"):
        self.svm = SVC(C=C, gamma=gamma, kernel="rbf", class_weight="balanced",
                       decision_function_shape="ovr")
        self.cal = LogisticRegression(max_iter=2000)

    def _scores(self, z):
        d = self.svm.decision_function(z)
        return d[:, None] if d.ndim == 1 else d

    def fit(self, z_train, y_train, z_val, y_val):
        # A class missing from calibration would get probability 0 (e.g. risk stuck at 1.0)
        if set(y_train) != {0, 1, 2} or set(y_val) != {0, 1, 2}:
            raise ValueError("Training and calibration patients each need all three classes.")
        self.svm.fit(z_train, y_train)
        self.cal.fit(self._scores(z_val), y_val)
        return self

    def predict_proba(self, z):
        p = np.zeros((len(z), 3))
        p[:, self.cal.classes_] = self.cal.predict_proba(self._scores(z))
        return p


def metrics(y, p):
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    out = {"accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro",
                                      zero_division=0))}
    for c, name in enumerate(["normal", "mild", "severe"]):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f"{name}_sensitivity"] = float(tp / (tp + fn)) if tp + fn else float("nan")
        out[f"{name}_specificity"] = float(tn / (tn + fp)) if tn + fp else float("nan")
        out[f"{name}_precision"] = float(tp / (tp + fp)) if tp + fp else float("nan")
        out[f"{name}_auc"] = (float(roc_auc_score(y == c, p[:, c]))
                              if 0 < (y == c).sum() < len(y) else float("nan"))
    normal = y == 0
    out["false_alarm_rate"] = (float((1 - p[normal, 0] >= 0.35).mean())
                               if normal.any() else float("nan"))
    return out, cm


def bootstrap_ci(y, p, patients, n=1000, seed=0):
    """95% CI resampling PATIENTS, since windows from one patient are correlated."""
    rng = np.random.default_rng(seed)
    ids = np.unique(patients)
    index = {i: np.flatnonzero(patients == i) for i in ids}
    samples = []
    for _ in range(n):
        take = np.concatenate([index[i] for i in rng.choice(ids, len(ids))])
        samples.append(metrics(y[take], p[take])[0])
    result = {}
    for k in samples[0]:
        v = np.array([s[k] for s in samples])
        v = v[~np.isnan(v)]
        result[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    return result
