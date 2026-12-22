"""Patient-independent cross-validation (severity) or ICBHI encoder pretraining."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from asthma.data import Normalizer, SequenceDataset, load_sequences
from asthma.engine import (SVMHead, bootstrap_ci, embed, metrics, seed_everything,
                           train_network)
from asthma.model import AsthmaNet


def split_validation(seqs, fraction, seed, need_all=True):
    """Patient-level split. For severity, both sides must contain every class."""
    y = np.array([s["label"] for s in seqs])
    g = np.array([s["patient"] for s in seqs])
    splitter = GroupShuffleSplit(n_splits=100, test_size=fraction, random_state=seed)
    for tr, va in splitter.split(y, y, g):
        required = len(np.unique(y)) if need_all else 2
        if len(np.unique(y[tr])) == len(np.unique(y)) and len(np.unique(y[va])) >= required:
            return [seqs[i] for i in tr], [seqs[i] for i in va]
    raise ValueError("Cannot make a patient-level validation split; more patients are needed.")


def build(cfg, train, val, n_classes, device, pretrained=None):
    length = cfg["sequence"]["length"]
    norm = Normalizer().fit(train)
    model = AsthmaNet(cfg["model"], n_classes).to(device)
    if pretrained:
        state = torch.load(pretrained, map_location=device, weights_only=False)["model"]
        model.load_state_dict({k: v for k, v in state.items() if k.startswith("cnn.")},
                              strict=False)
    train_ds = SequenceDataset(train, norm, length)
    val_ds = SequenceDataset(val, norm, length)
    train_network(model, train_ds, val_ds, cfg["train"], n_classes, device)
    return model, norm, train_ds, val_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["severity", "icbhi"], default="severity")
    ap.add_argument("--pretrained", help="ICBHI checkpoint; only the CNN weights are reused")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = load_sequences(args.cache, cfg, args.task)
    if not seqs:
        raise SystemExit("No usable sequences in the cache.")
    y = np.array([s["label"] for s in seqs])
    groups = np.array([s["patient"] for s in seqs])
    print(f"{len(seqs)} sequences, {len(np.unique(groups))} patients, "
          f"classes {np.bincount(y).tolist()}, device {device}")

    if args.task == "icbhi":
        train, val = split_validation(seqs, cfg["train"]["val_fraction"], cfg["seed"], need_all=False)
        model, _, _, _ = build(cfg, train, val, 4, device)
        torch.save({"model": model.state_dict()}, out / "pretrained.pt")
        return

    folds = StratifiedGroupKFold(cfg["train"]["folds"], shuffle=True, random_state=cfg["seed"])
    all_y, all_p, all_g, per_fold = [], [], [], []
    for k, (tr, te) in enumerate(folds.split(y, y, groups)):
        print(f"fold {k}")
        assert not set(groups[tr]) & set(groups[te]), "patient leakage"
        train, val = split_validation([seqs[i] for i in tr], cfg["train"]["val_fraction"],
                                      cfg["seed"] + k)
        test = [seqs[i] for i in te]
        model, norm, train_ds, val_ds = build(cfg, train, val, 3, device, args.pretrained)
        bs = cfg["train"]["batch_size"]
        head = SVMHead(**cfg["svm"]).fit(*embed(model, train_ds, bs, device),
                                         *embed(model, val_ds, bs, device))
        test_ds = SequenceDataset(test, norm, cfg["sequence"]["length"])
        z, yt = embed(model, test_ds, bs, device)
        p = head.predict_proba(z)
        per_fold.append(metrics(yt, p)[0])
        all_y.append(yt)
        all_p.append(p)
        all_g.append(np.array([s["patient"] for s in test]))
        torch.save({"model": model.state_dict(), "norm": norm.stats, "svm": head,
                    "config": cfg, "test_patients": sorted(set(groups[te]))},
                   out / f"fold{k}.pt")

    y_all, p_all, g_all = map(np.concatenate, (all_y, all_p, all_g))
    pooled, cm = metrics(y_all, p_all)
    report = {"pooled": pooled, "ci95_patient_bootstrap": bootstrap_ci(y_all, p_all, g_all),
              "confusion_matrix": cm.tolist(), "per_fold": per_fold}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez(out / "predictions.npz", y=y_all, p=p_all, patient=g_all)
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    main()
