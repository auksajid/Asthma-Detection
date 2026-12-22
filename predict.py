"""Run a trained fold on a preprocessed cache; writes one JSON alert record per sequence."""
import argparse
import json

import numpy as np
import torch

from asthma.alerts import AlertManager
from asthma.data import Normalizer, load_sequences
from asthma.engine import forward
from asthma.explain import grad_cam, modality_shapley
from asthma.model import AsthmaNet

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, help="only load checkpoints you created (pickle)")
ap.add_argument("--cache", required=True)
ap.add_argument("--out", default="alerts.jsonl")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
cfg = ck["config"]
model = AsthmaNet(cfg["model"]).to(device).eval()
model.load_state_dict(ck["model"])
norm, head = Normalizer(ck["norm"]), ck["svm"]
alerts = AlertManager(cfg["alerts"]["thresholds"], cfg["alerts"]["cooldown_s"])


@torch.no_grad()
def proba(item):
    _, z, _ = forward(model, {k: v[None] for k, v in item.items()}, device)
    return head.predict_proba(z.cpu().numpy())[0]


with open(args.out, "w") as f:
    for seq in sorted(load_sequences(args.cache, cfg, require_labels=False), key=lambda s: (s["recording"], s["start"])):
        item = norm(seq, cfg["sequence"]["length"])
        p = proba(item)
        # cooldown is keyed per recording because timestamps restart in each file
        rec = alerts.update(seq["recording"], 1 - p[0], seq["end"])
        rec.update(patient=seq["patient"], recording=seq["recording"],
                   class_probabilities=np.round(p, 4).tolist())
        if rec["tier"] in ("high", "critical"):
            rec["modality_contributions"] = modality_shapley(
                lambda x: float(1 - proba(x)[0]), item)
            cam = grad_cam(model, item, int(p.argmax()), device)
            rec["most_salient_window"] = int(cam.mean((1, 2))[item["mask"]].argmax())
        f.write(json.dumps(rec) + "\n")
print("wrote", args.out)
