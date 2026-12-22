"""Build a manifest for the ICBHI 2017 folder (<pid>_*.wav with matching .txt annotations).

ICBHI labels are crackle/wheeze flags, NOT asthma severity, so it is used for pretraining only.
"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--icbhi_dir", required=True)
args = ap.parse_args()
root = Path(args.icbhi_dir)
(root / "labels").mkdir(exist_ok=True)
rows = []
for wav in sorted(root.glob("*.wav")):
    ann = pd.read_csv(wav.with_suffix(".txt"), sep=r"\s+", header=None,
                      names=["start", "end", "crackle", "wheeze"])
    ann["label"] = ann.crackle + 2 * ann.wheeze
    ann[["start", "end", "label"]].to_csv(root / "labels" / f"{wav.stem}.csv", index=False)
    rows.append({"recording_id": wav.stem, "patient_id": wav.stem.split("_")[0],
                 "audio_path": wav.name, "labels_csv": f"labels/{wav.stem}.csv"})
assert rows, "no .wav files found"
pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
print(f"{len(rows)} recordings -> {root / 'manifest.csv'}")
