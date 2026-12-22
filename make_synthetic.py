"""Random toy data to smoke-test the pipeline. Scores on it mean NOTHING clinically."""
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

rng = np.random.default_rng(0)
root, sr, dur = Path("synthetic"), 8000, 40
root.mkdir(exist_ok=True)
rows = []
for i in range(30):
    y, rid = i % 3, f"rec{i:02d}"
    t = np.arange(dur * sr) / sr
    breath = 0.5 * (1 + np.sin(2 * np.pi * (0.25 + 0.05 * y) * t))
    audio = 0.1 * breath * rng.standard_normal(len(t)) + 0.05 * y * breath * np.sin(2 * np.pi * 400 * t)
    sf.write(root / f"{rid}.wav", audio.astype(np.float32), sr)
    s = np.arange(dur, dtype=float)
    spo2 = 98 - 3 * y + rng.normal(0, 0.5, dur)
    spo2[10:14] = np.nan
    pd.DataFrame({"t": s, "spo2": spo2, "hr": 70 + 12 * y + rng.normal(0, 2, dur)}).to_csv(
        root / f"{rid}_vitals.csv", index=False)
    beats = np.arange(-300, dur, 0.8 - 0.08 * y)
    pd.DataFrame({"t": beats, "ibi_ms": (800 - 80 * y) + rng.normal(0, 30, len(beats))}).to_csv(
        root / f"{rid}_ibi.csv", index=False)
    it = np.arange(0, dur, 0.04)
    acc = rng.normal(0, 0.01, (len(it), 3))
    acc[:, 2] += 1 + 0.02 * np.sin(2 * np.pi * (0.25 + 0.05 * y) * it)
    pd.DataFrame(np.column_stack([it, acc]), columns=["t", "ax", "ay", "az"]).to_csv(
        root / f"{rid}_imu.csv", index=False)
    pd.DataFrame({"t": s, "temp": 25.0, "humidity": 50.0, "pressure": 1005.0,
                  "pm25": 35 + 20 * y, "pm10": 60 + 20 * y}).to_csv(root / f"{rid}_env.csv", index=False)
    pd.DataFrame({"start": [0], "end": [dur], "label": [y]}).to_csv(root / f"{rid}_labels.csv", index=False)
    rows.append({"recording_id": rid, "patient_id": f"P{i:02d}", "audio_path": f"{rid}.wav",
                 **{f"{k}_csv": f"{rid}_{k}.csv" for k in ("vitals", "ibi", "imu", "env", "labels")}})
pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
print("synthetic/manifest.csv written")
