"""Manifest -> per-recording .npz cache -> fixed-length window sequences."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import features as F
from . import preprocessing as P


def _read(root, row, col):
    value = row.get(col)
    if not isinstance(value, str) or not value:
        return None
    return pd.read_csv(root / value)


def process_recording(row, root, cfg):
    a, q, ph = cfg["audio"], cfg["quality"], cfg["physio"]
    sr = a["sample_rate"]
    audio = P.load_audio(root / row["audio_path"], sr)
    raw_audio = audio.copy()
    audio = P.wavelet_denoise(audio, a["wavelet"], a["wavelet_level"])
    duration = len(audio) / sr
    starts = np.arange(0, duration - a["window_s"] + 1e-9, a["hop_s"])

    imu = _read(root, row, "imu_csv")
    if imu is not None:
        it, acc = imu["t"].to_numpy(float), imu[["ax", "ay", "az"]].to_numpy(float)
        motion = P.band_limited_motion(it, acc, q["motion_band_hz"])

    vitals, env, ibi = (_read(root, row, c) for c in ("vitals_csv", "env_csv", "ibi_csv"))
    grid = np.arange(0, np.ceil(duration) + 1.0)  # 1 Hz
    series = {}
    for table, names in ((vitals, ["spo2", "hr"]), (env, F.ENV_NAMES)):
        for n in names:
            if table is None or n not in table:
                series[n] = np.full(len(grid), np.nan)
                continue
            t = table["t"].to_numpy(float)
            y = P.remove_outliers(n, table[n])
            y = P.gp_impute(t, y, q["max_gap_s"])
            # environment is sampled slowly, so allow a longer hold
            gap = 600 if n in F.ENV_NAMES else q["max_gap_s"]
            series[n] = P.to_grid(t, y, grid, gap)
    if ibi is not None:
        bt = ibi["t"].to_numpy(float)
        bv = P.remove_outliers("ibi_ms", ibi["ibi_ms"])

    extract = F.AcousticExtractor(a)
    kalman = F.KalmanRR()
    out = {k: [] for k in ("mel", "hand", "physio", "env", "valid", "start")}
    hrv, rr = np.full(len(F.HRV_NAMES), np.nan), np.nan
    for i, s in enumerate(starts):
        e = s + a["window_s"]
        seg = audio[int(s * sr):int(s * sr) + int(a["window_s"] * sr)]
        valid = np.isfinite(seg).mean() >= q["min_valid_fraction"] and np.std(seg) > 1e-6
        if a["min_snr_db"] is not None:
            raw = raw_audio[int(s * sr):int(e * sr)]
            valid &= P.estimate_snr_db(raw, sr) >= a["min_snr_db"]
        if imu is not None and P.is_motion_contaminated(it, motion, s, e, q["motion_rms_g"]):
            valid = False

        # Slow features use trailing context only (no look-ahead), refreshed periodically
        if i % 5 == 0:
            c0 = max(0.0, e - ph["rr_context_s"])
            measures = [F.rr_from_audio(audio[int(c0 * sr):int(e * sr)], sr)]
            if imu is not None:
                m = (it >= c0) & (it < e)
                measures.append(F.rr_from_imu(it[m], acc[m]))
            rr = kalman.step(measures)
        if ibi is not None and i % 10 == 0:
            m = (bt >= e - ph["hrv_context_s"]) & (bt < e)
            hrv = F.hrv_features(bt[m], bv[m])

        g = (grid >= s) & (grid < e)

        def mean(n):
            v = series[n][g]
            return np.nan if np.isnan(v).all() else np.nanmean(v)

        mel, hand = extract(seg)
        out["mel"].append(mel)
        out["hand"].append(hand.mean(0))  # (T,45) pooled per window
        out["physio"].append(np.concatenate([[mean("spo2"), mean("hr"), rr], hrv]))
        out["env"].append([mean(n) for n in F.ENV_NAMES])
        out["valid"].append(valid)
        out["start"].append(s)
    return {k: np.asarray(v, dtype=bool if k == "valid" else np.float32) for k, v in out.items()}


def window_labels(starts, window_s, events, task):
    """Severity: int 0/1/2, most severe overlapping event; -1 if unannotated.
    ICBHI: bit 0 = crackle, bit 1 = wheeze (0 normal .. 3 both)."""
    labels = np.full(len(starts), -1, dtype=np.int64)
    for i, s in enumerate(starts):
        hit = events[(events["start"] < s + window_s) & (events["end"] > s)]
        if hit.empty:
            continue
        if task == "severity":
            labels[i] = int(hit["label"].max())
        else:
            labels[i] = int(np.bitwise_or.reduce(hit["label"].to_numpy(int)))
    return labels


def preprocess_manifest(manifest, out_dir, cfg, task="severity"):
    manifest = Path(manifest)
    root, out_dir = manifest.parent, Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest, dtype={"patient_id": str, "recording_id": str})
    assert df["recording_id"].is_unique, "recording_id must be unique"
    for _, row in df.iterrows():
        rec = process_recording(row, root, cfg)
        if not len(rec["start"]):
            print(f"skip {row.recording_id}: shorter than one window")
            continue
        events = _read(root, row, "labels_csv")
        if events is None:  # unlabelled recording: inference only
            events = pd.DataFrame(columns=["start", "end", "label"])
        rec["label"] = window_labels(rec["start"], cfg["audio"]["window_s"], events, task)
        np.savez_compressed(out_dir / f"{row.recording_id}.npz",
                            patient=str(row.patient_id), **rec)
        print(f"{row.recording_id}: {len(rec['start'])} windows, {rec['valid'].sum()} usable")


def load_sequences(cache_dir, cfg, task="severity", require_labels=True):
    """Cut recordings into sequences. Sequence label = worst (or union) of its windows."""
    length, stride = cfg["sequence"]["length"], cfg["sequence"]["stride"]
    seqs = []
    for path in sorted(Path(cache_dir).glob("*.npz")):
        z = dict(np.load(path))
        n = len(z["start"])
        offsets = list(range(0, max(n - length, 0) + 1, stride))
        if n > length and offsets[-1] != n - length:
            offsets.append(n - length)
        for o in offsets:
            sl = slice(o, o + length)
            valid, lab = z["valid"][sl], z["label"][sl]
            labelled = (lab[valid] >= 0).any()
            if valid.mean() < cfg["quality"]["min_valid_fraction"] or (require_labels and not labelled):
                continue
            usable = lab[valid & (lab >= 0)]
            if not len(usable):
                label = -1
            else:
                label = usable.max() if task == "severity" else np.bitwise_or.reduce(usable)
            item = {k: z[k][sl] for k in ("mel", "hand", "physio", "env", "valid")}
            item.update(label=int(label), patient=str(z["patient"]), recording=path.stem,
                        start=float(z["start"][o]),
                        end=float(z["start"][sl][-1] + cfg["audio"]["window_s"]))
            seqs.append(item)
    return seqs


class Normalizer:
    """Z-score (Eq. 28), fitted on training patients only."""
    KEYS = ("mel", "hand", "physio", "env")

    def __init__(self, stats=None):
        self.stats = stats or {}

    def fit(self, seqs):
        for k in self.KEYS:
            total = count = square = 0
            for s in seqs:
                x = s[k][s["valid"]].astype(np.float64)
                x = x.reshape(-1, 1) if k == "mel" else x
                total = total + np.nansum(x, 0)
                square = square + np.nansum(x ** 2, 0)
                count = count + np.sum(~np.isnan(x), 0)
            mean = total / np.maximum(count, 1)
            std = np.sqrt(np.maximum(square / np.maximum(count, 1) - mean ** 2, 0))
            std = np.where(std < 1e-6, 1.0, std)
            self.stats[k] = (mean.astype(np.float32), std.astype(np.float32))
        return self

    def __call__(self, seq, length):
        out = {}
        pad = length - len(seq["valid"])
        mask = np.pad(seq["valid"], (0, pad))
        for k in self.KEYS:
            mean, std = self.stats[k]
            x = (seq[k] - (mean if k != "mel" else mean[0])) / (std if k != "mel" else std[0])
            present = ~np.isnan(x)
            x = np.nan_to_num(x).astype(np.float32)
            x = np.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1))
            if k in ("physio", "env"):  # tell the network what is missing
                present = np.pad(present, [(0, pad), (0, 0)])
                x = np.concatenate([x, present.astype(np.float32)], axis=1)
            out[k] = torch.from_numpy(x)
        out["mask"] = torch.from_numpy(mask)
        return out


class SequenceDataset(Dataset):
    def __init__(self, seqs, normalizer, length):
        self.seqs, self.norm, self.length = seqs, normalizer, length

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        item = self.norm(self.seqs[i], self.length)
        item["label"] = torch.tensor(self.seqs[i]["label"])
        return item
