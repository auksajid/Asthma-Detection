"""Acoustic, HRV and respiratory-rate features."""
import numpy as np
import pywt
from scipy.fft import dct
from scipy.ndimage import zoom
from scipy.signal import butter, sosfiltfilt, welch

HRV_NAMES = ["sdnn", "rmssd", "pnn50", "lf", "hf", "lf_hf"]
PHYSIO_NAMES = ["spo2", "hr", "rr"] + HRV_NAMES
ENV_NAMES = ["temp", "humidity", "pressure", "pm25", "pm10"]
N_ACOUSTIC = 45


def mel_filterbank(sr, n_fft, n_mels):
    def to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    pts = 700 * (10 ** (np.linspace(to_mel(0), to_mel(sr / 2), n_mels + 2) / 2595) - 1)
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, c, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c))).astype(np.float32)


def frame(x, size, hop):
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def delta(c, width=2):
    p = np.pad(c, ((width, width), (0, 0)), mode="edge")
    n = len(c)
    num = sum(k * (p[width + k:width + k + n] - p[width - k:width - k + n])
              for k in range(1, width + 1))
    return num / (2 * sum(k * k for k in range(1, width + 1)))


class AcousticExtractor:
    def __init__(self, cfg):
        self.sr = cfg["sample_rate"]
        self.size = int(self.sr * cfg["frame_ms"] / 1000)
        self.hop = int(self.sr * cfg["frame_hop_ms"] / 1000)
        self.n_fft, self.frames = cfg["n_fft"], cfg["mel_frames"]
        self.fb = mel_filterbank(self.sr, self.n_fft, cfg["n_mels"])
        self.win = np.hamming(self.size)
        self.freqs = np.linspace(0, self.sr / 2, self.n_fft // 2 + 1)

    def __call__(self, x):
        """Return (log-mel [n_mels, mel_frames], handcrafted [T, 45])."""
        frames = frame(x, self.size, self.hop)
        power = np.abs(np.fft.rfft(frames * self.win, self.n_fft)) ** 2
        logmel = np.log(power @ self.fb.T + 1e-10)

        mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, 1:14]
        d1 = delta(mfcc)
        d2 = delta(d1)

        total = power.sum(1) + 1e-10
        p = power / total[:, None]
        entropy = -(p * np.log2(p + 1e-12)).sum(1) / np.log2(p.shape[1])
        zcr = np.mean(np.abs(np.diff(np.signbit(frames).astype(np.int8), axis=1)), axis=1)
        rolloff = self.freqs[np.argmax(np.cumsum(p, 1) >= 0.85, axis=1)] / (self.sr / 2)
        wav = pywt.wavedec(frames, "db4", level=3, axis=1)
        wavelet_energy = np.log(sum((c ** 2).sum(1) for c in wav[1:]) + 1e-10)
        # The paper names four extra statistics but needs six: centroid and bandwidth are assumed.
        centroid = (p * self.freqs).sum(1)
        bandwidth = np.sqrt((p * (self.freqs - centroid[:, None]) ** 2).sum(1))
        stats = np.stack([entropy, zcr, rolloff, wavelet_energy,
                          centroid / (self.sr / 2), bandwidth / (self.sr / 2)], axis=1)
        hand = np.concatenate([mfcc, d1, d2, stats], axis=1)

        mel = logmel.T
        mel = zoom(mel, (1, self.frames / mel.shape[1]), order=1)
        return mel.astype(np.float32), hand.astype(np.float32)


def hrv_features(t, ibi_ms):
    """t: beat times (s). Returns NaN where the recording is too short to be meaningful."""
    out = dict.fromkeys(HRV_NAMES, np.nan)
    ok = ~np.isnan(ibi_ms)
    t, ibi = t[ok], ibi_ms[ok]
    if len(ibi) < 30 or t[-1] - t[0] < 30:
        return np.array([out[k] for k in HRV_NAMES])
    # Successive differences only across genuinely adjacent beats
    adjacent = np.diff(t) < 1.5 * ibi[1:] / 1000
    diff = np.diff(ibi)[adjacent]
    out["sdnn"] = ibi.std(ddof=1)
    if len(diff):
        out["rmssd"] = np.sqrt(np.mean(diff ** 2))
        out["pnn50"] = 100 * np.mean(np.abs(diff) > 50)
    if t[-1] - t[0] >= 120:  # LF band needs at least about 2 minutes
        grid = np.arange(t[0], t[-1], 0.25)
        f, p = welch(np.interp(grid, t, ibi), fs=4, nperseg=min(len(grid), 480))
        df = f[1] - f[0]
        out["lf"] = p[(f >= 0.04) & (f < 0.15)].sum() * df
        out["hf"] = p[(f >= 0.15) & (f < 0.40)].sum() * df
        out["lf_hf"] = out["lf"] / (out["hf"] + 1e-9)
    return np.array([out[k] for k in HRV_NAMES])


def dominant_breath_rate(signal, fs):
    """Dominant frequency in 0.1-0.7 Hz (6-42 breaths/min) and a 0..1 confidence."""
    if len(signal) < fs * 15:
        return np.nan, 0.0
    f, p = welch(signal - signal.mean(), fs=fs, nperseg=len(signal), nfft=4096)
    band = (f >= 0.1) & (f <= 0.7)
    if p[band].sum() <= 0:
        return np.nan, 0.0
    i = np.argmax(p[band])
    conf = p[band][max(0, i - 8):i + 9].sum() / p[band].sum()
    return float(f[band][i] * 60), float(conf)


def rr_from_audio(x, sr):
    n = sr // 10
    env = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    # NB: inhale and exhale can both produce sound, which doubles the apparent rate.
    return dominant_breath_rate(env, 10)


def rr_from_imu(t, acc):
    if len(t) < 100:
        return np.nan, 0.0
    fs = 10
    grid = np.arange(t[0], t[-1], 1 / fs)
    axes = np.stack([np.interp(grid, t, acc[:, i]) for i in range(3)], axis=1)
    if len(grid) < fs * 15:
        return np.nan, 0.0
    sos = butter(2, [0.1, 0.7], btype="bandpass", fs=fs, output="sos")
    axes = sosfiltfilt(sos, axes, axis=0)
    return dominant_breath_rate(axes[:, np.argmax(axes.var(0))], fs)


class KalmanRR:
    """Scalar random-walk Kalman filter fusing RR estimates (Eq. 7-8, F = H = 1)."""

    def __init__(self, q=0.25, r=4.0):
        self.x, self.p, self.q, self.r = None, 1.0, q, r

    def step(self, measurements):
        self.p += self.q
        for z, conf in measurements:
            if np.isnan(z) or conf <= 0:
                continue
            r = self.r / max(conf, 0.05)
            if self.x is None:
                self.x, self.p = z, r
                continue
            k = self.p / (self.p + r)
            self.x += k * (z - self.x)
            self.p *= 1 - k
        return np.nan if self.x is None else self.x
