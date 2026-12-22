"""Signal cleaning: audio denoising, motion rejection, outliers, imputation, resampling."""
from math import gcd

import numpy as np
import pywt
import soundfile as sf
from scipy.interpolate import CubicSpline
from scipy.signal import butter, resample_poly, sosfiltfilt

PHYSIO_RANGES = {"spo2": (50, 100), "hr": (30, 230), "ibi_ms": (260, 2000),
                 "temp": (-30, 60), "humidity": (0, 100), "pressure": (300, 1100),
                 "pm25": (0, 2000), "pm10": (0, 3000)}


# ---------- audio ----------
def load_audio(path, target_sr):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g)
    return x.astype(np.float32)


def wavelet_denoise(x, wavelet="db8", level=5):
    """Soft universal threshold (Eq. 27), per level, on detail coefficients."""
    level = min(level, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    if level < 1:
        return x
    coeffs = pywt.wavedec(x, wavelet, level=level)
    for j in range(1, len(coeffs)):
        sigma = np.median(np.abs(coeffs[j])) / 0.6745
        thr = sigma * np.sqrt(2 * np.log(len(coeffs[j])))
        coeffs[j] = pywt.threshold(coeffs[j], thr, mode="soft")
    return pywt.waverec(coeffs, wavelet)[: len(x)].astype(np.float32)


def estimate_snr_db(x, sr):
    """Percentile frame-energy SNR. This is NOT WADA-SNR (which assumes speech)."""
    n = int(0.025 * sr)
    if len(x) < n:
        return 0.0
    e = np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1) + 1e-12
    return float(10 * np.log10(np.percentile(e, 90) / np.percentile(e, 10)))


# ---------- motion ----------
def band_limited_motion(t, acc, band):
    """Band-pass the acceleration magnitude. acc: (N, 3) in g."""
    if len(t) < 32:
        return np.zeros(len(t))
    fs = 1.0 / np.median(np.diff(t))
    hi = min(band[1], 0.45 * fs)
    sos = butter(4, [band[0], hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.linalg.norm(acc, axis=1))


def is_motion_contaminated(t, motion, start, end, threshold_g):
    m = motion[(t >= start) & (t < end)]
    return bool(len(m)) and float(np.sqrt(np.mean(m ** 2))) > threshold_g


# ---------- slow telemetry ----------
def remove_outliers(name, values):
    v = np.asarray(values, dtype=float).copy()
    lo, hi = PHYSIO_RANGES.get(name, (-np.inf, np.inf))
    v[(v < lo) | (v > hi)] = np.nan
    return v


def gp_impute(t, y, max_gap_s, length_scale=10.0, context=200):
    """Squared-exponential GP regression (Eq. 25-26) for short gaps.

    Univariate, applied per channel (the paper says multivariate but gives no cross-kernel).
    """
    y = y.copy()
    obs = np.flatnonzero(~np.isnan(y))
    if len(obs) < 2:
        return y
    miss = np.flatnonzero(np.isnan(y))
    nearest = np.array([np.min(np.abs(t[obs] - t[i])) for i in miss])
    miss = miss[nearest <= max_gap_s]
    for start in range(0, len(miss), 50):
        block = miss[start:start + 50]
        order = np.argsort(np.abs(t[obs] - t[block].mean()))[:context]
        o = obs[order]
        mu, var = y[o].mean(), y[o].var() + 1e-6

        def k(a, b):
            return var * np.exp(-((a[:, None] - b[None, :]) ** 2) / (2 * length_scale ** 2))

        K = k(t[o], t[o]) + (0.05 * var + 1e-6) * np.eye(len(o))
        y[block] = mu + k(t[block], t[o]) @ np.linalg.solve(K, y[o] - mu)
    return y


def to_grid(t, y, grid, max_gap_s):
    """Cubic-spline onto a uniform grid. Points far from any observation stay NaN."""
    out = np.full(len(grid), np.nan)
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    if len(t) == 0:
        return out
    t, idx = np.unique(t, return_index=True)
    y = y[idx]
    pos = np.searchsorted(t, grid)
    left = np.abs(grid - t[np.clip(pos - 1, 0, len(t) - 1)])
    right = np.abs(t[np.clip(pos, 0, len(t) - 1)] - grid)
    near = np.minimum(left, right) <= max_gap_s
    if len(t) >= 4:
        inside = near & (grid >= t[0]) & (grid <= t[-1])
        out[inside] = CubicSpline(t, y)(grid[inside])
        edge = near & ~inside
        out[edge] = np.interp(grid[edge], t, y)
    else:
        out[near] = np.interp(grid[near], t, y)
    return out
