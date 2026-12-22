# Multimodal asthma exacerbation classifier

Implementation of the method in `Asthma_V1.pdf` (pages 5-19 of 36 were available).
**Research code only. Not a medical device; do not use it to make or delay care decisions.**

## Install
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Smoke test (random toy data; scores are meaningless)
    python make_synthetic.py
    python preprocess.py --manifest synthetic/manifest.csv --out cache --config config_smoke.yaml
    python train.py   --cache cache --out runs --config config_smoke.yaml
    python predict.py --checkpoint runs/fold0.pt --cache cache

## Your data
`manifest.csv`, one row per recording; paths are relative to the manifest.

| column | file contents |
|---|---|
| recording_id, patient_id | unique recording name; patient used for splitting |
| audio_path | wav, any rate |
| vitals_csv | t, spo2, hr |
| ibi_csv | t, ibi_ms (beat intervals from PPG; may start at negative t to give HRV history) |
| imu_csv | t, ax, ay, az (in g, at least 32 Hz for the 1-15 Hz motion filter) |
| env_csv | t, temp, humidity, pressure, pm25, pm10 |
| labels_csv | start, end, label (0 normal, 1 mild, 2 severe) |

`t` is in seconds from the start of the audio. Every column from `vitals_csv` to `env_csv` may be
left empty. `labels_csv` may be empty for prediction only.

## ICBHI pretraining, then severity training
    python prepare_icbhi.py --icbhi_dir data/icbhi
    python preprocess.py --manifest data/icbhi/manifest.csv --out cache_icbhi --task icbhi
    python train.py --task icbhi --cache cache_icbhi --out runs_icbhi
    python preprocess.py --manifest data/aads/manifest.csv --out cache_aads
    python train.py --cache cache_aads --out runs --pretrained runs_icbhi/pretrained.pt

## Preprocessing (in order)
1. Audio: mono, resample to 8 kHz, db8 level-5 soft-threshold wavelet denoising.
2. 2 s windows with 1 s hop. Windows are rejected for band-limited motion RMS above 0.5 g,
   non-finite or flat audio, and optionally low SNR.
3. Telemetry: physiological range outlier removal, GP imputation of short gaps, cubic spline to 1 Hz.
4. Features: log-mel (128x128); 45 handcrafted (13 MFCC, delta, delta-delta, 6 spectral/wavelet),
   averaged per window; HRV from a trailing 5 min; respiratory rate from a trailing 30 s,
   Kalman-fused from audio and IMU.
5. Z-score fitted on training patients only. Missing physiological and environmental values are
   zero-filled with a presence flag.

## Model and evaluation
CNN with Table 2 shapes, 2-layer Bi-LSTM, soft attention, environment fusion, 128-d embedding.
The network is trained with weighted 3-class cross-entropy, then an RBF-SVM is fitted on the
embeddings and calibrated on held-out patients. Risk = 1 - P(normal).
Cross-validation is patient-independent; confidence intervals resample patients.
Outputs are `runs/report.json`, `predictions.npz` and one checkpoint per fold.
Metrics are per sequence (31 s by default), not per patient or per exacerbation event.
Each calibration and training split needs all three classes.

`predict.py` writes tier, actions (nothing is actually sent), and for high-risk cases exact
Shapley values per modality and the most salient window (Grad-CAM on the softmax head,
so it explains the network rather than the SVM).

## Where this differs from the manuscript
| Topic | Choice made here |
|---|---|
| SVM head is binary-score in Table 2, but loss and labels are 3-class | softmax training, then 3-class SVM |
| Global pooling removes time, but Bi-LSTM expects (B,T,256) | each window is one time step, T = 30 |
| Physiological 1D-CNN, late fusion and scalar concatenation are all described | 1D-CNN joins before Bi-LSTM; environment joins after attention |
| Environment SVM sub-model (Sec 2.3) | omitted, as Fig. 1 and Table 2 do not include it |
| 187 features; respiratory (32) and composite (70) are not defined | not implemented |
| SHAP | exact Shapley over 4 modality groups, not per feature |
| WADA-SNR, 20 dB | simple energy-based estimate, off by default |
| Multivariate GP | independent GP per channel |
| Motion wavelet removal | contaminated windows are excluded |
| Augmentation, Bayesian patient prior, recommendation rule (Eq. 23), baselines, cloud/FHIR | not implemented |

## Manuscript issues to fix before submission
**Results and study design**
- Table 6 lists Sensitivity and Recall with different values. They are the same metric.
- Table 6 lead time: the proposed model (1.7 h) is the *worst*, since longer warning is better.
- Sec 6.5 cites 63% and 58% reductions while calling that study "planned" and also "retrospective".
- The wearable study is "reserved for future" evaluation (Sec 6) but used for fine-tuning (Sec 6.8).
- ICBHI has crackle/wheeze labels, not severity. Explain how the 3 classes were derived.

**Cohort**
- 50 + 100 + 120 = 270, but total enrollment is 247.
- Overall mean age 34.6 is below every group mean (38.5, 44.2, 46.1). Check the overall BMI (24.8)
  too: the group means are 24.1, 27.3 and 28.1.

**Signals and hardware**
- The BME680 does not measure PM2.5 or PM10; a particulate sensor or external feed is needed.
- LF/HF HRV cannot be computed from 2 s, and a 2 s window does not hold a full breath at 10-20/min.
- 120 mAh (about 444 mWh at 3.7 V) at 12 mW lasts about 37 h, not 72 h.
- Audio is 8 kHz in most places and 4000 Hz in Sec 2.6; an ECG is mentioned but no ECG sensor listed.
- Environmental features are counted as 2 (Sec 4.2) and 12 (Table 3).
- Learning rate is printed as "3e-4 0.001"; F_a is T x 39 in one place and T x 45 in another.
