"""
PPG signal-quality classification and quality-gated heart-rate estimation
=========================================================================

Question: can a simple ML model detect motion-corrupted PPG windows, and does
rejecting those windows make heart-rate estimates more reliable?

This is the core problem for a wearable optical-monitoring device: motion
artefact is the main reason wrist-worn heart-rate estimates fail.

Data: SYNTHETIC PPG (so the project runs anywhere with no downloads, and the
ground-truth heart rate and artefact labels are known exactly). See README.md
for how to swap in real data from PhysioNet.

Run:  python ppg_quality_ml.py
Needs: numpy, scipy, pandas, scikit-learn, matplotlib
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score,
                             accuracy_score, confusion_matrix)

FS = 125            # sampling rate (Hz), same as the BIDMC PPG dataset
WIN_S = 8           # window length (s)
N_SUBJECTS = 30
REC_S = 300         # recording length per subject (s)
SEED = 42
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------------
# 1. Simulate PPG with known heart rate and known motion-artefact segments
# ----------------------------------------------------------------------------
def simulate_subject(rng):
    n = FS * REC_S
    t = np.arange(n) / FS
    hr = rng.uniform(55, 110)                       # subject's resting HR (bpm)
    amp = rng.uniform(0.5, 1.5)                     # pulse amplitude (perfusion)
    noise = rng.uniform(0.02, 0.10) * amp           # sensor noise

    # Beat times with heart-rate variability
    beats, tb = [], rng.uniform(0, 1)
    while tb < REC_S:
        beats.append(tb)
        tb += (60 / hr) * (1 + 0.05 * rng.standard_normal())
    beats = np.array(beats)

    # Each beat = systolic peak + smaller dicrotic wave (two Gaussians)
    ppg = np.zeros(n)
    for b in beats:
        i0, i1 = max(0, int((b - 0.4) * FS)), min(n, int((b + 0.9) * FS))
        tt = t[i0:i1]
        ppg[i0:i1] += amp * (np.exp(-((tt - b) / 0.07) ** 2)
                             + 0.35 * np.exp(-((tt - b - 0.28) / 0.09) ** 2))

    # Respiratory baseline wander + sensor noise
    ppg += 0.3 * amp * np.sin(2 * np.pi * rng.uniform(0.2, 0.35) * t + rng.uniform(0, 6.28))
    ppg += noise * rng.standard_normal(n)

    # Motion artefact: bursts that overlap the cardiac band (0.5-4 Hz)
    mask = np.zeros(n, dtype=bool)
    n_bursts = rng.integers(8, 16)
    for _ in range(n_bursts):
        dur = rng.uniform(3, 10)
        s = rng.uniform(0, REC_S - dur)
        i0, i1 = int(s * FS), int((s + dur) * FS)
        tt = t[i0:i1]
        art = sum(rng.uniform(0.5, 2.0) * amp *
                  np.sin(2 * np.pi * rng.uniform(0.5, 4.0) * tt + rng.uniform(0, 6.28))
                  for _ in range(3))
        art += rng.uniform(0.3, 1.0) * amp * rng.standard_normal(i1 - i0)
        ppg[i0:i1] += art
        mask[i0:i1] = True
    return ppg, beats, mask


# ----------------------------------------------------------------------------
# 2. Pre-processing and feature extraction
# ----------------------------------------------------------------------------
SOS = signal.butter(3, [0.5, 8], btype="band", fs=FS, output="sos")


def bandpass(x):
    return signal.sosfiltfilt(SOS, x)


def fundamental_freq(f, p):
    """Fundamental frequency (Hz) using a harmonic-sum search.

    A plain spectral peak often lands on the 2nd harmonic of the pulse waveform
    and doubles the heart rate. Scoring each candidate f by P(f) + P(2f) favours
    the true fundamental, whose harmonic also carries power.
    """
    cand = (f >= 0.7) & (f <= 3.0)
    fc = f[cand]
    score = np.interp(fc, f, p) + np.interp(2 * fc, f, p)
    return fc[np.argmax(score)]


def spectral_hr(x):
    """Heart rate (bpm) from the harmonic-sum spectral estimate."""
    f, p = signal.welch(x, fs=FS, nperseg=len(x) // 2, nfft=4096)
    return 60 * fundamental_freq(f, p)


def features(x):
    """Signal-quality indices (SQIs) for one filtered window."""
    out = {"std": x.std(), "skew": stats.skew(x), "kurt": stats.kurtosis(x),
           "zcr": np.mean(np.diff(np.sign(x - x.mean())) != 0)}

    f, p = signal.welch(x, fs=FS, nperseg=len(x) // 2, nfft=4096)
    total = p[(f >= 0.5) & (f <= 8)].sum()
    cardiac = (f >= 0.7) & (f <= 3.5)
    out["cardiac_power_frac"] = p[cardiac].sum() / total
    f0 = fundamental_freq(f, p)
    near = (np.abs(f - f0) < 0.2) | (np.abs(f - 2 * f0) < 0.3)
    out["peak_harmonic_frac"] = p[near].sum() / total
    pn = p[(f >= 0.5) & (f <= 8)] / total
    out["spec_entropy"] = -(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn))

    # Beat-based SQIs
    pk, _ = signal.find_peaks(x, distance=int(0.3 * FS), prominence=0.3 * x.std())
    out["n_peaks"] = len(pk)
    ibi = np.diff(pk) / FS
    out["ibi_cv"] = ibi.std() / ibi.mean() if len(ibi) > 2 else 1.0
    out["ibi_implausible"] = np.mean((ibi < 0.33) | (ibi > 1.5)) if len(ibi) else 1.0

    # Template correlation: how alike are the beats within the window?
    half = int(0.4 * FS)
    beats = [x[i - half:i + half] for i in pk if i - half >= 0 and i + half <= len(x)]
    if len(beats) >= 3:
        tmpl = np.mean(beats, axis=0)
        out["template_corr"] = np.mean([np.corrcoef(b, tmpl)[0, 1] for b in beats])
    else:
        out["template_corr"] = 0.0
    return out


# ----------------------------------------------------------------------------
# 3. Build the windowed dataset
# ----------------------------------------------------------------------------
def build_dataset():
    rows, example = [], {}
    for sid in range(N_SUBJECTS):
        ppg, beats, mask = simulate_subject(rng)
        w = WIN_S * FS
        for k in range(len(ppg) // w):
            a, b = k * w, (k + 1) * w
            raw = ppg[a:b]
            x = bandpass(raw)
            in_win = beats[(beats >= a / FS) & (beats < b / FS)]
            if len(in_win) < 3:
                continue
            row = features(x)
            row.update(subject=sid, window=k,
                       label=int(mask[a:b].mean() > 0.25),   # 1 = corrupted
                       hr_true=60 / np.mean(np.diff(in_win)),
                       hr_est=spectral_hr(x))
            rows.append(row)
            if row["label"] == 0 and "clean" not in example and sid == 0:
                example["clean"] = raw
            if row["label"] == 1 and "bad" not in example and sid == 0:
                example["bad"] = raw
    return pd.DataFrame(rows), example


# ----------------------------------------------------------------------------
# 4. Train, evaluate (subject-wise CV), then test quality-gated HR
# ----------------------------------------------------------------------------
def main():
    df, example = build_dataset()
    feat_cols = [c for c in df.columns
                 if c not in ("subject", "window", "label", "hr_true", "hr_est")]
    X, y, groups = df[feat_cols].values, df["label"].values, df["subject"].values
    print(f"{len(df)} windows from {df.subject.nunique()} subjects; "
          f"{y.mean():.0%} corrupted")

    # GroupKFold keeps every window from a subject in the same fold, so the model
    # is always tested on people it has never seen (no leakage between windows).
    cv = GroupKFold(n_splits=5)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED,
                                                class_weight="balanced"),
    }
    results, proba = {}, {}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        pred = (p >= 0.5).astype(int)
        proba[name] = p
        results[name] = {"accuracy": accuracy_score(y, pred),
                         "f1": f1_score(y, pred),
                         "roc_auc": roc_auc_score(y, p)}
        print(f"{name:20s} acc={results[name]['accuracy']:.3f} "
              f"F1={results[name]['f1']:.3f} AUC={results[name]['roc_auc']:.3f}")

    # Quality-gated heart-rate estimation using out-of-fold predictions
    p_rf = proba["Random forest"]
    df["err"] = (df["hr_est"] - df["hr_true"]).abs()
    accepted = p_rf < 0.5
    gating = {"mae_all_bpm": df["err"].mean(),
              "mae_accepted_bpm": df.loc[accepted, "err"].mean(),
              "pct_windows_retained": accepted.mean() * 100,
              "mae_truly_clean_bpm": df.loc[df.label == 0, "err"].mean(),
              "mae_truly_corrupted_bpm": df.loc[df.label == 1, "err"].mean()}
    print("\nHeart-rate error (mean absolute error, bpm)")
    for k, v in gating.items():
        print(f"  {k:26s} {v:6.2f}")
    print("\nConfusion matrix (rows=truth, cols=pred) [clean, corrupted]\n",
          confusion_matrix(y, (p_rf >= 0.5).astype(int)))

    # Feature importance from a final fit on all data (for interpretation only)
    rf = models["Random forest"].fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values()

    # ---- Figure ----
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    t = np.arange(WIN_S * FS) / FS
    ax[0, 0].plot(t, example["clean"], label="clean", lw=1.2)
    ax[0, 0].plot(t, example["bad"] - 4, label="motion-corrupted", lw=1.2)
    ax[0, 0].set(title="Example windows (raw, offset)", xlabel="Time (s)")
    ax[0, 0].legend()
    for name, p in proba.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0, 1].plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.2f})")
    ax[0, 1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0, 1].set(title="ROC, subject-wise cross-validation",
                 xlabel="False positive rate", ylabel="True positive rate")
    ax[0, 1].legend()
    imp.plot.barh(ax=ax[1, 0], title="Random forest feature importance")
    ax[1, 1].bar(["All windows", "Accepted by\nquality model"],
                 [gating["mae_all_bpm"], gating["mae_accepted_bpm"]],
                 color=["#c0504d", "#4f81bd"])
    ax[1, 1].set(title="Heart-rate error (MAE, bpm)", ylabel="bpm")
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)

    with open("metrics.json", "w") as f:
        json.dump({"models": results, "gating": gating}, f, indent=2)
    df.to_csv("window_features.csv", index=False)


if __name__ == "__main__":
    main()
