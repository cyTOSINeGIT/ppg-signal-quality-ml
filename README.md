# PPG signal quality classification and quality-gated heart-rate estimation

**Status: in progress. All results so far use simulated data and must not be read as real-world performance.**

## Question
Motion artefact is a main reason wrist-worn optical (PPG) sensors give unreliable heart-rate estimates. Can a simple machine-learning model flag motion-corrupted windows, and does rejecting them make heart-rate estimates more reliable?

## Data
Synthetic PPG for 30 simulated subjects (125 Hz, 5 minutes each), generated in `ppg_quality_ml.py`. Each recording has heart-rate variability, a two-part pulse shape, respiratory baseline wander, sensor noise and bursts of motion artefact that overlap the cardiac frequency band. Because the data is simulated, the true heart rate and the artefact locations are known exactly.

Windows are 8 s long and non-overlapping (1,110 in total). A window is labelled corrupted if more than 25% of its samples contain artefact.

## Method
1. **Filtering:** 3rd-order Butterworth band-pass, 0.5–8 Hz, applied forwards and backwards (zero-phase). This is non-causal, so it cannot run in real time as written.
2. **Signal-quality features (10):** amplitude statistics (standard deviation, skewness, kurtosis, zero-crossing rate); spectral measures (cardiac-band power fraction, fundamental-plus-harmonic power fraction, spectral entropy); beat-based measures (peak count, inter-beat-interval variability, fraction of implausible intervals, template correlation).
3. **Models:** logistic regression (baseline) and random forest.
4. **Validation:** `GroupKFold` by subject, so each test fold contains only people the model has not seen. Random splitting would put windows from the same person in both training and test data and overstate performance.
5. **Application:** heart rate from a harmonic-sum spectral estimate, compared with ground truth for all windows and for windows the model accepts. A threshold sweep shows the trade-off between data retained and error.

## Results (simulated data)
| | Value |
|---|---|
| Random forest accuracy / F1 / ROC-AUC | 0.975 / 0.964 / 0.998 |
| Logistic regression accuracy / F1 / ROC-AUC | 0.973 / 0.961 / 0.992 |
| Heart-rate MAE, all windows | 8.5 bpm |
| Heart-rate MAE, windows accepted by the model | 1.3 bpm (65% of windows retained) |

![Summary of results](results.png)

### Figures from the notebook

**Filtering** – raw and band-pass filtered signal for one 8-second simulated window.

![Raw and band-pass filtered PPG](figures/filter_raw_vs_bandpass.png)

**ROC curve** – classifier performance, validated by subject.

![ROC curve](figures/roc.png)

**Feature importance** – which signal-quality features the random forest relies on. Standard deviation ranks highest partly because the simulated artefact scales with each subject's pulse amplitude (see Limitations).

![Feature importance](figures/feature_importance.png)

**Heart-rate error** – mean absolute error for all windows compared with windows accepted by the quality model.

![Heart-rate error](figures/hr_error.png)

## Limitations
- **Simulated data.** The artefacts are easier to separate than real motion artefact, so the metrics are optimistic. The labels come from the same simulator that creates the artefact.
- **Threshold selection.** The decision threshold was examined on the same out-of-fold predictions used for evaluation, which is slightly optimistic.
- **Amplitude features.** Standard deviation ranks highly partly because the simulated artefact scales with each subject's pulse amplitude. Real data would need per-recording normalisation.
- **Skin tone.** Not assessed. Simulated data has no skin-tone information, and most public PPG datasets do not record it.
- **A bug fixed along the way:** a plain spectral peak selected the second harmonic and roughly doubled the heart-rate estimate (about 51 bpm error). The harmonic-sum method corrected it.

## Still to do
- [ ] Run on real recordings (e.g. the BIDMC PPG and Respiration dataset on PhysioNet)
- [ ] Use a dataset with real wrist motion (e.g. WESAD or PPG-DaLiA, subject to each dataset's access terms)
- [ ] Replace simulator labels with a stated, defensible labelling rule
- [ ] Choose the threshold on a separate validation set; report confidence intervals
- [ ] Compare against a simple baseline (e.g. a template-correlation threshold)
- [ ] Test a causal (real-time) filter

## Files
- `Physio_ML.ipynb` – step-by-step notebook with outputs
- `ppg_quality_ml.py` – simulation, features and full pipeline
- `results.png` – summary figure
- `figures/` – individual plots from the notebook
- `requirements.txt` – Python packages

## Run
```
pip install -r requirements.txt
python ppg_quality_ml.py
```
