# Pre-registered prediction rule for the teacher criterion (frozen 2026-12-08, before any new product is processed)

## Rule (fixed from the 8 existing cases; not to be changed after this file is hashed)
For a gridded product P used as the training target, and independent in-situ sensors S split as in sst_argo.split
(half as inputs, half held out for scoring), compute WITHOUT any training:
  OI   = MAE at held-out sensors of observation-only optimal interpolation (prior = P's training-period
         seasonal+trend mean and anomaly covariance, sigma as in the pipeline),
  CORR = MAE at held-out sensors of the sensor-corrected product (P as OI background, same covariance and sigma),
  m    = (OI - CORR) / OI   (relative margin).
Prediction for the learned reconstructor trained on P (arm `direct`, 3 seeds, mean MAE at the same held-out sensors):
  m >= 0.05        -> learner beats OI
  m <= 0.03        -> learner does not beat OI (OI better or equal within 0.005 K)
  0.03 < m < 0.05  -> no prediction (reported as such)
Existing cases (fitted, not prospective): OISST 0.090 win, bias0.3 0.087 win, blur1.5 0.084 win, bias0.6 0.071 win,
bias1 0.055 win, blur3 0.038 tie, air/20CRv3 0.021 loss, blur6 0.006 loss.

## Procedure
1. For each new product: preprocess, run the criterion, write m and the prediction into predictions.json
   (append-only, with UTC time), BEFORE any learner is trained on that product.
2. Train/evaluate the learner with the unchanged pipeline (same hyper-parameters as the original systems).
3. Score all predictions, including misses, in the paper.

## Planned new cases
SST vs Argo (monthly, 2014-04 .. 2018-06 test): HadISST1, COBE-SST2, ERSSTv5 (note: ERSSTv5 ingests Argo; reported
separately as a leakage case), OISST monthly mean (consistency check).
Air temperature vs GHCN-M (monthly anomalies, test 1991-): NCEP/NCAR R1, 20CRv2c (NCEP-DOE R2 starts 1979, too short
for the 1951-80 baseline; excluded unless a different baseline is pre-registered).
