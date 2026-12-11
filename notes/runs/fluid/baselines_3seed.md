# Baseline comparison, 3 seeds (mean MAE / contour px; ours vs best baseline, paired t, df=2)

## darcyood / test

| model | clean | noise 0.01 | noise 0.03 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 0.00018 / 0.78 | 0.000188 / 0.82 | 0.000234 / 1.03 | 0.000263 / 1.17 | 0.00031 / 1.39 | 0.00027 / 1.21 |
| PhysGeo-R | 0.000148 / 0.64 | 0.000185 / 0.81 | 0.000238 / 1.06 | 0.000303 / 1.38 | 0.000368 / 1.69 | 0.000316 / 1.46 |
| PhysGeo-S | 0.000179 / 0.78 | 0.000186 / 0.81 | 0.000231 / 1.02 | 0.000229 / 1.01 | 0.000264 / 1.17 | 0.000248 / 1.11 |
| Voronoi-CNN | 0.000215 / 0.94 | 0.000225 / 0.98 | 0.000276 / 1.21 | 0.000304 / 1.36 | 0.000364 / 1.63 | 0.000333 / 1.51 |
| Senseiver | 0.000194 / 0.86 | 0.0002 / 0.89 | 0.000239 / 1.08 | 0.000232 / 1.04 | 0.000258 / 1.16 | 0.000249 / 1.12 |

- clean: PhysGeo-S 0.000179 vs RecFNO gap 0.00018 → ×1.00 MAE, ×1.00 contour, t=-3.2; minima/field 0.00 vs 15.14
- noise 0.01: PhysGeo-S 0.000186 vs RecFNO gap 0.000188 → ×1.01 MAE, ×1.00 contour, t=-5.9; minima/field 0.00 vs 15.15
- noise 0.03: PhysGeo-S 0.000231 vs RecFNO gap 0.000234 → ×1.01 MAE, ×1.01 contour, t=-5.4; minima/field 0.00 vs 15.33
- drop 0.2: PhysGeo-S 0.000229 vs Senseiver 0.000232 → ×1.01 MAE, ×1.02 contour, t=-0.4; minima/field 0.00 vs 0.60
- drop 0.3: PhysGeo-S 0.000264 vs Senseiver 0.000258 → ×0.98 MAE, ×0.99 contour, t=1.0; minima/field 0.00 vs 0.64
- region 0.2: PhysGeo-S 0.000248 vs Senseiver 0.000249 → ×1.00 MAE, ×1.01 contour, t=-0.1; minima/field 0.00 vs 0.57

## darcyood / ood_forcing

| model | clean | noise 0.01 | noise 0.03 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 0.000537 / 1.64 | 0.00054 / 1.65 | 0.000563 / 1.74 | 0.000644 / 2.02 | 0.000711 / 2.28 | 0.000649 / 2.06 |
| PhysGeo-R | 0.000646 / 1.92 | 0.000647 / 1.97 | 0.000675 / 2.08 | 0.000802 / 2.45 | 0.00089 / 2.73 | 0.000808 / 2.56 |
| PhysGeo-S | 0.000333 / 1.03 | 0.000338 / 1.04 | 0.000362 / 1.12 | 0.000386 / 1.20 | 0.000423 / 1.34 | 0.000412 / 1.28 |
| Voronoi-CNN | 0.00127 / 4.34 | 0.00127 / 4.35 | 0.0013 / 4.45 | 0.00137 / 4.62 | 0.00144 / 4.80 | 0.00141 / 4.73 |
| Senseiver | 0.000499 / 1.54 | 0.000502 / 1.55 | 0.000523 / 1.62 | 0.000542 / 1.69 | 0.00057 / 1.80 | 0.000565 / 1.79 |

- clean: PhysGeo-S 0.000333 vs Senseiver 0.000499 → ×1.50 MAE, ×1.50 contour, t=-9.0; minima/field 0.00 vs 2.00
- noise 0.01: PhysGeo-S 0.000338 vs Senseiver 0.000502 → ×1.49 MAE, ×1.48 contour, t=-9.1; minima/field 0.00 vs 2.02
- noise 0.03: PhysGeo-S 0.000362 vs Senseiver 0.000523 → ×1.45 MAE, ×1.44 contour, t=-9.9; minima/field 0.00 vs 2.00
- drop 0.2: PhysGeo-S 0.000386 vs Senseiver 0.000542 → ×1.41 MAE, ×1.40 contour, t=-8.5; minima/field 0.00 vs 2.10
- drop 0.3: PhysGeo-S 0.000423 vs Senseiver 0.00057 → ×1.35 MAE, ×1.34 contour, t=-7.6; minima/field 0.00 vs 2.17
- region 0.2: PhysGeo-S 0.000412 vs Senseiver 0.000565 → ×1.37 MAE, ×1.39 contour, t=-7.6; minima/field 0.00 vs 2.11

## darcyood / ood_bc

| model | clean | noise 0.01 | noise 0.03 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 0.000672 / 3.12 | 0.000676 / 3.14 | 0.000705 / 3.28 | 0.00077 / 3.58 | 0.000833 / 3.87 | 0.000793 / 3.70 |
| PhysGeo-R | 0.000623 / 3.01 | 0.000651 / 3.06 | 0.00069 / 3.24 | 0.000807 / 3.83 | 0.000888 / 4.22 | 0.00083 / 3.97 |
| PhysGeo-S | 0.000223 / 0.96 | 0.000229 / 0.99 | 0.00027 / 1.18 | 0.000285 / 1.27 | 0.000327 / 1.46 | 0.000303 / 1.35 |
| Voronoi-CNN | 0.000592 / 2.71 | 0.0006 / 2.74 | 0.000644 / 2.94 | 0.000691 / 3.13 | 0.000761 / 3.43 | 0.000728 / 3.31 |
| Senseiver | 0.000686 / 3.23 | 0.000689 / 3.24 | 0.000712 / 3.36 | 0.000727 / 3.41 | 0.000759 / 3.56 | 0.000756 / 3.54 |

- clean: PhysGeo-S 0.000223 vs Voronoi-CNN 0.000592 → ×2.66 MAE, ×2.81 contour, t=-119.0; minima/field 0.00 vs 11.62
- noise 0.01: PhysGeo-S 0.000229 vs Voronoi-CNN 0.0006 → ×2.62 MAE, ×2.76 contour, t=-96.7; minima/field 0.00 vs 11.61
- noise 0.03: PhysGeo-S 0.00027 vs Voronoi-CNN 0.000644 → ×2.38 MAE, ×2.48 contour, t=-69.7; minima/field 0.00 vs 11.67
- drop 0.2: PhysGeo-S 0.000285 vs Voronoi-CNN 0.000691 → ×2.43 MAE, ×2.47 contour, t=-138.2; minima/field 0.00 vs 24.34
- drop 0.3: PhysGeo-S 0.000327 vs Senseiver 0.000759 → ×2.32 MAE, ×2.44 contour, t=-39.3; minima/field 0.00 vs 2.11
- region 0.2: PhysGeo-S 0.000303 vs Voronoi-CNN 0.000728 → ×2.41 MAE, ×2.46 contour, t=-88.3; minima/field 0.00 vs 29.32

## tfrhss / test

| model | clean | noise 0.0125 | noise 0.025 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 0.455 / 4.06 | 0.47 / 4.26 | 0.509 / 4.70 | 0.789 / 6.54 | 0.946 / 7.72 | 0.743 / 6.10 |
| PhysGeo-R | 0.204 / 1.95 | 0.287 / 2.70 | 0.354 / 3.40 | 0.476 / 4.29 | 0.583 / 5.26 | 0.496 / 4.25 |
| PhysGeo-S | 0.101 / 0.98 | — | 0.293 / 2.87 | 0.164 / 1.51 | 0.204 / 1.88 | 0.201 / 1.84 |
| Voronoi-CNN | 0.263 / 2.06 | 0.309 / 2.64 | 0.408 / 3.69 | 0.69 / 4.40 | 0.934 / 5.86 | 0.949 / 6.01 |
| Senseiver | 2.14 / 15.48 | 2.15 / 15.50 | 2.15 / 15.55 | 2.17 / 15.62 | 2.19 / 15.60 | 2.2 / 15.47 |
| Senseiver (tuned) | 0.448 / 4.04 | 0.457 / 4.13 | 0.481 / 4.37 | 0.493 / 4.41 | 0.527 / 4.67 | 0.538 / 4.64 |

- clean: PhysGeo-S 0.101 vs Voronoi-CNN 0.263 → ×2.59 MAE, ×2.11 contour, t=-4.2; minima/field 0.00 vs 166.57
- noise 0.025: PhysGeo-S 0.293 vs Voronoi-CNN 0.408 → ×1.39 MAE, ×1.29 contour, t=-3.4; minima/field 0.00 vs 167.86
- drop 0.2: PhysGeo-S 0.164 vs Senseiver (tuned) 0.493 → ×3.01 MAE, ×2.92 contour, t=-17.7; minima/field 0.00 vs 1267.71
- drop 0.3: PhysGeo-S 0.204 vs Senseiver (tuned) 0.527 → ×2.58 MAE, ×2.49 contour, t=-18.3; minima/field 0.00 vs 1298.00
- region 0.2: PhysGeo-S 0.201 vs Senseiver (tuned) 0.538 → ×2.67 MAE, ×2.52 contour, t=-16.2; minima/field 0.00 vs 1292.61

## tfrhss / ood

| model | clean | noise 0.0125 | noise 0.025 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 9.76 / 39.49 | 9.76 / 39.50 | 9.77 / 39.57 | 10.1 / 42.44 | 10.2 / 43.66 | 10.6 / 44.31 |
| PhysGeo-R | 7.78 / 34.07 | 6.73 / 28.94 | 6.67 / 28.68 | 6.69 / 31.08 | 6.77 / 32.22 | 7.01 / 32.21 |
| PhysGeo-S | 0.129 / 1.19 | — | 0.341 / 3.12 | 0.188 / 1.67 | 0.229 / 2.03 | 0.214 / 1.84 |
| Voronoi-CNN | 0.901 / 4.20 | 0.928 / 4.55 | 0.992 / 5.24 | 1.34 / 6.52 | 1.63 / 8.04 | 1.64 / 7.91 |
| Senseiver | 7.03 / 37.74 | 7.03 / 37.72 | 7.03 / 37.65 | 7.13 / 37.89 | 7.26 / 38.13 | 7.23 / 38.19 |
| Senseiver (tuned) | 7.69 / 36.57 | 7.69 / 36.52 | 7.69 / 36.60 | 7.83 / 37.62 | 7.92 / 38.12 | 7.91 / 38.30 |

- clean: PhysGeo-S 0.129 vs Voronoi-CNN 0.901 → ×6.98 MAE, ×3.52 contour, t=-5.6; minima/field 0.00 vs 202.19
- noise 0.025: PhysGeo-S 0.341 vs Voronoi-CNN 0.992 → ×2.91 MAE, ×1.68 contour, t=-4.9; minima/field 0.00 vs 201.81
- drop 0.2: PhysGeo-S 0.188 vs Voronoi-CNN 1.34 → ×7.13 MAE, ×3.90 contour, t=-10.9; minima/field 0.00 vs 237.64
- drop 0.3: PhysGeo-S 0.229 vs Voronoi-CNN 1.63 → ×7.11 MAE, ×3.97 contour, t=-15.7; minima/field 0.00 vs 262.35
- region 0.2: PhysGeo-S 0.214 vs Voronoi-CNN 1.64 → ×7.65 MAE, ×4.31 contour, t=-13.4; minima/field 0.00 vs 225.63

## ns / test

| model | clean | noise 0.05 | noise 0.1 | drop 0.2 | drop 0.3 | region 0.2 |
|---|---|---|---|---|---|---|
| RecFNO gap | 0.181 / 2.15 | 0.182 / 2.17 | 0.187 / 2.24 | 0.237 / 2.94 | 0.268 / 3.37 | 0.236 / 2.96 |
| PhysGeo-R | 0.138 / 1.64 | 0.147 / 1.76 | 0.158 / 1.92 | 0.212 / 2.59 | 0.246 / 3.03 | 0.213 / 2.63 |
| Voronoi-CNN | 0.152 / 2.02 | 0.164 / 2.22 | 0.192 / 2.60 | 0.213 / 2.93 | 0.253 / 3.49 | 0.271 / 3.82 |
| Senseiver | 0.343 / 5.60 | 0.343 / 5.58 | 0.345 / 5.58 | 0.356 / 5.80 | 0.364 / 5.98 | 0.37 / 6.07 |
| Senseiver (tuned) | 0.212 / 2.93 | 0.214 / 2.95 | 0.22 / 3.02 | 0.233 / 3.20 | 0.247 / 3.36 | 0.246 / 3.35 |

- clean: PhysGeo-R 0.138 vs Voronoi-CNN 0.152 → ×1.10 MAE, ×1.23 contour, t=-31.1; minima/field nan vs nan
- noise 0.05: PhysGeo-R 0.147 vs Voronoi-CNN 0.164 → ×1.12 MAE, ×1.26 contour, t=-44.1; minima/field nan vs nan
- noise 0.1: PhysGeo-R 0.158 vs RecFNO gap 0.187 → ×1.19 MAE, ×1.17 contour, t=-27.5; minima/field nan vs nan
- drop 0.2: PhysGeo-R 0.212 vs Voronoi-CNN 0.213 → ×1.01 MAE, ×1.13 contour, t=-1.1; minima/field nan vs nan
- drop 0.3: PhysGeo-R 0.246 vs Senseiver (tuned) 0.247 → ×1.01 MAE, ×1.11 contour, t=-2.6; minima/field nan vs nan
- region 0.2: PhysGeo-R 0.213 vs RecFNO gap 0.236 → ×1.10 MAE, ×1.12 contour, t=-9.3; minima/field nan vs nan
