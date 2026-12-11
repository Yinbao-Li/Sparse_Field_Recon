# Scoring of pre-registered predictions (scored 2026-12-10 08:50 CST, after all training; rule unchanged, sha256 61044a9b... verified)
Held-out Argo MAE (K), test 2014-07..2018-06 (air: GHCN, 1991-2015). Learner = arm direct, 3 seeds.

| product | m | prediction | OI | corrected | raw | learner (s0/s1/s2) | learner - OI | months better | outcome |
|---|---|---|---|---|---|---|---|---|---|
| oisst_monthly (check) | 0.105 | win | 0.5814 | 0.5205 | 0.5224 | 0.5563 (0.5576/0.5565/0.5549) | -0.025 | 100 % | HIT |
| hadisst | 0.020 | no win | 0.5732 | 0.5615 | 0.5992 | 0.5578 (0.5574/0.5588/0.5573) | -0.015 | 100 % | MISS |
| cobe2 | 0.022 | no win | 0.5572 | 0.5449 | 0.5653 | 0.5465 (0.5477/0.5465/0.5452) | -0.011 | 100 % | MISS |
| ersst5 | 0.002 | no win | 0.5709 | 0.5697 | 0.5832 | 0.5657 (0.5648/0.5662/0.5661) | -0.005 (tol 0.005) | 90 % | MISS (borderline) |
| ncep1 (air) | 0.037 | none | 0.5917 | 0.5697 | 0.8838 | 0.6076 (0.6006/0.6185/0.6036) | +0.016 | 25 % | n/a; learner LOSES although corrected beats OI |

Score: 1 hit / 3 misses / 1 no-call. The threshold rule failed prospectively. The weaker necessary-condition reading
("learner beats OI only if corrected beats OI") is not contradicted by sign (all m > 0), but ERSSTv5 (m = 0.002) and
NCEP (m = 0.037, learner loses) show that m carries little information about the outcome.
Pattern: the learner beat OI on all four SST products and lost on both air-temperature reanalyses (20CRv3, NCEP R1),
largely independent of m and of the raw product's quality (it beat OI even when trained on products worse than OI).
