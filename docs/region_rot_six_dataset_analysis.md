# Region-Rot Six-Dataset Analysis

Date: 2026-06-05

This report consolidates the current six-dataset results and a lightweight high-frequency mask morphology analysis. Metrics are percentages.

Important provenance note: Panda RotTrans and AdaFreq baseline values are historical recorded reproduction values from the previous session because clean Panda baseline JSON files were not present in the current local/server summaries. The Panda HF/region-rot values and all other listed datasets come from current experiment summaries.

## Full Results

| Dataset | Method | mAP | Rank-1 | mINP |
|---|---:|---:|---:|---:|
| Panda | RotTrans | 42.64 | 96.18 | 10.53 |
| Panda | AdaFreq | 42.27 | 96.39 | 10.60 |
| Panda | HF no region | 45.11 | 96.07 | 11.49 |
| Panda | coarse | 44.82 | 95.32 | 11.40 |
| Panda | valid-mask | 45.09 | 95.48 | 11.80 |
| Tiger | RotTrans | 79.63 | 96.02 | 49.28 |
| Tiger | AdaFreq | 81.02 | 96.02 | 51.46 |
| Tiger | HF no region | 79.47 | 96.10 | 50.51 |
| Tiger | coarse | 81.22 | 96.26 | 52.18 |
| Tiger | valid-mask | 81.05 | 95.95 | 52.59 |
| Leopard | RotTrans | 51.67 | 82.82 | 23.68 |
| Leopard | AdaFreq | 54.16 | 84.73 | 25.06 |
| Leopard | HF no region | 52.79 | 82.44 | 24.92 |
| Leopard | coarse | 53.39 | 82.95 | 24.59 |
| Leopard | valid-mask | 52.45 | 83.08 | 24.97 |
| Seal | RotTrans | 22.69 | 61.21 | 9.40 |
| Seal | AdaFreq | 36.57 | 80.00 | 11.10 |
| Seal | HF no region | 33.67 | 78.52 | 10.62 |
| Seal | coarse | 33.37 | 78.93 | 10.45 |
| Seal | valid-mask | 34.05 | 79.87 | 10.81 |
| Zebra | RotTrans | 59.84 | 85.11 | 30.88 |
| Zebra | AdaFreq | 59.56 | 85.30 | 30.90 |
| Zebra | HF no region | 60.47 | 85.86 | 31.19 |
| Zebra | coarse | 60.11 | 85.11 | 31.14 |
| Zebra | valid-mask | 61.36 | 85.24 | 32.57 |
| WhaleShark | RotTrans | 17.66 | 60.14 | 4.34 |
| WhaleShark | AdaFreq | 20.64 | 63.72 | 4.46 |
| WhaleShark | HF no region | 18.17 | 60.31 | 4.24 |
| WhaleShark | coarse | 19.09 | 63.63 | 4.22 |
| WhaleShark | valid-mask | 19.17 | 62.23 | 4.38 |

## Fixed-Method Averages

| Method | Avg mAP | Avg Rank-1 | Avg mINP |
|---|---:|---:|---:|
| RotTrans | 45.69 | 80.25 | 21.35 |
| AdaFreq | 49.04 | 84.36 | 22.26 |
| HF no region | 48.28 | 83.22 | 22.16 |
| coarse | 48.67 | 83.70 | 22.33 |
| valid-mask | 48.86 | 83.64 | 22.85 |

Compared with fixed baselines:

| Method | Delta mAP vs RotTrans | Delta Rank-1 vs RotTrans | Delta mINP vs RotTrans | Delta mAP vs AdaFreq | Delta Rank-1 vs AdaFreq | Delta mINP vs AdaFreq |
|---|---:|---:|---:|---:|---:|---:|
| HF no region | +2.59 | +2.97 | +0.81 | -0.76 | -1.14 | -0.10 |
| coarse | +2.98 | +3.45 | +0.98 | -0.37 | -0.66 | +0.08 |
| valid-mask | +3.17 | +3.39 | +1.50 | -0.18 | -0.72 | +0.59 |

Interpretation:

- AdaFreq is still the strongest fixed method by average mAP and Rank-1.
- valid-mask is the strongest fixed method by average mINP.
- Therefore valid-mask should not be claimed as a universal main method based on the current table. The stronger claim is: valid-mask region-rot improves difficult-sample robustness, especially on texture-structured datasets.

## Oracle Averages

Oracle by per-dataset mAP:

| Dataset | Best method by mAP | mAP | Rank-1 | mINP |
|---|---|---:|---:|---:|
| Panda | HF no region | 45.11 | 96.07 | 11.49 |
| Tiger | coarse | 81.22 | 96.26 | 52.18 |
| Leopard | AdaFreq | 54.16 | 84.73 | 25.06 |
| Seal | AdaFreq | 36.57 | 80.00 | 11.10 |
| Zebra | valid-mask | 61.36 | 85.24 | 32.57 |
| WhaleShark | AdaFreq | 20.64 | 63.72 | 4.46 |

Average oracle by mAP: 49.84 / 84.34 / 22.81.

Oracle by each metric separately:

| Oracle type | Average |
|---|---:|
| mAP oracle | 49.84 |
| Rank-1 oracle | 84.49 |
| mINP oracle | 22.93 |

The gap between fixed valid-mask mINP and oracle mINP is small: 22.85 vs 22.93. That is the best argument for valid-mask as a robustness-oriented module rather than an average mAP winner.

## Mask Morphology

Mask analysis setup:

- Server data source: actual six manifest files on the 4090 server.
- Samples: 300 query images per dataset.
- Mask rule: frequency-only high-frequency mask, image size 256 x 256, grid 21 x 21, keep ratio 0.50, high-pass filter d=70.
- Valid retention approximates feature-level rotate and inverse-rotate with nearest interpolation for degrees -10 to 10 excluding 0.
- This analyzes the geometry of the high-frequency selection mask, not trained class attention.

| Dataset | Components | Largest Comp. Ratio | Boundary Ratio | Spatial Entropy | Energy Contrast mean/median | Valid Retention |
|---|---:|---:|---:|---:|---:|---:|
| Panda | 4.85 | 0.874 | 0.309 | 0.950 | 4.49 / 4.10 | 0.722 |
| Tiger | 6.62 | 0.836 | 0.300 | 0.948 | 2.70 / 2.44 | 0.793 |
| Leopard | 5.10 | 0.866 | 0.263 | 0.929 | 4.19 / 3.19 | 0.786 |
| Seal | 2.33 | 0.983 | 0.199 | 0.909 | 79.83 / 10.55 | 0.896 |
| Zebra | 5.82 | 0.904 | 0.278 | 0.953 | 2.24 / 2.09 | 0.844 |
| WhaleShark | 5.88 | 0.918 | 0.260 | 0.939 | 4.10 / 3.46 | 0.785 |

## Why Zebra Benefits More

Zebra is the cleanest positive case for valid-mask:

- valid-mask is the best Zebra method: 61.36 mAP and 32.57 mINP.
- It improves mINP by +1.39 over HF no region and +1.67 over AdaFreq.
- Zebra masks have high spatial entropy, high largest-component ratio, and high valid-retention after rotate-inverse-rotate. That means the selected high-frequency tokens are both distributed across the body and stable under the small RotTrans feature rotations.

This matches the intuition: stripe texture creates repeated but coherent high-frequency structures. The valid-mask region loss can constrain stable local texture regions without forcing many invalid edge tokens.

## Why Leopard Does Not Benefit

Leopard is not a strong valid-mask case:

- AdaFreq is best on Leopard: 54.16 mAP.
- valid-mask falls to 52.45 mAP, below HF no region and coarse.
- valid-mask mINP is close to HF no region but still below AdaFreq.

The morphology gives a plausible reason:

- Leopard has lower spatial entropy than Zebra and a more variable energy-contrast distribution.
- Spot patterns and background/crop details can create high-frequency peaks, but these peaks are less consistently aligned as stable identity regions after rotation.
- valid-mask makes the region consistency more local and strict. If the selected spots are noisy, occluded, or partly background-driven, the constraint can over-regularize the branch.

So Leopard does not disprove high-frequency usefulness; it suggests fixed valid-mask region consistency is too rigid for scattered or noisy local textures.

## Method Decision

Current best framing:

- Do not make fixed valid-mask the universal main method.
- Treat HF no region or coarse as the safer average-performance method.
- Treat valid-mask as a robustness module that is especially useful when high-frequency regions are coherent and rotation-stable.

For a paper, the stronger innovation direction is adaptive region-rot:

1. Estimate high-frequency mask reliability using morphology or attention-frequency agreement.
2. Apply stronger valid-mask region consistency on datasets/images with high retention and coherent texture.
3. Down-weight it on images where the mask is boundary-heavy, too concentrated, or likely background-driven.

This directly explains the current table: Zebra benefits, Tiger gains mINP, Panda does not collapse but loses Rank-1, and Leopard/Seal/WhaleShark do not consistently prefer fixed valid-mask.
