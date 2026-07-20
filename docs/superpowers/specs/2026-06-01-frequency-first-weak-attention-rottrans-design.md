# Frequency-First Weak-Attention RotTrans Design

## Goal

Find which high-frequency fusion parameters most affect Panda ID70 self-removal performance, while avoiding the failed strong attention-gating behavior.

## Baseline

Use the current server baseline as the reference:

- Method: Masked HF + RotTrans
- Dataset: Panda ID70 self-removal
- Batch: 16
- NUM_INSTANCE: 4
- Best checkpoint so far: epoch 25
- Result: `mAP 44.82 / Rank-1 94.94 / mINP 11.21`

## Strategy

Keep frequency selection as the main signal. Add attention only as a weak helper, not as a hard filter.

The code will support four mask strategies:

- `frequency`: select top high-frequency patches only.
- `attention_first`: existing attention top-K, then frequency top-Z inside those candidates.
- `soft_attention`: select by `frequency_energy * (1 + gamma * normalized_attention)`.
- `union`: keep frequency top-Z plus attention top-K.

## Experiment Stages

Stage 1 tests high-frequency keep ratio without attention:

- `0.15`
- `0.25`
- `0.35`
- `0.50`

Stage 2 fixes the best keep ratio and tests soft attention:

- `gamma=0.1`
- `gamma=0.2`
- `gamma=0.3`

Stage 3 tests union selection:

- frequency best ratio plus attention `0.10`
- frequency best ratio plus attention `0.15`
- frequency `0.35` plus attention `0.10`

Stage 4, only after choosing the best selection strategy, tests high-frequency loss weights.

## Evaluation

Use formal self-removal evaluation only for comparisons. Internal training validation is logged but not used as the main metric because its Rank-1 is inflated by the non-self-removal query/gallery protocol.

Primary metrics:

- mAP: main ranking metric.
- mINP: difficult-case robustness.
- Rank-1: secondary because earlier results show small tradeoffs against mAP/mINP.
