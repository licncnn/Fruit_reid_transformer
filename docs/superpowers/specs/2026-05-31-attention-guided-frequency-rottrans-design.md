# Attention-Guided Frequency RotTrans Design

## Goal

Upgrade the masked high-frequency RotTrans experiment from frequency-only patch selection to attention-guided frequency selection.

## Method

The previous version selected high-frequency patches directly by patch energy:

```text
frequency top-Z -> masked high-frequency image
```

This version adds a target-relevance gate from the RGB RotTrans forward pass:

```text
RGB forward -> CLS-to-patch attention
attention top-K -> frequency top-Z inside that candidate set -> masked high-frequency image
```

Default experiment values:

- `HF_ATTENTION_KEEP_RATIO=0.70`
- `HF_MASK_RATIO=0.25`
- `HF_ID_WEIGHT=0.05`
- `HF_CONSISTENCY_WEIGHT=0.03`

## Implementation Notes

- `Attention.forward` stores the latest attention probabilities in `last_attn`.
- RotTrans JPM local-feature mode executes `base.blocks[:-1]`, so the attention source is `base.blocks[-2].attn.last_attn`.
- The training processor extracts mean-head CLS-to-patch attention after the RGB forward and passes it into the high-frequency image builder.
- If attention-guided selection is disabled, the previous frequency-only masked behavior remains available.

## Evaluation

Run locally on Panda ID70 self-removal with the same constrained 8GB GPU settings as the previous masked-HF run:

- `IMS_PER_BATCH=4`
- `NUM_INSTANCE=2`
- `BASE_LR=0.0005`
- `MAX_EPOCHS=20`

Compare official self-removal epoch 15 and epoch 20 against:

- frequency-only masked HF: `44.22 / 95.15 / 11.72`
- pure RotTrans: `42.64 / 96.18 / 10.53`
- AdaFreq: `42.27 / 96.39 / 10.60`
