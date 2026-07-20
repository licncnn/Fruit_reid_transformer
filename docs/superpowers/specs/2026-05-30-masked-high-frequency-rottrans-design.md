# Masked High-Frequency RotTrans Design

## Goal

Test a first practical version of a RotTrans and high-frequency ReID fusion method that is more than a naive second high-frequency classifier branch.

## Motivation

The previous naive fusion trained RotTrans on the RGB image and also trained the same model on a full high-frequency image. That run dropped to `mAP 30.31 / Rank-1 90.90 / mINP 8.94` on Panda ID70 self-removal, far below pure RotTrans and AdaFreq. The likely cause is that the full high-frequency image contains strong background noise, so the auxiliary branch competes with the RGB branch instead of helping it.

## Method

Add an OFJS-lite masked high-frequency image builder:

1. Build the high-frequency image with the existing FFT high-pass operation.
2. Compute a patch-level high-frequency energy map by average-pooling the high-frequency magnitude into a fixed patch grid.
3. Keep only the top-ratio high-energy patches per image.
4. Upsample the patch mask back to image size and multiply it with the high-frequency image.
5. Train with the existing RGB RotTrans loss plus a weak high-frequency auxiliary branch.

The first experiment uses image-space masking rather than token-space attention because it is lower risk and can be tested without modifying the ViT backbone. If this recovers performance, the next version can expose patch tokens and add token-level rotation-consistent high-frequency loss.

## Config

New configuration keys:

- `MODEL.HF_MASK_BRANCH`: enable masked high-frequency image construction.
- `MODEL.HF_MASK_RATIO`: ratio of high-frequency patches kept per image.
- `MODEL.HF_MASK_GRID`: patch grid used for energy selection. For `SIZE_TRAIN [256, 256]` and stride `12`, the RotTrans token grid is close to `21 x 21`, so the default is `[21, 21]`.

Recommended first run:

- `HF_BRANCH=True`
- `HF_MASK_BRANCH=True`
- `HF_MASK_RATIO=0.25`
- `HF_ID_WEIGHT=0.05`
- `HF_CONSISTENCY_WEIGHT=0.03`
- `HF_CONSISTENCY_DETACH=True`
- `MAX_EPOCHS=20`

## Success Criteria

The first goal is to show the masked branch fixes the failed naive fusion. A useful result is:

- clearly above naive fusion (`mAP 30.31`);
- preferably close to pure RotTrans/AdaFreq (`mAP 42+`);
- best case: above both, which would justify moving to token-level rotation-consistent high-frequency selection.

## Verification

Local verification:

- Unit tests for patch-mask shape, ratio, and energy selection behavior.
- Existing manifest and evaluator tests.

Remote verification:

- Start server2 run on `8.154.31.94`.
- Evaluate epoch 20 with the Panda ID70 self-removal evaluator.
