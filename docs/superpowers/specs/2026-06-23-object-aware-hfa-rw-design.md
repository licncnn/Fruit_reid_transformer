# Object-aware HFA-RW Design

## Goal

Current HFA-RW estimates high-frequency reliability with selected-area and connectivity. This suppresses fragmented high-frequency noise, but it can overestimate samples whose high-frequency mask is connected along fruit boundaries or background leakage. The next experiment adds an object-region prior so high-frequency reliability depends on both spatial organization and location.

## Data Prior

Wogan images have already been YOLO-cropped. For each cropped image, generate an object mask with SAM using the crop-sized box prompt. The mask is stored outside the raw image tree and referenced by image path at training time. If SAM is unavailable during development, a deterministic CV fallback may be used only to debug the pipeline; reported experiments should use SAM masks.

From each object mask, derive three regions on the HFA grid:

- `inner`: eroded object region, treated as most reliable.
- `edge`: object boundary band, partially reliable.
- `outside`: non-object region, unreliable.

## Variants

The Wogan quick experiment compares:

- `HFA-NoRW`: high-frequency auxiliary branch without reliability weighting.
- `HFA-RW`: current reliability, `sqrt(area) * connectivity`.
- `SAM-mask only`: high-frequency supervision is constrained by `M_obj`, but reliability weighting is disabled.
- `SAM + old reliability`: selected high-frequency mask is constrained to `M_obj`; reliability is still `sqrt(area_obj) * connectivity_obj`.
- `SAM + region-aware reliability`: reliability combines object-constrained high-frequency structure and region distribution.

The main region-aware score is:

`R = base * clamp(R_inner + beta * R_edge, 0, 1) * (1 - gamma * R_outside)`

where `base` is the old score computed from the selected high-frequency mask, `R_inner/R_edge/R_outside` are fractions of selected high-frequency cells in each region, `beta=0.5`, and `gamma=1.0` by default.

## Expected Interpretation

If `SAM + old reliability` improves over HFA-RW, the main issue was background leakage. If `SAM + region-aware reliability` further improves, the location distribution of high-frequency responses matters beyond object masking. If `SAM-mask only` is weaker, it shows that object masks alone are not enough; reliability weighting is still needed.

## Scope

This is first a Wogan-only experiment. Wildlife extension is optional after the Wogan result is clear.
