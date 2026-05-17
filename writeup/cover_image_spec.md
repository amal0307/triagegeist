# Cover image plan — 560 × 280 px

Required by the submission. Should communicate the project's identity in two seconds: this is *audited* emergency triage AI.

## Composition (recommended)

Horizontal split, 560 × 280:

- **Left 60%**: a clean 5-level acuity bar (1 Immediate → 5 Nonurgent) shown as a triage queue. Each row is a tiny patient icon. One row at level 3 is highlighted with a soft red ring labeled "model flag: likely undertriage."
- **Right 40%**: a small subgroup disparity bar chart (the same one in the writeup) titled "audited reliability."
- Title across the top: **Triagegeist** in a clean sans-serif, accent color `#B23A48` (medical red) on a neutral cream / off-white background.
- Subtitle small under the title: "audited acuity prediction for emergency triage."

## Quick generation options

1. **Figma / Canva**: 560×280 px artboard, drop in the icons and the chart screenshot from `figures/disparity_undertriage_rate.png`.
2. **Programmatic** (recommended for reproducibility): a small matplotlib script at `writeup/make_cover.py` that composes the same figure and exports a 560×280 PNG. Skeleton:

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), dpi=100,
                         gridspec_kw={"width_ratios": [3, 2]})
# ... populate axes[0] with the queue mockup, axes[1] with the disparity bar ...
fig.suptitle("Triagegeist", fontsize=18, fontweight="bold", x=0.05, ha="left")
fig.savefig("cover.png", dpi=100, bbox_inches="tight")
```

## Don't

- No emojis, no stock medical photography, no AI-generated faces.
- No more than two accent colors. Cream + medical red is enough.
- No taglines longer than seven words.