# Control-condition results (2026-12-11)

Seven captioning-MoE runs trained from scratch on an L4 (same recipe as the team model:
DINO ViT-S/16 patch features, 3-layer decoder, MoE at block 1, 8 experts top-1, λ_lb = 0.01, 4 epochs):

| condition | image features during training | seeds |
|---|---|---|
| real | true DINO features | 0 |
| shuffled | features of a *different* image (fixed derangement) | 0, 1, 2 |
| zero | all-zero features | 0, 1, 2 |

Each model is evaluated under its own training image condition on 1,000 COCO val images
(`scripts/fetch_and_analyze.sh`), then aggregated with `scripts/aggregate_conditions.py`.
Raw per-run numbers: `conditions_runs.csv`; mean / sd / 95 % CI: `conditions_summary.csv`;
Welch t-tests shuffled vs zero (n = 3 each): `conditions_tests.csv`.

![one dot per seed](figures/conditions_by_seed.png)

## Means (real n = 1, shuffled n = 3, zero n = 3)

| metric | real | shuffled | zero | shuffled vs zero p |
|---|---|---|---|---|
| val cross-entropy (nats) / PPL | 2.14 / 8.5 | 2.64 / 14.0 | 2.64 / 13.9 | 0.06 |
| H_expert_norm / top-expert share | 0.98 / 0.18 | 0.99 / 0.15 | 0.98 / 0.17 | |
| MI(expert; input POS) bits | 1.10 | 1.15 | 1.25 | 0.34 |
| z vs token-type baseline (input POS) | 8.6 | 10.8 ± 2.4 | 10.3 ± 0.8 | 0.78 |
| MI(expert; target POS) bits | 0.68 | 0.55 | 0.76 | **0.016** |
| z vs token-type baseline (target POS) | 2.6 | 0.7 ± 1.2 | 3.8 ± 0.7 | **0.024** |
| image-vs-text routing JSD (bits) | 0.018 | 0.005 | 0.017 | 0.27 |
| experts used by both modalities (of 8) | 7 | 8 | 7.3 | |
| ablation S (all runs reliable) | 4.95 | 4.98 | 4.71 | 0.50 |
| mean disable cost / swap cost (nats) | 0.21 / 1.04 | 0.30 / 1.49 | 0.31 / 1.46 | |

## What this says

1. **POS-based expert specialisation does not come from the image.** Alignment between the
   routed expert and the *input* token's POS is far above the token-type baseline in every
   condition (z ≈ 8–13), including when the model never sees a real image (zero) or sees a
   wrong one (shuffled). The experts divide roles on the *language* side; this answers the
   TA's question directly.
2. **No image-vs-text expert split in any condition.** Routing distributions for image and
   text positions are nearly identical (JSD ≤ 0.03 bits; 7–8 of 8 experts shared). The
   balance loss, not the modality, decides which experts the image patches go to.
3. **Alignment with the *next* token's POS depends on the image condition.** With zero
   images the router is significantly aligned with the upcoming POS (z ≈ 3.8); with shuffled
   images that alignment collapses to baseline (z ≈ 0.7; Welch p = 0.02 for both MI and z).
   Real images sit in between (z = 2.6, one seed). A plausible reading: without images the
   decoder is a pure language model and the router anticipates syntax; mismatched images
   inject noise that the router cannot ignore and that blurs the predictive signal.
4. **Image features matter for the task but not for the routing structure.** Real images
   lower cross-entropy by 0.5 nats (PPL 8.5 vs 14), yet entropy, usage balance and ablation
   cost of the experts are the same across conditions.

Caveats: `real` has one seed only, so the real-vs-control contrasts are trends; the
shuffled condition has high seed variance on the input-POS metrics (z 8.4–13.2); the 95 %
CIs with n = 3 are wide. Every-epoch checkpoints for all runs are kept in the project
bucket (see `gcp_runbook.md`) for matched-loss comparisons later.
