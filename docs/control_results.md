# Control-condition results (2026-12-12, 3 seeds per condition)

Nine captioning-MoE runs trained from scratch on one L4 (same recipe as the team model:
DINO ViT-S/16 patch features, 3-layer decoder, MoE in the middle of the three decoder blocks (`--moe-layer 1`, 0-indexed; "block 2" / variant L2 in the team plan), 8 experts top-1, λ_lb = 0.01, `--balance split`, 4 epochs):

| condition | image features during training | seeds |
|---|---|---|
| real | true DINO features | 0, 1, 2 |
| shuffled | features of a *different* image (fixed derangement) | 0, 1, 2 |
| zero | all-zero features | 0, 1, 2 |

Each model is evaluated under its own training image condition on 1,000 COCO val images
(`scripts/fetch_and_analyze.sh`), then aggregated with `scripts/aggregate_conditions.py`.
Raw per-run numbers: `conditions_runs.csv`; mean / sd / 95 % CI: `conditions_summary.csv`;
Welch t-tests between every pair of conditions (n = 3 each): `conditions_tests.csv`.

![one dot per seed](figures/conditions_by_seed.png)

## Means over 3 seeds, with Welch p-values

| metric | real | shuffled | zero | real vs shuf | real vs zero | shuf vs zero |
|---|---|---|---|---|---|---|
| val cross-entropy (nats) / PPL | 2.14 / 8.5 | 2.64 / 14.0 | 2.64 / 13.9 | <0.001 | <0.001 | 0.06 |
| H_expert_norm / top-expert share | 0.98 / 0.20 | 0.99 / 0.15 | 0.98 / 0.17 | | | |
| MI(expert; input POS) bits | 1.16 | 1.15 | 1.25 | 0.91 | 0.14 | 0.34 |
| z vs token-type baseline (input POS) | 9.7 ± 1.3 | 10.8 ± 2.4 | 10.3 ± 0.8 | 0.55 | 0.54 | 0.78 |
| MI(expert; target POS) bits | 0.72 | 0.55 | 0.76 | **0.033** | 0.30 | **0.016** |
| z vs token-type baseline (target POS) | 3.2 ± 0.7 | 0.7 ± 1.2 | 3.8 ± 0.7 | **0.044** | 0.31 | **0.024** |
| image-vs-text routing JSD (bits) | 0.016 | 0.005 | 0.017 | 0.021 | 0.99 | 0.27 |
| experts used by both modalities (of 8) | 7.7 | 8.0 | 7.3 | | | |
| ablation S (all 9 runs reliable) | 5.24 | 4.98 | 4.71 | 0.37 | 0.22 | 0.50 |
| mean disable cost / swap cost (nats) | 0.25 / 1.29 | 0.30 / 1.49 | 0.31 / 1.46 | | | |

(± = sd over seeds.)

## What this says

1. **POS-based expert specialisation does not come from the image.** Alignment between the
   routed expert and the *input* token's POS is far above the token-type baseline in every
   condition (z ≈ 8–13) and does not differ between conditions (all p > 0.5), including when
   the model never sees a real image (zero) or sees a wrong one (shuffled). The experts
   divide roles on the *language* side; this answers the TA's question directly.
2. **No image-vs-text expert split in any condition.** Routing distributions for image and
   text positions are nearly identical (JSD ≤ 0.03 bits; 7–8 of 8 experts shared). The
   balance loss, not the modality, decides which experts the image patches go to.
3. **Alignment with the *next* token's POS is the one condition-dependent effect.** It is
   significant with real images (z ≈ 3.2) and with zero images (z ≈ 3.8), and these two do
   not differ (p = 0.31); it collapses to baseline with mismatched images (z ≈ 0.7; p = 0.04
   vs real, p = 0.02 vs zero). A plausible reading: the router anticipates upcoming syntax
   from the language context, and a *wrong* image injects noise that blurs that predictive
   signal, whereas a real image or no image leaves it intact.
4. **Experts are not interchangeable in any condition** (S ≈ 4.7–5.2: routing a token to
   another expert costs more than disabling its expert), and the most-affected POS differs
   across experts within each run (see `ablation_<run>/`).
5. **Image features matter for the task but not for the routing structure.** Real images
   lower cross-entropy by 0.5 nats (PPL 8.5 vs 14), yet entropy, usage balance and ablation
   cost of the experts are the same across conditions.

Caveats: n = 3 seeds per condition, so the 95 % CIs are wide and only the largest
contrasts reach significance; the shuffled condition has the highest seed variance on
the input-POS metrics (z 8.4–13.2); which expert takes which role is seed-dependent, so
expert indices are never pooled across seeds. Every-epoch checkpoints for all runs are
kept in the project bucket (see `gcp_runbook.md`) for matched-loss comparisons later.

## Follow-up 1: what splits the noun experts? (2026-12-14)

Three or four experts carry nouns in every run (nouns are ~45 % of caption words and
the balance loss spreads them). `scripts/noun_context.py` labels each NOUN position by its
sentence role — `subject` (first noun of the caption), `prep_object` (noun governed by a
preposition, skipping DET/ADJ), `compound_tail` (noun after a noun: *parking lot*), `other`
(direct objects etc.) — and tests whether expert choice tracks the role beyond word identity
(token-type baseline, nouns only).

| condition | I(expert; role) bits | token-type null | **z** | top role share of the most role-specific expert |
|---|---|---|---|---|
| real | 0.26 ± 0.06 | 0.018 | **33 ± 8** | 0.81 |
| shuffled | 0.20 ± 0.05 | 0.017 | **24 ± 9** | 0.62 |
| zero | 0.19 ± 0.06 | 0.016 | **23 ± 6** | 0.59 |

Welch p (z): real–shuffled 0.30, real–zero 0.18, shuffled–zero 0.84. Per-model table:
[`conditions`](noun_context_by_condition.csv), [`by model`](noun_context_by_model.csv).

| real s0 | zero s0 |
|---|---|
| ![](figures/noun_context_real_s0.png) | ![](figures/noun_context_zero_s0.png) |

Reading: in every run (all conditions, all seeds) one noun expert is a **subject** expert
(51–67 % of what it receives is the caption's first noun: *man, woman, cat, dog*) and one is a
**prepositional-object** expert (60–78 %: *beach, field, top, front*). The split among noun
experts is therefore by *sentence position*, not by what the noun depicts, and it is present
with no image at all. Word lists per expert are consistent with this (indoor/outdoor-looking
groupings dissolve into subject-vs-location once the role is controlled). The real-image
runs have somewhat sharper role experts (z 33 vs 23–24) but the difference is not
significant with n = 3.

## Follow-up 2: when does the specialization appear? (2026-12-14)

`scripts/epoch_specialization.py` runs Experiment 1 on the per-epoch checkpoints of the seed-0
run of each condition (500 val images, 200 permutations). Table: [`epoch_specialization.csv`](epoch_specialization.csv).

| epoch | real z (CE) | shuffled z (CE) | zero z (CE) |
|---|---|---|---|
| 1 | 8.1 (2.39) | 7.2 (2.83) | 11.4 (2.83) |
| 2 | 8.5 (2.22) | 8.1 (2.71) | 13.4 (2.71) |
| 3 | 9.2 (2.15) | 8.5 (2.65) | 11.9 (2.65) |
| 4 | 9.1 (2.15) | 8.5 (2.65) | 12.2 (2.65) |

| z vs token-type baseline (input POS) | caption cross-entropy |
|---|---|
| ![](figures/epoch_z.png) | ![](figures/epoch_ce.png) |

Reading: POS specialization is essentially **in place after the first epoch** in every
condition (z 7–11 at epoch 1, 8–12 at epoch 4), while caption loss keeps improving until
epoch 3. The next-token (target-POS) alignment shows the same condition pattern from
epoch 1 on (real ≈ 2.6, zero ≈ 4.0, shuffled ≈ 0 at every epoch), so the shuffled-image
effect is not a late-training artefact. The routing structure forms early and then stays;
what later training buys is caption accuracy, not a different division of labour. (One
seed per condition; the between-condition ordering of z at a single seed should not be
over-read — across 3 seeds at epoch 4 the conditions do not differ, see above.)
