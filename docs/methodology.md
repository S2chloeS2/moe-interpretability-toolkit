# Methodology and limitations

## 1. Setting

The team model (`external/nndl_project`) is a frozen DINO ViT-S/16 encoder, a
linear projection, and a 3-layer autoregressive decoder whose block-1 FFN is an
8-expert top-1 MoE with a Switch-style balance loss `λ·N·Σ f_i P_i`. Decoder
input is `[196 image tokens][bos w1 … wn]`; targets are `[w1 … wn eos]`; the loss
is taken at word positions only. Image tokens attend only to image tokens, so
**image routing cannot depend on the caption at inference time**: language can
shape image-position experts only through training gradients.

Earlier team pilots (Nov 2026, `hanan-nana/moe-experiment-log`) found that
zeroing the MoE output at image positions changes the caption loss by ≈ +0.001
nats, while word positions do essentially all the work, and that at λ = 0 one
expert received ≈ 57 % of word tokens. This is why the present analysis is
centred on the language side, as the TA feedback suggested.

## 2. Measures

**Alignment of routing with POS (Experiment 1).** Let E be the expert chosen at a
word position and C its POS category (spaCy universal tags mapped to
NOUN / VERB / ADJ / ADV / PRON / DET / PREP / OTHER). We report
`I(E;C)` in bits and `A = I(E;C)/H(C)` (the proposal's score), `I/H(E)` (the
share of routing entropy explained by POS) and the symmetric NMI. Two POS
labels are attached to each position: the POS of the token the router *reads*
(`pos`) and the POS of the token the position must *predict* (`target_pos`).
Both are reported because the decoder is optimized for the latter.

**Baselines.**
* *Shuffle*: permute expert labels across positions (preserves expert
  utilization and POS frequencies exactly); z-score and permutation p-value.
* *Within-sample shuffle*: same, within each caption (also preserves per-caption
  expert counts).
* *Token-type*: assign each word type one random expert drawn from the observed
  utilization, applied to all its occurrences. Because POS is almost a
  deterministic function of the word, *any* word-consistent router scores
  `I(E;POS) > 0`. A router is only "linguistically organized" if it beats this
  null. (The team's `word_identity_frac` asks a related question.)

**Modality (Experiment 2).** Expert utilization for image vs text tokens (hard
top-1 and soft mean router probability), normalized entropy, Jensen–Shannon
divergence (bits), per-expert preference `log2 P(e|image)/P(e|text)` with a
±1 (2×) threshold, MaxVio `(max_i c_i − c̄)/c̄`.

**Functional specialization (Experiment 3).** With the router frozen (expert
choice and gate value unchanged) we (a) zero expert *i*'s output or (b) let
expert *j* process the tokens routed to *i*, on held-out captions, and measure
the per-token loss change grouped by target POS. `S = Σ_{i≠j}Δ_{i→j} /
((n_active−1)·Σ_iΔ_{i→∅})` follows the proposal; it is reported as unreliable
when the mean disable cost is below 0.005 nats (team threshold), because the
denominator is then noise.

**Load balancing (Experiment 4).** All of the above per λ ∈ {0, 10⁻³, 10⁻²},
split vs pooled balance scope, 3 seeds, side by side with caption CE /
perplexity / BLEU-4 (and the team's CIDEr). *Do not pool by expert index across
seeds*: which expert takes which role is seed-dependent.

## 3. Control conditions

The decisive question raised by the TA is whether linguistic specialization
needs the image at all. We train the same model under three image conditions:

| condition | image features during training and evaluation |
|---|---|
| real | the caption's own image (team runs) |
| shuffled | a fixed derangement: a *different* image, so the input is realistic but uninformative |
| zero | all-zero features: the decoder becomes a caption LM with 196 constant prefix tokens |

Reading the comparison:
* If `A`, the token-type z-score, and the per-POS ablation profile are similar
  across the three, specialization is produced by caption statistics alone.
* Anything present only under `real` is the contribution of visual information.
* Caption quality necessarily differs across conditions (that is the point), so
  specialization is reported next to CE/PPL and never interpreted in isolation.
  Where feasible, compare `real` checkpoints to `shuffled`/`zero` at matched
  caption loss by picking earlier epochs of the `real` run.

## 4. Limitations

* Association ≠ causation. MI between routing and POS says what the router
  tracks. Only interventions (Exp. 3) test function, and only the control
  trainings (Sec. 3) test whether language alone suffices.
* Attention maps are descriptive evidence and are not reported as importance.
* POS tags come from spaCy on original-cased captions; captions are short and
  sometimes ungrammatical, and spaCy's tags are ≈ 97 % accurate on news text,
  less here. The team's NLTK tags are a second opinion.
* `S` is undefined when experts barely matter; we flag it rather than report it.
* One expert dominating word positions (seen at λ = 0) compresses every MI
  value; always read `H_expert_norm` and `n_active_experts` alongside.
* Image routing is independent of the caption by construction, so Experiment 5
  (word→image attention) can only show *where words look*, not what experts do.
* Results from the synthetic generator are never findings; they are labelled.
