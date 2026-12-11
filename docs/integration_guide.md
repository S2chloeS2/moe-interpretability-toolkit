# Integration guide (for teammates)

Two ways to analyse your MoE model with this toolkit. Neither requires changing
your model.

## A. Export routing records (enough for Experiments 1, 2, 4)

Write one row per decoder position in the schema below and save it as CSV,
JSONL or Parquet (`moe_interp.data.schema.save_records` does validation and
I/O). Then:

```bash
python scripts/run_analysis.py my_records.parquet --out results/mine
```

| column | type | meaning |
|---|---|---|
| sample_id | str | image/caption pair id |
| model_id, seed, lambda_lb | str, int, float | run identity |
| position | int | decoder input position |
| token_id, token_text | int, str | input token at this position (`-1`, `""` for image tokens) |
| modality | `image` / `text` / `special` | |
| word_index | int | word the (sub)token belongs to (`-1` for image/bos) |
| pos | str | POS of the input token (`IMAGE`, `SPECIAL` for bos/eos) |
| target_token_id, target_token_text, target_pos | | next-token target and its POS (`NONE` if no target) |
| expert_id | int | top-1 expert |
| router_probs | list[float] | full softmax over experts |
| patch_row, patch_col | int | image patch grid position (`-1` for text) |
| loss | float | next-token cross-entropy at this position (`NaN` if none) |

POS tagging and alignment helpers: `moe_interp.data.pos.annotate_sequence`
(word-level or subword tokenizers; HF fast tokenizers via
`annotate_with_hf_tokenizer`). It records *both* the input-token POS and the
target-token POS; see the docstring for why.

## B. Live model adapter (adds Experiment 3)

Subclass `moe_interp.adapters.base.ModelAdapter` and implement
`iter_batches()` and `collect_batch(batch) -> list[dict]` (rows as above).
For ablation, also provide the `InterventionCapable` protocol:

```python
with adapter.expert_disabled(e, modality="text"):   # zero expert e's output at text positions
    df = adapter.per_token_loss()                   # same router decisions, loss column filled
with adapter.expert_swapped(i, j, modality="text"): # expert j processes tokens routed to i
    ...
```
Router decisions and gate values must stay those of the unmodified model.
`moe_interp/adapters/nndl_project.py` is a complete example built on the team's
own `evalkit._iv` mechanism (forward hooks; no edits to `model.py`).

## Team checkpoints

```bash
python scripts/export_records.py runs/lam1e-2_s0 --coco ~/coco --feats feats --vocab vocab.json --out records
python scripts/run_ablation.py  runs/lam1e-2_s0 --coco ~/coco --feats feats --vocab vocab.json --out results/team
```
