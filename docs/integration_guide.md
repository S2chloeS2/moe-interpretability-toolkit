# Integration guide

Choose the smallest integration that fits the task.

## A. Write routing records

This is enough for POS, modality, quality, and cross-model analysis.

```python
from moe_interp.data.schema import save_records
save_records(records_dataframe, "records/my_model.parquet")
```

```bash
python scripts/run_analysis.py records/my_model.parquet --out results/my_model
```

| column | type | meaning |
|---|---|---|
| `sample_id` | str | stable image/caption pair id |
| `model_id`, `seed`, `lambda_lb` | str, int, float | run identity |
| `position` | int | decoder input position |
| `token_id`, `token_text` | int, str | input token; `-1`, empty for image |
| `modality` | image/text/special | position type |
| `word_index` | int | aligned word index; `-1` for image/special |
| `pos` | str | input POS; IMAGE/SPECIAL where appropriate |
| `target_token_id`, `target_token_text`, `target_pos` | mixed | next-token target; NONE when absent |
| `expert_id` | int | non-negative top-1 route |
| `router_probs` | list[float] | full expert softmax |
| `patch_row`, `patch_col` | int | image grid; `-1` for text |
| `loss` | float | teacher-forced CE; NaN with no target |

`save_records` validates before writing. `load_records` and `concat_records`
provide reusable I/O. POS helpers are in `moe_interp.data.pos`; keep input POS
(`pos`) and next-token POS (`target_pos`) separate.

## B. Implement a live adapter

```python
from moe_interp.adapters.base import ModelAdapter

class MyAdapter(ModelAdapter):
    def iter_batches(self):
        yield from my_dataloader

    def collect_batch(self, batch):
        # list[dict], one row per decoder position
        ...
```

`ModelAdapter.routing_records()` fills run identity fields when absent and
validates the result. `adapters/nndl_project.py` is the complete pinned-team
example: it loads a checkpoint, reads route/probability tensors, and aligns POS
without editing team source.

## C. Add frozen-router interventions

Only disable/swap ablation needs this interface:

```python
with adapter.expert_disabled(e, modality="text"):
    disabled = adapter.per_token_loss()

with adapter.expert_swapped(src, dst, modality="text"):
    swapped = adapter.per_token_loss()
```

The router choice and gate value must remain unchanged. `per_token_loss()`
returns the same schema so rows match by sample and position.

## Reusable API

| Function/module | Use |
|---|---|
| `metrics.token_type_baseline(expert, category, token_id, stat, ...)` | word-identity null |
| `metrics.shuffle_baseline(expert, category, stat, ...)` | permutation null |
| `metrics.mi_stat(e, c)` | mutual information in bits for any expert-vs-label pair |
| `linguistic.analyze_linguistic(df, ...)` | POS tables, MI, baselines |
| `modality.analyze_modality(df, ...)` | image/text usage and JSD |
| `quality.teacher_forced_quality(df)` | CE, PPL, per-POS loss |
| `pipeline.analyze_records(df, outdir, ...)` | save full analysis and summary |
| `visualization.plots` | consistent report figures |

The label passed as `category` need not be a POS. For the team's RQ2 (expert at
the position of "a" vs the COCO object group of the next word), filter the
records to those positions, add an `obj_group` column, and call
`shuffle_baseline(expert_id, obj_group, mi_stat)`; the expert × group table goes
through `plots.expert_pos_heatmap` unchanged.

## Team checkpoint commands

```bash
python scripts/export_records.py runs/lam1e-2_s0 \
  --coco <coco> --feats feats --vocab vocab.json --out records
python scripts/run_ablation.py runs/lam1e-2_s0 \
  --coco <coco> --feats feats --vocab vocab.json --out results/ablation
```

These are verified against the commit in [compatibility.md](compatibility.md).
A newer checkpoint is not assumed compatible merely because its path matches.

## Text-only routing variants

The current schema validator requires a non-negative expert id, so it does
**not** yet represent bypassed image positions with `-1`. Text linguistic
analysis, quality, and text interventions remain conceptually reusable, but a
text-only-routing integration needs an explicit adapter/schema update and must
skip modality/JSD rather than manufacturing image routes. See
[compatibility.md](compatibility.md).
