import numpy as np
from moe_interp.data.synthetic import generate_synthetic_records
from moe_interp.analysis.linguistic import analyze_linguistic, summarize_models
from moe_interp.analysis.modality import analyze_modality
from moe_interp.analysis.quality import teacher_forced_quality, corpus_bleu4
from moe_interp.analysis.pipeline import analyze_records


def test_linguistic_strength_ordering():
    strong = analyze_linguistic(generate_synthetic_records(150, pos_strength=0.9, seed=0), n_perm=20)
    weak = analyze_linguistic(generate_synthetic_records(150, pos_strength=0.0, modality_strength=0.0, seed=0, model_id="w"), n_perm=20)
    assert strong.mi_input.mi > weak.mi_input.mi + 0.3
    assert strong.baselines["shuffle_input"]["p_value"] < 0.05
    assert weak.baselines["shuffle_input"]["p_value"] > 0.05
    assert strong.counts_input.shape == (8, 8)
    assert abs(strong.utilization.sum() - 1) < 1e-9
    # collapse lowers routing entropy
    col = analyze_linguistic(generate_synthetic_records(150, collapse=0.8, seed=0, model_id="c"), n_perm=5)
    assert col.summary["H_expert_text_norm"] < strong.summary["H_expert_text_norm"]


def test_modality_separation():
    sep = analyze_modality(generate_synthetic_records(100, modality_strength=0.95, seed=0))
    mix = analyze_modality(generate_synthetic_records(100, modality_strength=0.0, pos_strength=0.0, seed=0, model_id="m"))
    assert sep.summary["jsd_image_text_bits"] > 0.3 > mix.summary["jsd_image_text_bits"]
    assert sep.summary["n_image_preferring"] >= 1 and sep.summary["n_text_preferring"] >= 1
    assert set(sep.table["preference"]) <= {"image", "text", "shared", "unused"}
    assert sep.summary["maxvio_image"] >= 0


def test_quality_and_bleu(synthetic):
    q = teacher_forced_quality(synthetic)
    assert q["perplexity"] > 1 and q["loss_by_target_pos"]["DET"] < q["loss_by_target_pos"]["NOUN"]
    hyp = [["a", "dog", "on", "the", "beach"]]
    refs = [[["a", "dog", "on", "the", "beach"], ["dog", "at", "beach"]]]
    b = corpus_bleu4(hyp, refs)
    assert abs(b["bleu4"] - 1.0) < 1e-9
    assert corpus_bleu4([["cat"]], [[["a", "dog", "on", "the", "beach"]]])["bleu4"] == 0.0


def test_pipeline_writes_outputs(tmp_path):
    import pandas as pd
    df = pd.concat([generate_synthetic_records(60, seed=0, lambda_lb=0.0, model_id="m0"),
                    generate_synthetic_records(60, seed=1, lambda_lb=0.01, model_id="m1")], ignore_index=True)
    res = analyze_records(df, tmp_path, n_perm=5, verbose=False)
    assert (tmp_path / "summary_by_model.csv").exists()
    assert (tmp_path / "m0" / "fig_expert_pos_input_col.png").exists()
    assert (tmp_path / "m1" / "modality_summary.json").exists()
    assert (tmp_path / "fig_lambda_A_input.png").exists()
    assert len(res["summary"]) == 2 and set(res["summary"]["model_id"]) == {"m0", "m1"}
    s = summarize_models(res["linguistic"])
    assert {"A_input", "A_target", "MI_input_tokentype"} <= set(s.columns)
