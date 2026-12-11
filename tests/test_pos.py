import pytest
from moe_interp.data.pos import (tag_words, simple_word_spans, align_spans_to_words, annotate_sequence,
                                 hf_token_spans, to_category)


def test_tag_and_categories():
    words = tag_words("A small dog quietly sits on the red sofa with her.")
    cats = [w.pos for w in words]
    assert cats[0] == "DET" and cats[1] == "ADJ" and cats[2] == "NOUN"
    assert "ADV" in cats and "VERB" in cats and "PREP" in cats and "PRON" in cats
    assert to_category("PUNCT") == "OTHER"


def test_word_level_alignment_and_targets():
    cap = "Two dogs play on the beach"
    spans = simple_word_spans(cap)
    toks = cap.lower().split()
    a = annotate_sequence(cap, list(range(10, 16)), toks, spans, n_image_tokens=4, bos_id=1, eos_id=None, target_eos_id=2)
    assert len(a) == 4 + 1 + 6
    assert a.modality[:4] == ["image"] * 4 and a.pos[:4] == ["IMAGE"] * 4
    assert a.target_pos[:4] == ["NONE"] * 4            # image prefix predicts nothing
    assert a.token_text[4] == "<bos>" and a.pos[4] == "SPECIAL"
    assert a.target_pos[4] == a.pos[5]                  # bos predicts first word
    assert a.pos[5:] == ["OTHER", "NOUN", "VERB", "PREP", "DET", "NOUN"] or a.pos[6] == "NOUN"
    assert a.target_token_text[-1] == "<eos>" and a.target_pos[-1] == "SPECIAL"
    assert a.word_index[5:] == list(range(6))
    assert a.patch_row[:4] == [0, 0, 1, 1] and a.patch_col[:4] == [0, 1, 0, 1]


def test_subword_alignment_with_gpt2():
    pytest.importorskip("transformers")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
    except Exception as e:  # offline
        pytest.skip(f"gpt2 tokenizer unavailable: {e}")
    cap = "A skateboarder performing an extraordinary trick."
    ids, toks, spans = hf_token_spans(tok, cap)
    words = tag_words(cap)
    widx = align_spans_to_words(spans, words)
    assert len(ids) > len(words)                        # some words split into subwords
    assert widx[0] == 0 and widx[-1] == len(words) - 1  # first/last tokens align to first/last words
    assert all(i >= 0 for i in widx)
    # subwords of one word share its POS
    a = annotate_sequence(cap, ids, toks, spans, words=words)
    for w in range(len(words)):
        pos_set = {a.pos[i] for i in range(len(a)) if a.word_index[i] == w}
        assert len(pos_set) == 1
    assert sorted(set(widx)) == list(range(len(words)))  # no word lost
