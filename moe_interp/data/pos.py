"""POS tagging and subword <-> word <-> routing-position alignment.

Alignment conventions (important for scientific correctness)
-----------------------------------------------------------
* The router at decoder position ``t`` sees the hidden state of the *input*
  token at ``t``.  So ``pos`` is the POS of the input token at ``t``.
* The decoder is trained to predict token ``t+1`` from position ``t``.  So
  ``target_pos`` is the POS of the token at ``t+1``.  Both are recorded because
  an expert may specialize on what it *reads* or on what it is about to
  *predict*; conflating the two is a common error.
* Subword tokens inherit the POS of the word they belong to, via character
  offsets.  Word segmentation comes from spaCy; a subword that straddles two
  spaCy words is assigned to the word with the largest character overlap.
* Image tokens get ``pos="IMAGE"``; BOS/EOS/PAD get ``pos="SPECIAL"``;
  the last position has no target (``target_pos="NONE"``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from .schema import POS_CATEGORIES

# spaCy universal POS tags -> toolkit categories
SPACY_TO_CATEGORY: dict[str, str] = {
    "NOUN": "NOUN", "PROPN": "NOUN",
    "VERB": "VERB", "AUX": "VERB",
    "ADJ": "ADJ",
    "ADV": "ADV",
    "PRON": "PRON",
    "DET": "DET",
    "ADP": "PREP",
    # everything else -> OTHER (NUM, CCONJ, SCONJ, PART, PUNCT, INTJ, SYM, X, SPACE)
}


def to_category(spacy_pos: str) -> str:
    return SPACY_TO_CATEGORY.get(spacy_pos, "OTHER")


@dataclass(frozen=True)
class Word:
    text: str
    start: int   # char offset (inclusive)
    end: int     # char offset (exclusive)
    pos: str     # toolkit category
    spacy_pos: str = ""


@lru_cache(maxsize=1)
def load_nlp(model: str = "en_core_web_sm"):
    import spacy
    try:
        return spacy.load(model, disable=["ner", "lemmatizer"])
    except OSError as e:  # pragma: no cover
        raise RuntimeError(
            f"spaCy model '{model}' not installed. Run: python -m spacy download {model}"
        ) from e


def tag_words(text: str, nlp=None) -> list[Word]:
    """Tokenize + POS-tag a caption with spaCy. Returns char-aligned words."""
    nlp = nlp or load_nlp()
    doc = nlp(text)
    return [
        Word(t.text, t.idx, t.idx + len(t.text), to_category(t.pos_), t.pos_)
        for t in doc if not t.is_space
    ]


def tag_words_batch(texts: Sequence[str], nlp=None, batch_size: int = 256) -> list[list[Word]]:
    nlp = nlp or load_nlp()
    out = []
    for doc in nlp.pipe(texts, batch_size=batch_size):
        out.append([Word(t.text, t.idx, t.idx + len(t.text), to_category(t.pos_), t.pos_)
                    for t in doc if not t.is_space])
    return out


# ----------------------------------------------------------------------------
# Token spans
# ----------------------------------------------------------------------------

_WORD_RE = re.compile(r"\S+")


def simple_word_spans(text: str) -> list[tuple[int, int]]:
    """Whitespace word spans, for word-level tokenizers."""
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def hf_token_spans(tokenizer, text: str, add_special_tokens: bool = False) -> tuple[list[int], list[str], list[tuple[int, int]]]:
    """Token ids, token strings and char spans from a HF *fast* tokenizer."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("hf_token_spans needs a fast tokenizer (offset mapping support)")
    enc = tokenizer(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    spans = [tuple(s) for s in enc["offset_mapping"]]
    toks = tokenizer.convert_ids_to_tokens(ids)
    return ids, toks, spans


def align_spans_to_words(spans: Sequence[tuple[int, int]], words: Sequence[Word]) -> list[int]:
    """Map each token char span to the index of the word with max overlap (-1 if none)."""
    out = []
    for (s, e) in spans:
        best, best_ov = -1, 0
        if e > s:
            for wi, w in enumerate(words):
                ov = min(e, w.end) - max(s, w.start)
                if ov > best_ov:
                    best, best_ov = wi, ov
        out.append(best)
    return out


# ----------------------------------------------------------------------------
# Full annotation of a decoder sequence
# ----------------------------------------------------------------------------

@dataclass
class AnnotatedSequence:
    """Per-position annotation of a full decoder input sequence."""
    token_id: list[int]
    token_text: list[str]
    modality: list[str]
    word_index: list[int]
    pos: list[str]
    target_token_id: list[int]
    target_token_text: list[str]
    target_pos: list[str]
    patch_row: list[int]
    patch_col: list[int]

    def __len__(self) -> int:
        return len(self.token_id)

    def as_columns(self) -> dict[str, list]:
        return self.__dict__.copy()


def annotate_sequence(
    caption: str,
    text_token_ids: Sequence[int],
    text_token_strs: Sequence[str],
    text_token_spans: Sequence[tuple[int, int]],
    n_image_tokens: int = 0,
    patch_grid: tuple[int, int] | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
    bos_text: str = "<bos>",
    eos_text: str = "<eos>",
    nlp=None,
    words: Sequence[Word] | None = None,
    target_eos_id: int | None = None,
    target_eos_text: str = "<eos>",
) -> AnnotatedSequence:
    """Annotate the decoder *input* sequence ``[image...] [bos] text... [eos]``.

    ``text_token_*`` describe the caption tokens only (no bos/eos).  The
    returned sequence has ``n_image_tokens + (1 if bos) + len(text) + (1 if eos)``
    positions; the last input position (eos) is included because the router
    still routes it, but it has no prediction target.

    Teacher-forced training usually feeds ``[img] bos w1..wn`` and predicts
    ``w1..wn eos``: pass ``eos_id=None`` and ``target_eos_id=<eos>`` so the last
    word position gets the EOS target (``target_pos="SPECIAL"``).
    """
    words = list(words) if words is not None else tag_words(caption, nlp)
    widx = align_spans_to_words(text_token_spans, words)
    wpos = [words[i].pos if i >= 0 else "OTHER" for i in widx]

    tid: list[int] = []; ttxt: list[str] = []; mod: list[str] = []
    wi: list[int] = []; pos: list[str] = []; pr: list[int] = []; pc: list[int] = []

    if n_image_tokens:
        if patch_grid is None:
            side = int(round(n_image_tokens ** 0.5))
            patch_grid = (side, side) if side * side == n_image_tokens else (1, n_image_tokens)
        for k in range(n_image_tokens):
            tid.append(-1); ttxt.append(""); mod.append("image"); wi.append(-1); pos.append("IMAGE")
            pr.append(k // patch_grid[1]); pc.append(k % patch_grid[1])
    if bos_id is not None:
        tid.append(int(bos_id)); ttxt.append(bos_text); mod.append("text"); wi.append(-1); pos.append("SPECIAL")
        pr.append(-1); pc.append(-1)
    for i, (t, s) in enumerate(zip(text_token_ids, text_token_strs)):
        tid.append(int(t)); ttxt.append(str(s)); mod.append("text"); wi.append(widx[i]); pos.append(wpos[i])
        pr.append(-1); pc.append(-1)
    if eos_id is not None:
        tid.append(int(eos_id)); ttxt.append(eos_text); mod.append("text"); wi.append(-1); pos.append("SPECIAL")
        pr.append(-1); pc.append(-1)

    n = len(tid)
    tgt_id = [-1] * n; tgt_txt = [""] * n; tgt_pos = ["NONE"] * n
    for p in range(n - 1):
        # only text positions carry a next-token prediction; the image prefix does not
        if mod[p] == "text":
            tgt_id[p] = tid[p + 1]; tgt_txt[p] = ttxt[p + 1]; tgt_pos[p] = pos[p + 1]
    if target_eos_id is not None and n and mod[-1] == "text" and eos_id is None:
        tgt_id[-1] = int(target_eos_id); tgt_txt[-1] = target_eos_text; tgt_pos[-1] = "SPECIAL"
    return AnnotatedSequence(tid, ttxt, mod, wi, pos, tgt_id, tgt_txt, tgt_pos, pr, pc)


def annotate_with_hf_tokenizer(caption: str, tokenizer, n_image_tokens: int = 0, nlp=None, **kw) -> AnnotatedSequence:
    ids, toks, spans = hf_token_spans(tokenizer, caption)
    return annotate_sequence(caption, ids, toks, spans, n_image_tokens=n_image_tokens, nlp=nlp, **kw)


assert set(SPACY_TO_CATEGORY.values()) <= set(POS_CATEGORIES)
