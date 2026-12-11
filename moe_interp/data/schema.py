"""Standardized routing-record schema.

One record = one token position in one sample, for one model/seed/lambda.
The schema is the contract between any MoE model (the team's or the demo
model) and every analysis module in this toolkit.

Columns
-------
sample_id        : str   identifier of the image/caption pair
model_id         : str   identifier of the model (e.g. "demo_lambda0.01_seed0")
seed             : int   random seed used for training
lambda_lb        : float load-balancing coefficient
position         : int   token position in the decoder input sequence
token_id         : int   vocabulary id of the input token at this position
token_text       : str   surface text of the input token ("" for image tokens)
modality         : str   "image" | "text" | "special"
word_index       : int   index of the word this (sub)token belongs to (-1 for image)
pos              : str   POS category of the input token (see POS_CATEGORIES)
target_token_id  : int   id of the next-token prediction target (-1 if none)
target_token_text: str   surface text of the target token
target_pos       : str   POS category of the target token
expert_id        : int   expert selected by the router (top-1)
router_probs     : list[float]  full router probability vector
patch_row        : int   image patch row (-1 for text tokens)
patch_col        : int   image patch column (-1 for text tokens)
loss             : float next-token cross-entropy at this position (NaN if N/A)

Storage: CSV (router_probs JSON-encoded), JSONL or Parquet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

POS_CATEGORIES: tuple[str, ...] = (
    "NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "PREP", "OTHER",
)
# Non-linguistic categories, excluded from linguistic analysis by default.
NONLINGUISTIC_CATEGORIES: tuple[str, ...] = ("IMAGE", "SPECIAL", "NONE")

MODALITIES: tuple[str, ...] = ("image", "text", "special")

COLUMNS: tuple[str, ...] = (
    "sample_id", "model_id", "seed", "lambda_lb", "position",
    "token_id", "token_text", "modality", "word_index", "pos",
    "target_token_id", "target_token_text", "target_pos",
    "expert_id", "router_probs", "patch_row", "patch_col", "loss",
)

_DTYPES = {
    "sample_id": str, "model_id": str, "seed": int, "lambda_lb": float,
    "position": int, "token_id": int, "token_text": str, "modality": str,
    "word_index": int, "pos": str, "target_token_id": int,
    "target_token_text": str, "target_pos": str, "expert_id": int,
    "patch_row": int, "patch_col": int, "loss": float,
}


@dataclass
class RoutingRecord:
    sample_id: str
    model_id: str
    seed: int
    lambda_lb: float
    position: int
    token_id: int
    token_text: str
    modality: str
    word_index: int
    pos: str
    target_token_id: int
    target_token_text: str
    target_pos: str
    expert_id: int
    router_probs: list[float] = field(default_factory=list)
    patch_row: int = -1
    patch_col: int = -1
    loss: float = float("nan")

    def to_dict(self) -> dict:
        return asdict(self)


class SchemaError(ValueError):
    pass


def validate_records(df: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Validate and coerce a DataFrame to the routing schema.

    Returns a new DataFrame with canonical column order and dtypes.
    Raises SchemaError on missing columns or invalid categorical values.
    """
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    out = df[list(COLUMNS)].copy()
    for col, typ in _DTYPES.items():
        if typ is str:
            out[col] = out[col].fillna("").astype(str)
        elif typ is int:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(int)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    # router_probs: accept list, ndarray, or JSON string
    out["router_probs"] = out["router_probs"].apply(_coerce_probs)

    bad_mod = set(out["modality"].unique()) - set(MODALITIES)
    if bad_mod:
        raise SchemaError(f"unknown modality values: {sorted(bad_mod)}")
    allowed_pos = set(POS_CATEGORIES) | set(NONLINGUISTIC_CATEGORIES)
    for col in ("pos", "target_pos"):
        bad = set(out[col].unique()) - allowed_pos
        if bad:
            raise SchemaError(f"unknown {col} values: {sorted(bad)}")
    if strict:
        n_exp = out["router_probs"].apply(len)
        if n_exp.nunique() > 1:
            raise SchemaError("router_probs vectors have inconsistent lengths")
        n = int(n_exp.iloc[0]) if len(out) else 0
        if n and ((out["expert_id"] < 0) | (out["expert_id"] >= n)).any():
            raise SchemaError("expert_id out of range of router_probs")
        if (out["expert_id"] < 0).any():
            raise SchemaError("negative expert_id")
    return out.reset_index(drop=True)


def _coerce_probs(x) -> list[float]:
    if isinstance(x, str):
        x = json.loads(x) if x else []
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [float(v) for v in x]


def records_to_dataframe(records: Iterable[RoutingRecord]) -> pd.DataFrame:
    rows = [r.to_dict() if isinstance(r, RoutingRecord) else dict(r) for r in records]
    if not rows:
        return pd.DataFrame(columns=list(COLUMNS))
    return validate_records(pd.DataFrame(rows))


def num_experts(df: pd.DataFrame) -> int:
    """Number of experts, inferred from router_probs (or expert_id if absent)."""
    if len(df) and len(df["router_probs"].iloc[0]):
        return len(df["router_probs"].iloc[0])
    return int(df["expert_id"].max()) + 1


def router_prob_matrix(df: pd.DataFrame) -> np.ndarray:
    """(N, E) array of router probabilities."""
    return np.asarray(df["router_probs"].tolist(), dtype=float)


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def save_records(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = validate_records(df)
    suf = path.suffix.lower()
    if suf == ".csv":
        out = df.copy()
        out["router_probs"] = out["router_probs"].apply(json.dumps)
        out.to_csv(path, index=False)
    elif suf == ".jsonl":
        df.to_json(path, orient="records", lines=True)
    elif suf == ".parquet":
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"unsupported extension {suf}; use .csv/.jsonl/.parquet")
    return path


def load_records(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".csv":
        df = pd.read_csv(path, keep_default_na=False, na_values={"loss": ["nan", "NaN", ""]})
    elif suf == ".jsonl":
        df = pd.read_json(path, orient="records", lines=True)
    elif suf == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported extension {suf}; use .csv/.jsonl/.parquet")
    return validate_records(df)


def concat_records(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    return validate_records(pd.concat(frames, ignore_index=True))
