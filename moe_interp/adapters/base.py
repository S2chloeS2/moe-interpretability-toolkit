"""Model-agnostic adapter interfaces.

Two levels of integration are supported:

1. ``RoutingSource`` (required): anything that can yield a routing-record
   DataFrame in the standard schema.  The simplest implementation is
   ``FileAdapter``, which reads CSV/JSONL/Parquet files exported by any
   training code.  This is enough for Experiments 1, 2 and 4.

2. ``InterventionCapable`` (optional): a model that can additionally run
   teacher-forced evaluation with an expert disabled or swapped, while keeping
   the router decisions fixed.  This is needed for Experiment 3 (ablation).

A teammate integrating the team model only needs to subclass ``ModelAdapter``
and implement ``collect_batch`` (and, optionally, the intervention methods).
Nothing in the team model's architecture needs to change: the adapter reads
router outputs via forward hooks or returned tensors.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable

import pandas as pd

from ..data.schema import load_records, validate_records, concat_records


@runtime_checkable
class RoutingSource(Protocol):
    def routing_records(self) -> pd.DataFrame: ...


@runtime_checkable
class InterventionCapable(Protocol):
    """Optional protocol for Experiment 3."""

    @contextmanager
    def expert_disabled(self, expert_id: int, modality: str | None = None) -> Iterator[None]: ...

    @contextmanager
    def expert_swapped(self, src: int, dst: int, modality: str | None = None) -> Iterator[None]: ...

    def per_token_loss(self) -> pd.DataFrame:
        """DataFrame with columns of the routing schema, with ``loss`` filled.

        Must be evaluated with the *same* router decisions as the unmodified
        model (router frozen), on held-out data.
        """
        ...


class FileAdapter:
    """Read routing records exported to CSV/JSONL/Parquet."""

    def __init__(self, *paths: str | Path):
        if not paths:
            raise ValueError("FileAdapter needs at least one path")
        self.paths = [Path(p) for p in paths]

    def routing_records(self) -> pd.DataFrame:
        return concat_records([load_records(p) for p in self.paths])


class ModelAdapter(ABC):
    """Base class for wrapping a live PyTorch MoE model.

    Subclasses implement ``collect_batch`` which returns a list of dicts in the
    routing schema for one batch.  ``routing_records`` iterates the dataloader.
    """

    def __init__(self, model_id: str, seed: int, lambda_lb: float):
        self.model_id = model_id
        self.seed = seed
        self.lambda_lb = lambda_lb

    @abstractmethod
    def iter_batches(self) -> Iterator:
        ...

    @abstractmethod
    def collect_batch(self, batch) -> list[dict]:
        ...

    def routing_records(self) -> pd.DataFrame:
        rows: list[dict] = []
        for batch in self.iter_batches():
            rows.extend(self.collect_batch(batch))
        df = pd.DataFrame(rows)
        for col, val in (("model_id", self.model_id), ("seed", self.seed), ("lambda_lb", self.lambda_lb)):
            if col not in df.columns:
                df[col] = val
        return validate_records(df)
