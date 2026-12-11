import numpy as np
import pandas as pd
import pytest
from moe_interp.data.schema import (validate_records, save_records, load_records, SchemaError, num_experts, COLUMNS)


def test_roundtrip_all_formats(synthetic, tmp_path):
    for ext in ("csv", "jsonl", "parquet"):
        p = save_records(synthetic, tmp_path / f"r.{ext}")
        back = load_records(p)
        assert list(back.columns) == list(COLUMNS)
        assert len(back) == len(synthetic)
        assert back["expert_id"].tolist() == synthetic["expert_id"].tolist()
        assert np.allclose(np.array(back["router_probs"].tolist()), np.array(synthetic["router_probs"].tolist()), atol=1e-5)
        assert back["loss"].isna().sum() == synthetic["loss"].isna().sum()


def test_validation_errors(synthetic):
    bad = synthetic.copy(); bad.loc[0, "modality"] = "audio"
    with pytest.raises(SchemaError):
        validate_records(bad)
    bad = synthetic.copy(); bad.loc[0, "pos"] = "NOUNS"
    with pytest.raises(SchemaError):
        validate_records(bad)
    bad = synthetic.drop(columns=["expert_id"])
    with pytest.raises(SchemaError):
        validate_records(bad)
    bad = synthetic.copy(); bad.loc[0, "expert_id"] = 99
    with pytest.raises(SchemaError):
        validate_records(bad)


def test_json_string_probs_accepted(synthetic):
    df = synthetic.copy(); df["router_probs"] = df["router_probs"].apply(lambda p: str(list(p)).replace("'", '"'))
    out = validate_records(df)
    assert num_experts(out) == 8
