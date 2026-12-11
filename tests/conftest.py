import pytest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def fake_coco(tmp_path_factory):
    from tests.fake_coco import build
    root = tmp_path_factory.mktemp("fake_coco")
    return build(root)


@pytest.fixture(scope="session")
def synthetic():
    from moe_interp.data.synthetic import generate_synthetic_records
    return generate_synthetic_records(120, pos_strength=0.8, modality_strength=0.9, seed=0)
