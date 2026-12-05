import json
from pathlib import Path

import numpy as np
import pytest

from services.discovery_service import run_discovery


DATA = Path(__file__).parents[1] / "data" / "sample_dataset.json"


class TinyEncoder:
    def encode(self, texts, normalize_embeddings=True):
        return np.array(
            [[1.0, 0.0]] +
            [
                [1.0, 0.0]
                if "principal" in text.lower() or "trustee" in text.lower()
                else [0.0, 1.0]
                for text in texts[1:]
            ]
        )


def valid_payload():
    return DATA.read_bytes()


def test_run_discovery_returns_complete_result():
    result = run_discovery(
        valid_payload(),
        "Synthetic test data",
        "K12 B2B Sales",
        encoder=TinyEncoder(),
    )

    assert len(result.posts) == 5
    assert len(result.commenters) == 5
    assert len(result.ranked_commenters) == 5
    assert len(result.post_rows) == 5
    assert len(result.export_data) == 5
    assert result.source_label == "Synthetic test data"


def test_run_discovery_rejects_blank_phrase():
    with pytest.raises(ValueError, match="Search phrase cannot be empty"):
        run_discovery(valid_payload(), "Test", "   ", encoder=TinyEncoder())


def test_run_discovery_rejects_invalid_json():
    with pytest.raises(ValueError, match="Invalid JSON dataset"):
        run_discovery(b"{invalid}", "Test", "K12 B2B Sales")


def test_run_discovery_preserves_dataset_fingerprint():
    payload = valid_payload()

    result = run_discovery(
        payload,
        "Synthetic test data",
        "K12 B2B Sales",
        encoder=TinyEncoder(),
    )

    import hashlib
    assert result.dataset_fingerprint == hashlib.sha256(payload).hexdigest()
