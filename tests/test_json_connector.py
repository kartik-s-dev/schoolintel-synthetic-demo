import hashlib
import json
from pathlib import Path

import pytest

from connectors.json_connector import JsonDataConnector


DATA = Path(__file__).parents[1] / "data" / "sample_dataset.json"


def valid_payload():
    return DATA.read_bytes()


def test_loads_valid_json_dataset():
    payload = valid_payload()
    result = JsonDataConnector("Synthetic test data").load(payload)

    assert len(result.posts) == 5
    assert len(result.commenters) == 5
    assert result.source_label == "Synthetic test data"
    assert result.dataset_fingerprint == hashlib.sha256(payload).hexdigest()


def test_rejects_empty_payload():
    with pytest.raises(ValueError, match="non-empty bytes"):
        JsonDataConnector("Test").load(b"")


def test_rejects_non_bytes_payload():
    with pytest.raises(ValueError, match="non-empty bytes"):
        JsonDataConnector("Test").load("not bytes")


def test_rejects_invalid_json():
    with pytest.raises(ValueError, match="Invalid JSON dataset"):
        JsonDataConnector("Test").load(b"{invalid json}")


def test_accepts_utf8_bom_json():
    raw = json.loads(valid_payload().decode("utf-8"))
    payload = b"\xef\xbb\xbf" + json.dumps(raw).encode("utf-8")

    result = JsonDataConnector("Synthetic test data").load(payload)

    assert len(result.posts) == 5


def test_rejects_blank_source_label():
    with pytest.raises(ValueError, match="source_label"):
        JsonDataConnector("   ")


def test_rejects_non_string_source_label():
    with pytest.raises(ValueError, match="source_label"):
        JsonDataConnector(None)


def test_rejects_payload_over_10_mb():
    oversized = b" " * (10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="10 MB upload limit"):
        JsonDataConnector("Test").load(oversized)
