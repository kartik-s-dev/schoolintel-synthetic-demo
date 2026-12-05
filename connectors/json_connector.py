from __future__ import annotations

import hashlib
import json
from typing import Any

from connectors.base import DatasetResult
from discovery import load_records, validate_records

MAX_JSON_BYTES = 10 * 1024 * 1024


class JsonDataConnector:
    """Adapter for authorised or synthetic JSON datasets."""

    def __init__(self, source_label: str):
        if not isinstance(source_label, str) or not source_label.strip():
            raise ValueError("source_label must be a non-empty string")
        self.source_label = source_label.strip()

    def load(self, payload: bytes) -> DatasetResult:
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("JSON dataset must contain non-empty bytes")

        if len(payload) > MAX_JSON_BYTES:
            raise ValueError("JSON dataset exceeds the 10 MB upload limit")

        try:
            raw: dict[str, Any] = json.loads(
                payload.decode("utf-8-sig")
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON dataset: {exc}") from exc

        posts, commenters, unranked = load_records(raw, include_unranked=True)
        validate_records(posts, commenters)

        return DatasetResult(
            posts=posts,
            commenters=commenters,
            unranked_commenters=unranked,
            source_label=self.source_label,
            dataset_fingerprint=hashlib.sha256(payload).hexdigest(),
        )
