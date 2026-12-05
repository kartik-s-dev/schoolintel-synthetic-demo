from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class DatasetResult:
    posts: list[dict[str, Any]]
    commenters: list[dict[str, Any]]
    unranked_commenters: list[dict[str, Any]]
    source_label: str
    dataset_fingerprint: str


class DataSourceConnector(Protocol):
    def load(self, payload: bytes) -> DatasetResult:
        """Load, validate and normalise a dataset."""
        ...
