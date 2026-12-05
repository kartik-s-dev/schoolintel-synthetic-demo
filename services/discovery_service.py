from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from connectors.json_connector import JsonDataConnector
from discovery import analyse_and_rank, export_rows


@dataclass(frozen=True)
class DiscoveryResult:
    source_label: str
    dataset_fingerprint: str
    posts: list[dict[str, Any]]
    commenters: list[dict[str, Any]]
    unranked_commenters: list[dict[str, Any]]
    ranked_commenters: list[dict[str, Any]]
    post_rows: list[dict[str, Any]]
    export_data: list[dict[str, Any]]


def run_discovery(
    payload: bytes,
    source_label: str,
    phrase: str,
    encoder: Any = None,
) -> DiscoveryResult:
    """Load a supplied dataset, analyse profiles and prepare export records."""

    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("Search phrase cannot be empty")

    dataset = JsonDataConnector(source_label).load(payload)

    ranked, post_rows = analyse_and_rank(
        phrase.strip(),
        dataset.posts,
        dataset.commenters,
        encoder=encoder,
    )

    # Include unranked commenters in per-post activity counts without ranking them.
    unranked_counts = {}
    for commenter in dataset.unranked_commenters:
        for post_url in commenter.get("commented_on", []):
            unranked_counts[post_url] = unranked_counts.get(post_url, 0) + 1

    post_rows = [
        {
            **row,
            "commenter_count": row.get("commenter_count", 0)
            + unranked_counts.get(row["post_url"], 0),
        }
        for row in post_rows
    ]

    return DiscoveryResult(
        source_label=dataset.source_label,
        dataset_fingerprint=dataset.dataset_fingerprint,
        posts=dataset.posts,
        commenters=dataset.commenters,
        unranked_commenters=dataset.unranked_commenters,
        ranked_commenters=ranked,
        post_rows=post_rows,
        export_data=export_rows(ranked),
    )
