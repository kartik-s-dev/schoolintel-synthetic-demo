from __future__ import annotations

import pandas as pd

CSV_COLUMNS = [
    "post_url", "post_author", "post_date", "commenter_name", "commenter_url",
    "role", "organisation", "location", "persona", "confidence", "score", "rank", "explanation",
]


def sanitise_csv_value(value):
    if not isinstance(value, str):
        return value
    probe = value.lstrip(" \\t\\r\\n\\v\\f")
    return "'" + value if probe.startswith(("=", "+", "-", "@")) else value


def sanitise_csv_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    safe = frame.copy()
    for column in safe.columns:
        safe[column] = safe[column].map(sanitise_csv_value)
    return safe


def build_linked_exports(posts, ranked, unranked=None):
    """Return one CSV row per commenter/post edge; blank-URL rows remain unranked."""
    unranked = unranked or []
    rows, nested_posts = [], []
    for post in posts:
        linked = []
        for person in ranked:
            if post["post_url"] not in person.get("commented_on_posts", []):
                continue
            linked.append(person)
            rows.append({
                "post_url": post.get("post_url", ""),
                "post_author": post.get("author", ""),
                "post_date": post.get("date", ""),
                "commenter_name": person.get("name", ""),
                "commenter_url": person.get("profile_url", ""),
                "role": person.get("current_role", ""),
                "organisation": person.get("organisation", ""),
                "location": person.get("location", ""),
                "persona": person.get("persona", ""),
                "confidence": person.get("persona_confidence", ""),
                "score": person.get("relevance_score", ""),
                "rank": person.get("rank", ""),
                "explanation": person.get("explanation", ""),
            })
        unranked_linked = [p for p in unranked if post["post_url"] in p.get("commented_on", p.get("commented_on_posts", []))]
        for person in unranked_linked:
            rows.append({
                "post_url": post.get("post_url", ""), "post_author": post.get("author", ""),
                "post_date": post.get("date", ""), "commenter_name": person.get("name", ""),
                "commenter_url": "", "role": person.get("role", ""), "organisation": person.get("organisation", ""),
                "location": person.get("location", ""), "persona": "unranked", "confidence": "low",
                "score": "", "rank": "", "explanation": "Missing profile URL; retained without deduplication or ranking.",
            })
        nested_posts.append({
            **post,
            "commenters": [{
                "name": p.get("name", ""), "profile_url": p.get("profile_url", ""),
                "role": p.get("current_role", ""), "organisation": p.get("organisation", ""),
                "location": p.get("location", ""), "persona": p.get("persona", ""),
                "score": p.get("relevance_score", ""), "rank": p.get("rank", ""),
                "explanation": p.get("explanation", ""),
            } for p in linked] + [{
                "name": p.get("name", ""), "profile_url": "", "headline": p.get("headline", ""),
                "role": p.get("role", ""), "organisation": p.get("organisation", ""),
                "location": p.get("location", ""), "persona": "unranked", "confidence": "low",
                "score": "", "rank": "", "comment_text": p.get("comment_text", ""),
                "explanation": "Missing profile URL; retained without deduplication or ranking.",
            } for p in unranked_linked],
        })
    return pd.DataFrame(rows, columns=CSV_COLUMNS), nested_posts


def build_ranked_json(phrase, source, posts, ranked, collection_notes, unranked=None):
    _, nested_posts = build_linked_exports(posts, ranked, unranked)
    return {
        "phrase": phrase, "source": source, "posts": nested_posts,
        "ranked_commenters": ranked, "collection_notes": collection_notes,
    }
