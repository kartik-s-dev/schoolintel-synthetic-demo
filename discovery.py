from __future__ import annotations

import os
import re
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TARGET_PERSONAS = {
    "consultant": "A school or education consultant or advisor who advises schools, school leaders, education institutions or K-12 organisations.",
    "former principal": "A former school principal, headteacher or academic head with direct school leadership experience.",
    "director": "A school director or education institution director involved in school operations, strategy or leadership.",
    "owner": "A school owner, promoter or proprietor responsible for owning or operating one or more schools.",
    "trustee": "A school trustee, trust member or governing board member responsible for school governance or institutional decisions.",
    "edu-entrepreneur": "An education entrepreneur or founder building an education, EdTech, school services or K-12 business.",
    "multi-school professional": "A professional who works across multiple schools through sales, partnerships, training, consulting or institutional programmes.",
    "school decision-maker connection": "A professional with evidenced working relationships or access to school principals, owners, trustees or other school decision-makers.",
}
PERSONA_TO_INDICATOR = {
    "consultant": "consultant",
    "former principal": "former principal",
    "director": "director",
    "owner": "owner",
    "trustee": "trustee",
    "edu-entrepreneur": "edu-entrepreneur",
    "multi-school professional": "multi-school professional",
    "school decision-maker connection": "multi-school professional",
}


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _validate_url(value: str, field: str) -> None:
    try:
        parsed = urlsplit(value)
        valid = parsed.scheme in ("http", "https") and bool(parsed.netloc) and bool(parsed.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{field} must be a valid absolute HTTP(S) URL")


def _parse_date(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.combine(date.fromisoformat(value), datetime.min.time())
        except ValueError as exc:
            raise ValueError(f"Invalid date '{value}'. Use ISO-8601 YYYY-MM-DD or datetime.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_records(raw: dict[str, Any], include_unranked: bool = False):
    if not isinstance(raw, dict) or not isinstance(raw.get("posts"), list):
        raise ValueError("Expected an object containing a 'posts' array")
    posts, by_url, commenters, unranked = [], {}, {}, []

    def add_commenter(c, post_urls):
        if not isinstance(c, dict):
            raise ValueError("Each commenter must be an object")
        profile = _clean(c.get("profile_url"))
        if not isinstance(post_urls, list) or not post_urls:
            raise ValueError("Each commenter must be linked to at least one supplied post")
        for linked_url in post_urls:
            if linked_url not in by_url:
                raise ValueError(f"Commenter references an unknown post: {linked_url}")
        if not profile:
            unranked.append({
                "name": _clean(c.get("name")), "profile_url": "",
                "headline": _clean(c.get("headline")), "role": _clean(c.get("role") or c.get("current_role")),
                "organisation": _clean(c.get("organisation")), "location": _clean(c.get("location")),
                "bio": _clean(c.get("bio")), "comment_text": _clean(c.get("comment_text") or c.get("comment")),
                "commented_on": list(post_urls),
            })
            return
        _validate_url(profile, "Commenter profile_url")
        item = commenters.setdefault(profile, {
            "name": "", "profile_url": profile, "headline": "", "role": "", "organisation": "",
            "location": "", "bio": "", "comment_text": "", "commented_on": [],
        })
        field_map = {
            "name": ("name",), "headline": ("headline",), "role": ("role", "current_role"),
            "organisation": ("organisation",), "location": ("location",),
            "bio": ("bio",), "comment_text": ("comment_text", "comment"),
        }
        for target, candidates in field_map.items():
            for candidate in candidates:
                value = _clean(c.get(candidate))
                if value and value not in item[target]:
                    item[target] = (item[target] + " " + value).strip()
                    break
        for linked_url in post_urls:
            if linked_url not in item["commented_on"]:
                item["commented_on"].append(linked_url)

    for index, p in enumerate(raw["posts"], 1):
        if not isinstance(p, dict):
            raise ValueError(f"Post {index} must be an object")
        url = _clean(p.get("post_url"))
        if not url:
            raise ValueError(f"Post {index} requires post_url")
        _validate_url(url, f"Post {index} post_url")
        if url in by_url:
            raise ValueError(f"Duplicate post_url supplied: {url}")
        author, post_date, snippet = (_clean(p.get(k)) for k in ("author", "date", "snippet"))
        if not author or not post_date or not snippet:
            raise ValueError(f"Post {index} requires author, date and snippet")
        _parse_date(post_date)
        post = {"post_url": url, "author": author, "date": post_date, "snippet": snippet, "collection_note": _clean(p.get("collection_note"))}
        by_url[url] = post
        posts.append(post)
        raw_commenters = p.get("commenters", [])
        if not isinstance(raw_commenters, list):
            raise ValueError(f"Post {index} commenters must be an array")
        for c in raw_commenters:
            add_commenter(c, [url])

    exported = raw.get("commenters", [])
    if not isinstance(exported, list):
        raise ValueError("Top-level commenters must be an array")
    for c in exported:
        if not isinstance(c, dict):
            raise ValueError("Each top-level commenter must be an object")
        links = c.get("commented_on_posts", [])
        if isinstance(links, str):
            links = [x.strip() for x in links.split(";") if x.strip()]
        elif isinstance(links, list):
            links = [_clean(x) for x in links if _clean(x)]
        else:
            raise ValueError("commented_on_posts must be a string or array")
        add_commenter(c, links)
    ordered_posts = sorted(posts, key=lambda x: _parse_date(x["date"]), reverse=True)
    result = (ordered_posts, list(commenters.values()), unranked)
    return result if include_unranked else result[:2]


def validate_records(posts, commenters):
    if not isinstance(posts, list) or not isinstance(commenters, list):
        raise ValueError("Posts and commenters must be lists")
    if len(posts) != 5:
        raise ValueError(f"Expected exactly 5 post records for the assignment workflow; received {len(posts)}")
    for post in posts:
        for field in ("post_url", "author", "date", "snippet"):
            if not _clean(post.get(field)):
                raise ValueError(f"Each post requires {field}")
        _validate_url(_clean(post["post_url"]), "post_url")
        _parse_date(_clean(post["date"]))
    for commenter in commenters:
        if not isinstance(commenter, dict) or not _clean(commenter.get("profile_url")):
            raise ValueError("A commenter is missing profile_url")
        _validate_url(_clean(commenter["profile_url"]), "Commenter profile_url")


def _headline_role_organisation(c):
    """Fill blank role/organisation only when explicitly stated in supplied headline text."""
    role = _clean(c.get("role") or c.get("current_role"))
    organisation = _clean(c.get("organisation"))
    headline = _clean(c.get("headline"))
    if not headline:
        return role, organisation

    # First headline segment is a title; do not infer a company from sector terms.
    first_segment = re.split(r"[|!]", headline, maxsplit=1)[0].split(",", 1)[0].strip()
    if not role and first_segment and first_segment != "...":
        role = first_segment

    # Organisation only when the headline explicitly names one.
    if not organisation:
        explicit = re.search(r"(?:at[ ]+|@[ ]*)([^|,;]+)", headline, flags=re.IGNORECASE)
        if explicit:
            candidate = explicit.group(1).strip().rstrip(".")
            if candidate and candidate != "...":
                organisation = candidate
        elif "," in headline:
            candidate = headline.split(",", 1)[1].split("|", 1)[0].strip()
            if candidate and candidate != "..." and not candidate.lower().startswith(
                ("bpo operations", "strategic partnerships", "edtech", "education", "school ")
            ):
                organisation = candidate
    return role, organisation


def _profile_text(c):
    # Use professional evidence, not names or location, for persona similarity.
    return " ".join(_clean(c.get(k)) for k in ("headline", "role", "organisation", "comment_text", "bio")).strip()


def _indicators(text):
    """Conservative legacy display labels; semantic persona matching remains primary."""
    low = _clean(text).lower()
    terms = {
        "School leadership": ("school principal", "school trustee", "former principal", "school director"),
        "Education advisory": ("school consultant", "education consultant", "education advisor", "education adviser"),
        "Education entrepreneurship": ("edtech", "education entrepreneur", "education startup", "school startup"),
        "Multi-school relationships": ("school partnerships", "school network", "multiple schools", "schools across"),
    }
    return [label for label, phrases in terms.items() if any(term in low for term in phrases)]


def _profile_category(indicator_text):
    value = _clean(indicator_text).lower()
    legacy = {
        "school leadership": "School leadership",
        "education advisory": "Education advisory",
        "education entrepreneurship": "Education entrepreneurship",
        "multi-school relationships": "Multi-school relationships",
    }
    return legacy.get(value, "Other / unclassified")


def _minmax(values):
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [100.0 * (v - lo) / (hi - lo) for v in values]


def analyse_and_rank(phrase, posts, commenters, encoder=None):
    phrase = _clean(phrase)
    if not phrase:
        raise ValueError("Search phrase cannot be empty")
    validate_records(posts, commenters)
    post_rows = [{**p, "commenter_count": sum(p["post_url"] in c["commented_on"] for c in commenters)} for p in posts]
    if not commenters:
        return [], post_rows
    if encoder is None:
        try:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(MODEL_NAME)
        except Exception as exc:
            raise RuntimeError(f"Could not load embedding model '{MODEL_NAME}': {exc}") from exc
    profile_texts = [_profile_text(c) for c in commenters]
    persona_names = list(TARGET_PERSONAS)
    persona_texts = list(TARGET_PERSONAS.values())
    texts = [phrase, *persona_texts, *[t or "No professional information supplied." for t in profile_texts]]
    try:
        vectors = np.asarray(encoder.encode(texts, normalize_embeddings=True), dtype=float)
    except Exception as exc:
        raise RuntimeError(f"Embedding generation failed: {exc}") from exc
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Embedding model returned invalid vectors")
    sim = cosine_similarity(vectors)
    persona_matrix = sim[1:1 + len(persona_names), 1 + len(persona_names):]
    phrase_matrix = sim[0, 1 + len(persona_names):]
    activity = [len(c["commented_on"]) for c in commenters]
    max_activity = max(activity, default=0)
    activity_norm = [n / max_activity if max_activity else 0.0 for n in activity]
    raw_components, classifications = [], []
    education_cues = (
        "school", "schools", "education", "k12", "principal",
        "headteacher", "admission", "teacher", "student", "trustee"
    )
    direct_school_cues = (
        "school consultant", "education consultant",
        "education advisor", "education adviser",
        "school owner", "school owners", "school proprietor",
        "school founder", "school director", "school principal",
        "former principal", "headteacher", "school trustee",
        "school leadership", "school governance",
        "school leader", "school professional",
        "school decision-maker", "school decision maker",
        "multi-school", "advises schools", "advising schools",
        "works with schools", "school leaders"
    )
    provider_cues = (
        "bpo", "service provider", "we work in the",
        "we provide", "our services", "institutional operations",
        "admission growth space"
    )
    out_of_scope_cues = (
        "real estate", "plotted colonies", "property investment",
        "residential plots"
    )
    low_match_threshold = 0.22

    for i, c in enumerate(commenters):
        best_idx = int(np.argmax(persona_matrix[:, i]))
        best_sim = float(np.clip(persona_matrix[best_idx, i], 0, 1))
        if not profile_texts[i]:
            best_sim = 0.0

        comment_text = _clean(c.get("comment_text"))
        if comment_text:
            comment_vector = np.asarray(
                encoder.encode([phrase, comment_text], normalize_embeddings=True),
                dtype=float
            )
            if comment_vector.ndim != 2 or comment_vector.shape[0] != 2 or not np.isfinite(comment_vector).all():
                raise ValueError("Embedding model returned invalid comment vectors")
            phrase_relevance = float(np.clip(
                cosine_similarity(comment_vector[0:1], comment_vector[1:2])[0, 0],
                0, 1
            ))
        elif profile_texts[i]:
            phrase_relevance = float(np.clip(phrase_matrix[i], 0, 1))
        else:
            phrase_relevance = 0.0

        headline = _clean(c.get("headline"))
        bio = _clean(c.get("bio"))
        headline_comment = " ".join((headline, comment_text)).lower()
        parsed_role, parsed_organisation = _headline_role_organisation(c)
        all_evidence = " ".join(
            (headline, comment_text, parsed_role, parsed_organisation, bio)
        ).lower()

        direct_school_evidence = any(cue in all_evidence for cue in direct_school_cues)
        education_evidence = any(cue in headline_comment for cue in education_cues)
        provider_context = any(cue in all_evidence for cue in provider_cues)
        marketing_context = (
            "marketing" in all_evidence
            or "try torre.ai" in all_evidence
            or "no direct school ecosystem connection" in all_evidence
        )
        education_sector_context = any(
            cue in all_evidence for cue in ("edtech", "education", "school", "schools", "k12")
        )
        out_of_scope = any(cue in all_evidence for cue in out_of_scope_cues)

        role_or_organisation_present = bool(parsed_role or parsed_organisation)
        similarity_above_threshold = best_sim > low_match_threshold
        confidence_evidence_count = sum((
            similarity_above_threshold,
            education_evidence,
            role_or_organisation_present
        ))
        confidence = (
            "high" if confidence_evidence_count == 3
            else "medium" if confidence_evidence_count in (1, 2)
            else "low"
        )

        similarity_score = float(np.clip(
            (best_sim - 0.10) / (0.60 - 0.10), 0.0, 1.0
        )) * 100.0
        activity_bonus = min(10.0, 10.0 * activity_norm[i]) if similarity_above_threshold else 0.0
        raw_components.append(min(100.0, similarity_score + activity_bonus))

        evidence = " | ".join(x for x in (
            f"Headline: {headline}" if headline else "",
            f"Role: {parsed_role}" if parsed_role else "",
            f"Organisation: {parsed_organisation}" if parsed_organisation else "",
            f"Bio: {bio}" if bio else "",
            f"Comment: {comment_text}" if comment_text else "",
        ) if x) or "No supplied professional evidence"

        vendor_context = provider_context or marketing_context or (
            education_sector_context and not direct_school_evidence
        )

        if out_of_scope:
            persona, indicator = "none", "none"
            profile_type = "Unrelated / out of scope"
            explanation = (
                f"Out-of-scope evidence; no K12 prospect match established "
                f"from the supplied professional information. Evidence: {evidence}."
            )
        elif provider_context:
            persona, indicator = "none", "none"
            profile_type = "Service provider"
            if confidence == "high":
                confidence = "medium"
            explanation = (
                f"Service provider; not classified as a school decision-maker. "
                f"Evidence: {evidence}."
            )
        elif marketing_context:
            persona, indicator = "none", "none"
            profile_type = "Marketing/vendor"
            if confidence == "high":
                confidence = "medium"
            explanation = (
                f"Marketing/vendor profile; direct school decision-maker evidence "
                f"is not established. Evidence: {evidence}."
            )
        elif not direct_school_evidence:
            persona, indicator = "none", "none"
            profile_type = (
                "Education-sector (unverified)"
                if education_sector_context else "Unclassified"
            )
            if confidence == "high":
                confidence = "medium"
            explanation = (
                "Low match: supplied professional evidence did not meet the persona similarity threshold."
                if best_sim <= low_match_threshold
                else
                f"Insufficient direct school-ecosystem evidence; semantic similarity "
                f"alone is not enough to establish a target persona. Evidence: {evidence}."
            )
        elif best_sim <= low_match_threshold:
            persona, indicator = "none", "none"
            profile_type = "Unclassified"
            explanation = (
                "Low match: supplied professional evidence did not meet the persona similarity threshold."
            )
        else:
            persona = persona_names[best_idx]
            indicator = PERSONA_TO_INDICATOR.get(persona, "none")
            profile_type = "Target prospect"
            explanation = (
                f"Closest semantic persona estimate: {persona}. "
                f"Supplied evidence: \"{evidence}\". "
                "This is a text-similarity estimate, not confirmation of the person's role or credentials. "
                f"Commented on {len(c['commented_on'])} post(s)."
            )
        classifications.append((persona, indicator, confidence, best_sim, phrase_relevance, explanation, vendor_context, parsed_role, parsed_organisation, profile_type))
    final_scores = raw_components
    if len(commenters) >= 30 and raw_components and max(raw_components) > min(raw_components):
        final_scores = _minmax(raw_components)
    final_scores = [
        min(40.0, max(0.1, score)) if classifications[i][6] and classifications[i][0] != "none"
        else max(0.1, score) if classifications[i][0] != "none"
        else 0.0
        for i, score in enumerate(final_scores)
    ]
    ranked = []
    for i, c in enumerate(commenters):
        persona, indicator, confidence, persona_sim, phrase_sim, explanation, vendor_context, parsed_role, parsed_organisation, profile_type = classifications[i]
        ranked.append({
            "name": _clean(c.get("name")), "profile_url": _clean(c.get("profile_url")),
            "headline": _clean(c.get("headline")), "current_role": parsed_role,
            "organisation": parsed_organisation, "location": _clean(c.get("location")),
            "persona": persona, "profile_type": profile_type, "school_ecosystem_indicators": indicator,
            "persona_confidence": confidence, "persona_similarity": round(persona_sim, 4),
            "phrase_relevance": round(phrase_sim, 4), "activity_count": len(c["commented_on"]),
            "relevance_score": round(final_scores[i], 1),
            "semantic_similarity_score": round(persona_sim * 100.0, 1),
            "explanation": explanation, "commented_on_posts": list(c["commented_on"]),
        })
    ranked.sort(key=lambda x: x["relevance_score"], reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    return ranked, post_rows

def export_rows(ranked):
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in ranked]
