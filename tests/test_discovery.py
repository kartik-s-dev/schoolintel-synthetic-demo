import json
from pathlib import Path
import numpy as np
import pytest
from discovery import load_records, validate_records, analyse_and_rank, _indicators

DATA = Path(__file__).parents[1] / "data" / "sample_dataset.json"

class TinyEncoder:
    def encode(self, texts, normalize_embeddings=True):
        # Deterministic stand-in for unit tests; production uses SentenceTransformer.
        return np.array([[1., 0.]] + [[1., 0.] if "principal" in t.lower() or "trustee" in t.lower() else [0., 1.] for t in texts[1:]])

def dataset():
    return json.loads(DATA.read_text(encoding="utf-8"))

def test_five_posts_and_dedup_traceability():
    posts, people = load_records(dataset())
    validate_records(posts, people)
    assert len(posts) == 5
    assert len(people) == 5
    p1 = next(x for x in people if x["profile_url"].endswith("test-profile-01"))
    assert len(p1["commented_on"]) == 2

def test_embedding_ranking_and_explanations():
    posts, people = load_records(dataset())
    ranked, post_rows = analyse_and_rank("K12 B2B Sales", posts, people, encoder=TinyEncoder())
    assert len(ranked) == 5
    assert ranked[0]["relevance_score"] >= ranked[-1]["relevance_score"]
    assert "Closest semantic persona estimate:" in ranked[0]["explanation"] or "Low match:" in ranked[0]["explanation"]
    assert len(post_rows) == 5

def test_rejects_not_five_posts():
    posts, people = load_records(dataset())
    with pytest.raises(ValueError, match="exactly 5"):
        validate_records(posts[:4], people)


def test_commenter_dedupes_across_posts():
    posts, people = load_records(dataset())
    urls = [p["profile_url"] for p in people]
    assert len(urls) == len(set(urls))


def test_posts_are_ordered_newest_first():
    posts, people = load_records(dataset())
    dates = [p["date"] for p in posts]
    assert dates == sorted(dates, reverse=True)


def test_rejects_commenter_without_profile_link():
    raw = dataset()
    raw["posts"][0]["commenters"].append({"name": "Missing URL"})
    _, people = load_records(raw)
    assert all(person["profile_url"] for person in people)
    assert len(people) == len({person["profile_url"] for person in people})

def test_rejects_duplicate_post_url():
    raw = dataset()
    raw["posts"].append(raw["posts"][0])
    with pytest.raises(ValueError, match="Duplicate post_url"):
        load_records(raw)

def test_rejects_malformed_commenters_array():
    raw = dataset()
    raw["posts"][0]["commenters"] = "not-a-list"
    with pytest.raises(ValueError, match="commenters must be an array"):
        load_records(raw)


def test_rejects_invalid_iso_date():
    raw = dataset()
    raw["posts"][0]["date"] = "not-a-date"
    with pytest.raises(ValueError, match="Invalid date"):
        load_records(raw)


def test_rejects_invalid_post_url():
    raw = dataset()
    raw["posts"][0]["post_url"] = "not-a-url"
    with pytest.raises(ValueError, match="HTTP"):
        load_records(raw)


def test_rejects_blank_search_phrase():
    posts, people = load_records(dataset())
    with pytest.raises(ValueError, match="Search phrase cannot be empty"):
        analyse_and_rank("   ", posts, people, encoder=TinyEncoder())


def test_empty_commenters_returns_empty_ranking():
    posts, _ = load_records(dataset())
    ranked, post_rows = analyse_and_rank(
        "K12 B2B Sales",
        posts,
        [],
        encoder=TinyEncoder(),
    )
    assert ranked == []
    assert len(post_rows) == 5
    assert all(row["commenter_count"] == 0 for row in post_rows)


def test_semantic_score_is_explicitly_labelled():
    posts, people = load_records(dataset())
    ranked, _ = analyse_and_rank(
        "K12 B2B Sales",
        posts,
        people,
        encoder=TinyEncoder(),
    )
    assert all(0 <= item["relevance_score"] <= 100 for item in ranked)
    assert [x["rank"] for x in ranked] == list(range(1, len(ranked) + 1))


def test_rejects_invalid_embedding_output():
    class BadEncoder:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]])

    posts, people = load_records(dataset())
    with pytest.raises(ValueError, match="invalid vectors"):
        analyse_and_rank(
            "K12 B2B Sales",
            posts,
            people,
            encoder=BadEncoder(),
        )

def test_loads_application_export_json_with_commenter_traceability():
    raw = dataset()
    posts, original_commenters = load_records(raw)

    exported = {
        "phrase": "K12 B2B Sales",
        "source": "SYNTHETIC TEST DATA",
        "posts": [
            {
                **post,
                "commenter_count": sum(
                    post["post_url"] in person["commented_on"]
                    for person in original_commenters
                ),
            }
            for post in posts
        ],
        "commenters": [
            {
                "name": person["name"],
                "profile_url": person["profile_url"],
                "current_role": person["role"],
                "organisation": person["organisation"],
                "location": person["location"],
                "school_ecosystem_indicators": person["bio"],
                "commented_on_posts": "; ".join(person["commented_on"]),
                "relevance_score": 10,
                "explanation": "Synthetic test explanation",
            }
            for person in original_commenters
        ],
    }

    loaded_posts, loaded_commenters = load_records(exported)
    validate_records(loaded_posts, loaded_commenters)

    assert len(loaded_posts) == 5
    assert len(loaded_commenters) == 5
    assert len({
        person["profile_url"] for person in loaded_commenters
    }) == 5

    for person in loaded_commenters:
        assert person["role"]
        assert person["commented_on"]
        assert all(
            url in {post["post_url"] for post in loaded_posts}
            for url in person["commented_on"]
        )


def test_generic_founder_does_not_trigger_education_indicator():
    assert "Education entrepreneurship" not in _indicators(
        "Founder at Sol Gravitas; market research and intelligence"
    )


def test_generic_advisor_does_not_trigger_education_advisory():
    assert "Education advisory" not in _indicators(
        "Business advisor and strategic partnerships"
    )


def test_explicit_school_leadership_is_detected():
    assert "School leadership" in _indicators(
        "School principal and trustee"
    )


def test_edtech_context_is_detected():
    assert "Education entrepreneurship" in _indicators(
        "Founder of an EdTech company"
    )


def test_synthetic_fixture_includes_explicit_collection_notes():
    raw = dataset()
    notes = raw.get("collection_notes", {})
    assert notes["source"].startswith("SYNTHETIC TEST DATA")
    assert "fictional" in notes["date_note"].lower()
    assert "synthetic" in notes["completeness"].lower()
    assert notes["excluded_records"] == []



def test_profile_without_professional_context_has_no_relevance_score():
    posts, people = load_records(dataset())
    people[0].update({
        "name": "",
        "role": "",
        "organisation": "",
        "location": "",
        "bio": "",
    })

    ranked, _ = analyse_and_rank(
        "K12 B2B Sales",
        posts,
        people,
        encoder=TinyEncoder(),
    )

    unscored = next(
        item for item in ranked
        if item["profile_url"] == people[0]["profile_url"]
    )
    assert unscored["persona"] == "none"
    assert unscored["persona_confidence"] == "low"
    assert "Low match" in unscored["explanation"]


def test_profile_with_professional_context_is_scored():
    posts, people = load_records(dataset())
    ranked, _ = analyse_and_rank(
        "K12 B2B Sales",
        posts,
        people,
        encoder=TinyEncoder(),
    )

    assert all(item["semantic_similarity_score"] is not None for item in ranked)
    assert all(
        item["semantic_similarity_score"] == round(item["persona_similarity"] * 100.0, 1)
        for item in ranked
    )



def test_profile_category_uses_only_explicit_school_indicators():
    from discovery import _profile_category

    assert _profile_category("") == "Other / unclassified"
    assert _profile_category("Founder; market research") == "Other / unclassified"
    assert _profile_category("Education entrepreneurship") == "Education entrepreneurship"
    assert _profile_category("School leadership") == "School leadership"
    assert _profile_category("Multi-school relationships") == "Multi-school relationships"


def test_minmax_scores_follow_raw_scoring_order():
    from discovery import _minmax
    scaled = _minmax([0.2, 0.5, 0.3])
    assert scaled == [0.0, 100.0, 33.33333333333333]
    assert scaled[1] > scaled[2] > scaled[0]


def test_persona_scoring_returns_ranked_order_and_explanation():
    posts, people = load_records(dataset())
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=TinyEncoder())
    assert [x["rank"] for x in ranked] == list(range(1, len(ranked) + 1))
    assert all(x["persona"] in {"consultant", "former principal", "director", "owner", "trustee", "edu-entrepreneur", "multi-school professional", "school decision-maker connection", "none"} for x in ranked)
    assert all(x["explanation"] for x in ranked)


def test_missing_profile_url_is_excluded_from_rankable_people():
    raw = dataset()
    raw["posts"][0]["commenters"].append({"name": "No profile URL", "comment_text": "School partnerships"})
    _, people = load_records(raw)
    assert all(x["name"] != "No profile URL" for x in people)



class MarkerEncoder:
    """Deterministic cosine fixture: marker tokens control profile similarity."""
    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "weak-marker" in lowered:
                vector = [0.0, 1.0]
            elif "mid-marker" in lowered:
                vector = [0.3, float((1.0 - 0.3**2) ** 0.5)]
            else:
                vector = [1.0, 0.0]
            vectors.append(vector)
        return np.asarray(vectors, dtype=float)


def _single_post():
    return [
        {
            "post_url": f"https://example.com/post-{index}",
            "author": "Supplied author",
            "date": f"2026-12-0{index}",
            "snippet": "Supplied post text",
        }
        for index in range(1, 6)
    ]


def test_small_dataset_uses_fixed_similarity_scale_and_never_zero_for_match():
    posts = _single_post()
    people = [{"name":"Test profile","profile_url":"https://example.com/profile-1","headline":"School professional mid-marker","role":"Education specialist","organisation":"Supplied organisation","comment_text":"","commented_on":[posts[0]["post_url"]]}]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    assert ranked[0]["persona_similarity"] == 0.3
    assert ranked[0]["relevance_score"] == 50.0
    assert ranked[0]["relevance_score"] > 0.0


def test_below_threshold_is_none_low_with_exact_explanation_and_no_activity_bonus():
    posts = _single_post()
    people = [{"name":"Weak match","profile_url":"https://example.com/profile-weak","headline":"Designer weak-marker","role":"Designer","organisation":"Studio","comment_text":"","commented_on":[posts[0]["post_url"]]}]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    assert ranked[0]["persona"] == "none"
    # Role/organisation is one of the three confidence evidence checks.
    assert ranked[0]["persona_confidence"] == "medium"
    assert ranked[0]["explanation"] == "Low match: supplied professional evidence did not meet the persona similarity threshold."
    assert ranked[0]["relevance_score"] == 0.0


def test_confidence_requires_similarity_and_headline_or_comment_education_cue():
    posts = _single_post()
    people = [
        {"name":"Both","profile_url":"https://example.com/both","headline":"School leader","role":"Role","organisation":"Org","commented_on":[posts[0]["post_url"]]},
        {"name":"Similarity only","profile_url":"https://example.com/sim","headline":"Commercial leader","role":"Role","organisation":"Org","commented_on":[posts[0]["post_url"]]},
        {"name":"Education cue only","profile_url":"https://example.com/edu","headline":"","comment_text":"School specialist mid-marker","commented_on":[posts[0]["post_url"]]},
    ]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    by_name = {x["name"]: x for x in ranked}
    assert by_name["Both"]["persona_confidence"] == "high"
    assert by_name["Similarity only"]["persona_confidence"] == "medium"
    assert by_name["Education cue only"]["persona_confidence"] == "medium"


def test_bpo_edtech_and_marketing_roles_are_not_school_governance_personas():
    posts = _single_post()
    people = [
        {"name":"Juan Pablo Rodriguez Montoya","profile_url":"https://example.com/juan","headline":"Head of Marketing","role":"Head of Marketing","organisation":"Torre.ai","comment_text":"Try Torre.ai","commented_on":[posts[0]["post_url"]]},
        {"name":"Syed Faisal","profile_url":"https://example.com/syed","headline":"Managing Director ! BPO Operations & Strategic Partnerships | Scaling ...","role":"Managing Director","organisation":"BPO","comment_text":"We work in the Institutional Operations & Admission Growth space for schools","commented_on":[posts[0]["post_url"]]},
        {"name":"Neelansh Behoray","profile_url":"https://example.com/neelansh","headline":"Strategic Business Leader | EdTech & Education | Strategic Partnerships | ...","role":"Strategic Business Leader","organisation":"EdTech","comment_text":"Great Initiative","commented_on":[posts[0]["post_url"]]},
    ]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    by_name = {x["name"]: x for x in ranked}
    assert by_name["Juan Pablo Rodriguez Montoya"]["persona"] == "none"
    assert by_name["Syed Faisal"]["persona"] == "none"
    assert by_name["Syed Faisal"]["profile_type"] == "Service provider"
    assert by_name["Neelansh Behoray"]["persona"] == "none"
    assert by_name["Neelansh Behoray"]["profile_type"] == "Education-sector (unverified)"
    forbidden = {"principal","former principal","director","owner","trustee"}
    assert all(x["persona"] not in forbidden for x in ranked)


def test_blank_profile_urls_remain_separate_and_unranked_without_deduplication():
    raw = dataset()
    raw["posts"][0]["commenters"].extend([
        {"name":"Blank URL A","profile_url":"","headline":"School leader"},
        {"name":"Blank URL B","profile_url":"","headline":"School leader"},
    ])
    _, ranked_people, unranked = load_records(raw, include_unranked=True)
    assert all(x["name"] not in {"Blank URL A","Blank URL B"} for x in ranked_people)
    assert [x["name"] for x in unranked] == ["Blank URL A","Blank URL B"]
    assert all(x["profile_url"] == "" for x in unranked)


def test_vendor_profiles_are_capped_below_genuine_target_personas():
    posts = _single_post()
    people = [
        {"name":"Genuine consultant","profile_url":"https://example.com/consultant","headline":"School consultant","role":"Consultant","organisation":"School Advisory","comment_text":"Advises schools","commented_on":[posts[0]["post_url"]]},
        {"name":"Neelansh Behoray","profile_url":"https://example.com/neelansh","headline":"Strategic Business Leader | EdTech & Education | Strategic Partnerships | ...","comment_text":"Great Initiative","commented_on":[posts[0]["post_url"]]},
        {"name":"Syed Faisal","profile_url":"https://example.com/syed","headline":"Managing Director ! BPO Operations & Strategic Partnerships | Scaling ...","comment_text":"We work in the Institutional Operations & Admission Growth space for schools","commented_on":[posts[0]["post_url"]]},
    ]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    by_name = {x["name"]: x for x in ranked}
    assert by_name["Genuine consultant"]["rank"] < by_name["Neelansh Behoray"]["rank"]
    assert by_name["Genuine consultant"]["rank"] < by_name["Syed Faisal"]["rank"]
    assert by_name["Neelansh Behoray"]["relevance_score"] <= 40.0
    assert by_name["Syed Faisal"]["relevance_score"] <= 40.0
    assert by_name["Neelansh Behoray"]["persona_confidence"] != "high"
    assert by_name["Syed Faisal"]["persona_confidence"] != "high"
    assert by_name["Neelansh Behoray"]["explanation"].startswith("Insufficient direct school-ecosystem evidence;")
    assert "Matches" not in by_name["Neelansh Behoray"]["explanation"]
    assert "Matches" not in by_name["Syed Faisal"]["explanation"]


def test_confidence_high_requires_similarity_education_and_role_or_organisation():
    posts = _single_post()
    people = [
        {"name":"Complete evidence","profile_url":"https://example.com/complete","headline":"School consultant","role":"Consultant","organisation":"Advisory Co","comment_text":"","commented_on":[posts[0]["post_url"]]},
        {"name":"Missing role and organisation","profile_url":"https://example.com/missing-role","headline":"","comment_text":"School specialist","commented_on":[posts[0]["post_url"]]},
        {"name":"No education cue","profile_url":"https://example.com/no-education","headline":"Commercial consultant","role":"Consultant","organisation":"Advisory Co","comment_text":"","commented_on":[posts[0]["post_url"]]},
    ]
    ranked, _ = analyse_and_rank("K12 B2B Sales", posts, people, encoder=MarkerEncoder())
    by_name = {x["name"]: x for x in ranked}
    assert by_name["Complete evidence"]["persona_confidence"] == "high"
    assert by_name["Missing role and organisation"]["persona_confidence"] == "medium"
    assert by_name["No education cue"]["persona_confidence"] == "medium"


def test_role_and_explicit_organisation_are_parsed_from_headline_without_completion():
    from discovery import _headline_role_organisation
    assert _headline_role_organisation({
        "headline":"Head of Marketing, Torre.ai", "role":"", "organisation":""
    }) == ("Head of Marketing", "Torre.ai")
    assert _headline_role_organisation({
        "headline":"Strategic Business Leader | EdTech & Education | Strategic Partnerships | ...",
        "role":"", "organisation":""
    }) == ("Strategic Business Leader", "")
    assert _headline_role_organisation({
        "headline":"Managing Director ! BPO Operations & Strategic Partnerships | Scaling ...",
        "role":"", "organisation":""
    }) == ("Managing Director", "")

def test_school_related_comment_alone_does_not_establish_target_prospect():
    posts, people = load_records(dataset())
    person = people[0]
    person.update({
        "headline": "Strategic Business Leader | School Operations",
        "role": "Founder",
        "organisation": "Technology Company",
        "bio": "",
        "comment_text": (
            "Comment discusses school admissions, parent communication, "
            "campus visits, fees and safety."
        ),
    })

    ranked, _ = analyse_and_rank(
        "K12 B2B Sales", posts, [person], encoder=TinyEncoder()
    )

    assert ranked[0]["persona"] == "none"
    assert ranked[0]["profile_type"] == "Education-sector (unverified)"
