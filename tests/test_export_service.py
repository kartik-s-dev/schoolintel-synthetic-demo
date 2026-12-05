import pandas as pd

from services.export_service import sanitise_csv_dataframe


def test_sanitises_formula_prefixes():
    frame = pd.DataFrame({
        "name": ["=1+1", "+SUM(A1:A2)", "-1+2", "@SUM(A1)", "Normal Name"]
    })

    result = sanitise_csv_dataframe(frame)

    assert result["name"].tolist() == [
        "'=1+1",
        "'+SUM(A1:A2)",
        "'-1+2",
        "'@SUM(A1)",
        "Normal Name",
    ]


def test_sanitises_formula_after_leading_whitespace():
    frame = pd.DataFrame({"name": ["  =1+1", "\\t@SUM(A1)"]})

    result = sanitise_csv_dataframe(frame)

    assert result["name"].tolist() == ["'  =1+1", "'\\t@SUM(A1)"]


def test_does_not_mutate_original_dataframe():
    frame = pd.DataFrame({"name": ["=1+1"]})

    sanitise_csv_dataframe(frame)

    assert frame.iloc[0, 0] == "=1+1"


def test_preserves_non_string_values():
    frame = pd.DataFrame({"score": [12.5, None]})

    result = sanitise_csv_dataframe(frame)

    assert result.iloc[0, 0] == 12.5


def test_linked_csv_has_required_columns_and_one_row_per_post_edge():
    from services.export_service import CSV_COLUMNS, build_linked_exports
    posts = [{"post_url":"https://example.com/p1","author":"Author","date":"2026-01-01","snippet":"Post"}]
    ranked = [{"name":"Person","profile_url":"https://example.com/u1","current_role":"Role","organisation":"Org","location":"","persona":"consultant","relevance_score":50,"rank":1,"explanation":"Evidence","commented_on_posts":["https://example.com/p1"]}]
    frame, nested = build_linked_exports(posts, ranked)
    assert list(frame.columns) == CSV_COLUMNS
    assert len(frame) == 1
    assert nested[0]["commenters"][0]["profile_url"] == "https://example.com/u1"


def test_linked_export_preserves_each_commenter_post_edge():
    from services.export_service import build_linked_exports
    posts = [{"post_url":f"https://example.com/p{i}","author":"A","date":"2026-01-01","snippet":"S"} for i in (1,2)]
    ranked = [{"name":"P","profile_url":"https://example.com/u","commented_on_posts":[p["post_url"] for p in posts],"relevance_score":20,"rank":1}]
    frame, nested = build_linked_exports(posts, ranked)
    assert len(frame) == 2
    assert [len(p["commenters"]) for p in nested] == [1,1]


def test_blank_profile_url_is_exported_unranked_without_deduplication():
    from services.export_service import CSV_COLUMNS, build_linked_exports
    posts = [{"post_url":"https://example.com/p1","author":"A","date":"2026-01-01","snippet":"S"}]
    unranked = [
        {"name":"No URL A","profile_url":"","commented_on":["https://example.com/p1"]},
        {"name":"No URL B","profile_url":"","commented_on":["https://example.com/p1"]},
    ]
    frame, nested = build_linked_exports(posts, [], unranked)
    assert list(frame.columns) == CSV_COLUMNS
    assert len(frame) == 2
    assert frame["commenter_url"].tolist() == ["", ""]
    assert frame["rank"].tolist() == ["", ""]
    assert [x["name"] for x in nested[0]["commenters"]] == ["No URL A", "No URL B"]


def test_csv_includes_confidence_column():
    from services.export_service import CSV_COLUMNS
    assert "confidence" in CSV_COLUMNS
