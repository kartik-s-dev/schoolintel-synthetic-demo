# SchoolIntel - LinkedIn School Influencer Discovery Tool

A Streamlit MVP that analyses five supplied post records and their supplied commenters, deduplicates profiles by profile URL, compares professional evidence with school-network target personas, ranks supplied profiles and exports traceable results.

> **Data access notice:** This tool analyses supplied JSON only. It does not search LinkedIn, scrape posts, retrieve comments live or automate LinkedIn login. Comment completeness and source authorisation are not independently verified. Synthetic records are development-only and must never be presented as real LinkedIn data.

## Setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

Open the local URL printed by Streamlit. First inference may download `sentence-transformers/all-MiniLM-L6-v2`. Set `EMBEDDING_MODEL` to another compatible local Sentence Transformers model if needed.

## Input JSON schema

Root object: `posts` array containing exactly five post records; optional `collection_notes` metadata.

Post: `post_url`, `author`, `date` (ISO-8601), `snippet` (required); `commenters` array (optional, may be empty).

Commenter: `profile_url` is optional; optional fields include `name`, `headline`, `role`, `organisation`, `location`, `bio`, `comment_text`.

Blank profile URLs are retained per post in nested JSON and CSV, never merged or ranked, and shown in a separate UI table. Valid profile URLs are deduplicated while retaining post traceability. Posts may include `collection_note`.

The expected input and output structure is documented in the JSON fixture and the application code.

## Ranking formula and classification

Model: `sentence-transformers/all-MiniLM-L6-v2`.

Each supplied profile context (headline, name, role, organisation, location, bio and comment text) is embedded and compared against eight target personas:

- Consultant
- Former principal
- Director
- Owner
- Trustee
- Edu-entrepreneur
- Multi-school professional
- School decision-maker connection

The highest persona similarity (`best_sim`) determines the base similarity score.

```python
similarity_score = clip(
    (best_sim - 0.10) / (0.60 - 0.10),
    0,
    1,
) * 100

activity_bonus = (
    min(10, 10 * activity_norm)
    if best_sim > 0.22
    else 0
)

raw_score = min(100, similarity_score + activity_bonus)
```

The activity bonus is based on the number of supplied posts commented on, normalised by the dataset maximum. It is capped at 10 points and applies only when similarity is strictly above 0.22.

For 30 or more rankable profiles, min-max scaling is applied only when raw scores vary. For fewer than 30 profiles, the fixed similarity scale is retained without min-max scaling.

After scaling:
- Matched vendor-context profiles are capped at 40.
- Other matched personas have a minimum display score of 0.1.
- Profiles classified as persona `none` receive a score of 0.

Phrase relevance is calculated separately using the supplied search phrase and available comment/profile text. It is not directly added to the final relevance score.

Persona classification also requires direct school-ecosystem evidence. Similarity alone is not sufficient to establish a school decision-making role.

Vendor/service-provider context is treated as a guardrail: such profiles are not treated as proof of school governance, ownership or decision-making authority. Their relevance score is capped as described above.

Displayed scores and persona labels are heuristic estimates, not probabilities or verified credentials.

## Confidence and evidence

Persona classification uses supplied evidence from profile context and comments. Missing or incomplete evidence can reduce confidence or prevent a profile from being classified as a target persona.

The application does not independently verify a person's identity, job title, organisation, school affiliation or decision-making authority.

Headline parsing is limited to supplied text. The application does not complete truncated text or invent missing organisations.

## Exports

CSV contains one row per commenter/post pair with columns:

`post_url, post_author, post_date, commenter_name, commenter_url, role, organisation, location, persona, confidence, score, rank, explanation`

JSON contains nested posts with linked commenters and a separately sorted `ranked_commenters` array.

CSV values are spreadsheet-formula sanitised.

## Architecture

- `app.py`: Streamlit UI, bundled synthetic fixture, data-access warnings, ranked table, profile details, post list and exports.
- `connectors/json_connector.py`: JSON parsing and validation.
- `discovery.py`: Deduplication, persona embeddings, scoring and explanations.
- `services/discovery_service.py`: Discovery orchestration.
- `services/export_service.py`: Linked CSV/JSON exports.
- `tests/`: Automated unit tests.

## Limitations

1. Analyses supplied data only; does not search LinkedIn or discover posts.
2. Comment completeness is not independently verified. `collection_note` is displayed as information when supplied.
3. Blank-profile commenters are retained in the unranked table and exports and are never deduplicated or ranked.
4. Scores and persona classifications are estimates, not probabilities or proof of credentials, role or decision-making authority.
5. Compliant production retrieval requires an official LinkedIn API where the intended use is permitted, or a licensed data provider with documented rights, coverage, pagination, retention and export permissions.
6. No login automation, scraping, CAPTCHA bypass, rate-limit evasion or access-control circumvention is implemented.

The included synthetic fixture uses reserved `.invalid` URLs. It is development-only and is not real LinkedIn data.

**Important delivery limitation:** This MVP does not satisfy a requirement for independently verified real LinkedIn data. That requirement needs an authorised data source and documented permission before it can be claimed as complete.


