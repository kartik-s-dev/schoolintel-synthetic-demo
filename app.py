from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from connectors.json_connector import JsonDataConnector
from services.discovery_service import run_discovery
from services.export_service import (
    CSV_COLUMNS, build_linked_exports, build_ranked_json, sanitise_csv_dataframe,
)

ROOT = Path(__file__).parent
st.set_page_config(page_title="SchoolIntel | Discovery", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#05070d;--panel:#0b111d;--line:#1b2a3c;--text:#edf5ff;--muted:#8494aa;--cyan:#42d9f5}
html,body,[class*="css"]{font-family:Inter,sans-serif}
.stApp{background:radial-gradient(ellipse at 18% 0%,#101b31 0%,#070b14 42%,#05070d 78%);color:var(--text)}
.block-container{max-width:1600px;padding-top:3.5rem;padding-bottom:3rem}
h1,h2,h3,p,label{color:var(--text)}
[data-testid="stSidebar"]{background:#080e18;border-right:1px solid #182538}
[data-testid="stMetric"]{background:#101a29;border:1px solid #1d3045;padding:12px 15px;border-radius:13px}
[data-testid="stVerticalBlockBorderWrapper"]{background:#0b111d;border:1px solid #1b2a3d!important;border-radius:14px!important}
[data-testid="stButton"]>button,[data-testid="stDownloadButton"]>button{background:#101b2b!important;color:#dcecff!important;border:1px solid #294057!important;border-radius:9px!important}
[data-testid="stDataFrame"]{border:1px solid #1b2a3d;border-radius:12px;overflow:hidden}
.eyebrow{color:#54d7ee;font-size:.68rem;letter-spacing:.15em;font-weight:800;text-transform:uppercase}
.muted{color:#8da0b8;font-size:.82rem}
.hero{border:1px solid #1c3449;background:linear-gradient(110deg,#0c1726,#0a101d);border-radius:16px;padding:20px 23px;margin-bottom:16px}
.score{font-size:2.2rem;font-weight:800;color:#5ce0ef}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## SchoolIntel")
    st.caption("EDUCATION ECOSYSTEM INTELLIGENCE")
    st.divider()
    st.markdown("**DATA SOURCE**")
    st.info("Bundled synthetic test fixture only")
    st.caption("No real LinkedIn records, uploads, live search, scraping or login automation.")

st.markdown("<div class='eyebrow'>◈ SCHOOLINTEL / DISCOVERY WORKSPACE</div>", unsafe_allow_html=True)
st.markdown("<div class='hero'><div class='eyebrow'>AI-powered school ecosystem intelligence</div><h1>Rank the people behind school networks.</h1><div class='muted'>Analyse supplied posts and commenter evidence. Scores are relative estimates, not probabilities.</div></div>", unsafe_allow_html=True)
st.warning("DATA ACCESS NOTICE — This MVP analyses supplied JSON only; it does not discover LinkedIn posts or retrieve comments live. Uploaded records and completeness are not independently verified. Synthetic records are development-only and must not be presented as real LinkedIn data.")

phrase = st.text_input("SEARCH INTENT", "K12 B2B Sales")

try:
    payload = (ROOT / "data" / "sample_dataset.json").read_bytes()
    raw = json.loads(payload.decode("utf-8-sig"))
    source_label = (
        "SYNTHETIC TEST DATA ? fictional placeholders only; "
        "not genuine LinkedIn people, posts, comments or activity"
    )

    for i, post in enumerate(raw.get("posts", []), 1):
        comments = post.get("commenters", []) if isinstance(post, dict) else []
        if not comments:
            note = str(post.get("collection_note", "")).strip()
            if note:
                st.info(f"Post {i}: {note}")
            else:
                st.warning(f"Post {i}: zero synthetic commenters supplied.")
        for j, person in enumerate(comments, 1):
            if isinstance(person, dict) and not str(person.get("profile_url", "")).strip():
                st.warning(f"Post {i}, commenter {j}: synthetic profile URL missing.")

    dataset = JsonDataConnector(source_label).load(payload)
except Exception as exc:
    st.error(f"Dataset validation failed: {exc}")
    st.stop()

if st.button("✦ Run analysis", type="primary", disabled=not phrase.strip()):
    with st.spinner("Comparing profile evidence with target personas…"):
        try:
            result = run_discovery(payload, source_label, phrase.strip())
            st.session_state["schoolintel_result"] = {
                "ranked": result.ranked_commenters, "unranked": result.unranked_commenters, "posts": result.post_rows,
                "source": result.source_label, "notes": raw.get("collection_notes", {}),
                "phrase": phrase.strip(),
            }
            st.session_state["selected_profile"] = result.ranked_commenters[0]["profile_url"] if result.ranked_commenters else ""
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()

if "schoolintel_result" not in st.session_state:
    st.info("Dataset loaded. Enter a phrase and select Run analysis.")
    st.stop()

result = st.session_state["schoolintel_result"]
ranked, unranked, posts = result["ranked"], result.get("unranked", []), result["posts"]
st.markdown("<div class='eyebrow'>RESULTS FROM LOADED DATA</div>", unsafe_allow_html=True)
m1,m2,m3,m4 = st.columns(4)
m1.metric("Supplied posts", len(posts))
m2.metric("Unique profiles", len(ranked))
m3.metric("Persona matches", sum(x.get("profile_type") == "Target prospect" and x["persona"] != "none" for x in ranked))
m4.metric("Average score estimate", f"{sum(x['relevance_score'] for x in ranked)/len(ranked):.1f}/100" if ranked else "N/A")

st.markdown("### Ranked commenters")
table_rows = [{
    "Rank": x["rank"], "Name": x["name"], "Role": x["current_role"],
    "Organisation": x["organisation"], "Profile type": x.get("profile_type", "Unclassified"), "Location": x["location"],
    "Persona match": x["persona"], "Confidence": x["persona_confidence"],
    "Score": x["relevance_score"], "Explanation": x["explanation"],
    "Posts commented on": len(x["commented_on_posts"]), "Profile link": x["profile_url"],
} for x in ranked]
st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True, column_config={
    "Role": st.column_config.TextColumn("Role", width="large"),
    "Organisation": st.column_config.TextColumn("Organisation", width="medium"),
    "Profile link": st.column_config.LinkColumn("Profile link", display_text="Open profile"),
    "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
})
st.caption("Scores map raw persona similarity from 0.10–0.60 to 0–100 for datasets under 30 profiles; min-max scaling is used only at 30+ profiles. A capped activity bonus (up to 10 points) applies only above the 0.22 persona-match threshold. Scores are estimates, not probabilities or verified credentials.")

st.markdown("### Profile detail")
if ranked:
    choices = {f"#{x['rank']} · {x['name'] or 'Name not supplied'} · {x['relevance_score']:.1f}": x["profile_url"] for x in ranked}
    labels = list(choices)
    current = next((k for k,v in choices.items() if v == st.session_state.get("selected_profile")), labels[0])
    selected_label = st.selectbox("Select a profile", labels, index=labels.index(current))
    selected = next(x for x in ranked if x["profile_url"] == choices[selected_label])
    st.session_state["selected_profile"] = selected["profile_url"]
    with st.container(border=True):
        st.subheader(selected["name"] or "Name not supplied")
        st.write(" · ".join(x for x in (selected["current_role"], selected["organisation"], selected["location"]) if x))
        st.caption('Profile type: ' + str(selected.get('profile_type', 'Unclassified')))
        st.markdown(f"<div class='score'>{selected['relevance_score']:.1f} / 100</div><div class='muted'>Relative relevance estimate · not a probability</div>", unsafe_allow_html=True)
        st.write(f"**Persona:** {selected['persona']} · **Confidence:** {selected['persona_confidence']}")
        st.write(selected["explanation"])
        st.write(f"**Commented on:** {len(selected['commented_on_posts'])} supplied post(s)")
        for url in selected["commented_on_posts"]:
            st.markdown(f"- [Open source post]({url})")
        st.markdown(f"[Open LinkedIn profile ↗]({selected['profile_url']})")

st.markdown("### Unranked (missing profile URL)")
if unranked:
    st.dataframe(pd.DataFrame([{
        "Name": x.get("name", ""), "Headline": x.get("headline", ""), "Role": x.get("role", ""),
        "Organisation": x.get("organisation", ""), "Location": x.get("location", ""),
        "Comment": x.get("comment_text", ""), "Reason": "Missing profile URL — not deduplicated or ranked",
    } for x in unranked]), use_container_width=True, hide_index=True)
else:
    st.caption("No commenters with missing profile URLs.")
st.markdown("### Supplied posts")
for i, post in enumerate(posts, 1):
    with st.container(border=True):
        count = post.get("commenter_count", 0)
        st.markdown(f"**{i}. {post.get('author','')}** · {post.get('date','')} · **{count} commenter(s) supplied**")
        st.write(post.get("snippet", ""))
        if post.get("collection_note"):
            st.info(post["collection_note"])
        st.markdown(f"[Open post ↗]({post['post_url']})")

st.markdown("### Export centre")
csv_frame, nested_posts = build_linked_exports(posts, ranked, unranked)
json_payload = build_ranked_json(result["phrase"], result["source"], posts, ranked, result["notes"], unranked)
c1,c2 = st.columns(2)
with c1:
    st.download_button("Download commenter–post CSV", sanitise_csv_dataframe(csv_frame).to_csv(index=False).encode("utf-8-sig"), "schoolintel_commenter_post_pairs.csv", "text/csv", use_container_width=True)
with c2:
    st.download_button("Download nested posts + ranked JSON", json.dumps(json_payload, indent=2, ensure_ascii=False).encode("utf-8"), "schoolintel_results.json", "application/json", use_container_width=True)
st.caption("Missing fields remain blank. Indicators and explanations are based only on supplied text. Comment completeness, identity and credentials are not independently verified.")
