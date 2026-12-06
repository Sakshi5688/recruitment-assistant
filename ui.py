"""
ui.py  -  web interface for the recruitment assistant.

Run with:   streamlit run ui.py

Tabs:
  Assistant      chat with the router + SQL / matching / general agents
  Overview       numbers, skill gap chart, experience spread
  Match explorer ranked candidates per job with matched / missing skills
  Data           browse and search the raw tables

Overview, Match explorer and Data work without any AI model.
Only the Assistant tab needs Ollama or an API key.
"""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

import app as core
from langgraph_app import build_graph
from ui_helpers import (
    COBALT,
    MID,
    candidate_grid,
    compute_matches,
    guess_column,
    hero,
    matching_to_markdown,
    parse_sql_reply,
    pretty_label,
    schema_to_markdown,
    skill_gap,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_FILES = [
    BASE_DIR / "sample_data" / "sample_candidates.csv",
    BASE_DIR / "sample_data" / "sample_jobs.csv",
]

ROUTE_LABELS = {
    "sql": "Database search",
    "matching": "Candidate matching",
    "metadata": "Data structure",
    "general": "General answer",
    "out_of_scope": "Outside this assistant's scope",
}
SUGGESTIONS = [
    "How many candidates are there?",
    "Who knows Python?",
    "Top 3 candidates for Python Developer",
    "What columns are in the candidates table?",
]

st.set_page_config(page_title="Recruitment Assistant", page_icon="🧭", layout="wide")


# --------------------------------------------------
# AI MODEL SETTINGS  (hidden: never shown on the page)
# Read from .streamlit/secrets.toml, or from environment variables.
# --------------------------------------------------

def setting(name: str, default: str = "") -> str:
    try:
        return str(st.secrets[name])
    except Exception:
        return os.getenv(name, default)


provider = setting("LLM_PROVIDER", "ollama").lower()
api_key = setting("LLM_API_KEY")
model = setting("LLM_MODEL")
base_url = setting("LLM_BASE_URL")

core.LLM_PROVIDER = provider
core.LLM_API_KEY = api_key
core.LLM_MODEL = model
core.LLM_BASE_URL = base_url
if provider == "ollama":
    core.OLLAMA_MODEL = setting("OLLAMA_MODEL", core.OLLAMA_MODEL)
    core.OLLAMA_URL = setting("OLLAMA_URL", core.OLLAMA_URL)
    model = core.OLLAMA_MODEL
    base_url = core.OLLAMA_URL


def redact(text: str) -> str:
    """Remove key, model name and URL from anything shown on the page."""
    for secret in (api_key, model, base_url):
        if secret:
            text = text.replace(secret, "***")
    return text


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&display=swap');
.block-container { padding-top: 2.4rem; max-width: 1180px; }
footer { visibility: hidden; }
.stAppDeployButton { display: none; }

h1, h2, h3, .hero-name, .cand-name, .side-brand, [data-testid="stMetricValue"] {
  font-family: 'Sora', sans-serif !important;
  letter-spacing: -0.01em;
}
h2, h3 { font-weight: 600 !important; }

/* header */
.hero { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1.4rem;
  padding: 1.3rem 1.6rem; margin-bottom: 1.4rem; border: 1px solid rgba(128,128,128,.28);
  border-radius: 20px; background: rgba(128,128,128,.07); }
.hero-title { display: flex; align-items: center; gap: 1rem; }
.hero-name { font-size: 1.65rem; font-weight: 700; line-height: 1.15; }
.hero-sub { opacity: .7; margin-top: .25rem; }
.hero-stats { display: flex; gap: 2rem; }
.hero-stat b { display: block; font-family: 'Sora', sans-serif; font-size: 1.55rem; line-height: 1.1; }
.hero-stat span { font-size: .82rem; opacity: .65; }
.side-brand { font-size: 1.15rem; font-weight: 700; margin-bottom: .6rem; }

/* tabs */
.stTabs [data-baseweb="tab"] { font-weight: 600; padding: .6rem 1rem; }

/* metric cards */
[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.28); border-radius: 16px;
  padding: 14px 18px; background: rgba(128,128,128,.07); }

/* suggestion chips and buttons */
.stButton > button { border-radius: 999px; padding: .45rem 1rem; font-weight: 500; }

/* candidate cards */
.cand-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; margin: .4rem 0 1.2rem; }
.cand { display: flex; flex-direction: column; gap: 12px; padding: 16px; border-radius: 18px;
  border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07); }
.cand.first { border: 2px solid #2D5BFF; }
.cand-top { display: flex; align-items: center; gap: 14px; }
.cand-name { font-size: 1.02rem; font-weight: 600; line-height: 1.25; }
.cand-sub { font-size: .8rem; opacity: .68; margin-top: 2px; }
.tag { display: inline-block; margin-top: 6px; padding: 2px 10px; border-radius: 999px; font-size: .72rem;
  font-weight: 600; background: #2D5BFF; color: #fff; }
.tag.quiet { background: rgba(128,128,128,.22); color: inherit; }
.chip-label { font-size: .74rem; opacity: .6; margin-bottom: 4px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font-size: .78rem; padding: 3px 10px; border-radius: 999px; border: 1px solid; }
.chip.ok { background: rgba(18,184,134,.16); border-color: rgba(18,184,134,.55); }
.chip.miss { background: rgba(229,72,77,.14); border-color: rgba(229,72,77,.5); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR: data source, AI model, matching columns
# --------------------------------------------------

with st.sidebar:
    st.markdown('<div class="side-brand">Recruitment Assistant</div>', unsafe_allow_html=True)

    st.subheader("Data")
    source = st.radio(
        "Data source",
        ["Sample data", "Upload CSV files"],
        label_visibility="collapsed",
    )
    uploads = []
    if source == "Upload CSV files":
        uploads = st.file_uploader(
            "Candidates CSV and jobs CSV",
            type="csv",
            accept_multiple_files=True,
            help="Select both files at once. The file name becomes the table name.",
        )

    st.subheader("Matching")
    top_n = st.slider("Candidates shown per job", 1, 10, 5)


# --------------------------------------------------
# LOAD DATA  (runs again only when the files change)
# --------------------------------------------------

def read_tables(structure: dict) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(core.DATABASE_PATH) as conn:
        return {
            name: pd.read_sql_query(f"SELECT * FROM {core.quote(name)}", conn)
            for name in structure
        }


if source == "Upload CSV files" and len(uploads) < 2:
    st.title("Recruitment Assistant")
    st.info("Upload two CSV files in the sidebar: one with candidates and one with jobs.")
    st.stop()

signature = ("sample",) if source == "Sample data" else tuple((f.name, f.size) for f in uploads)

if st.session_state.get("signature") != signature:
    try:
        if source == "Sample data":
            paths = SAMPLE_FILES
        else:
            upload_dir = core.DATA_DIR / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            paths = []
            for file in uploads:
                target = upload_dir / Path(file.name).name
                target.write_bytes(file.getvalue())
                paths.append(target)
        structure = core.prepare_data(paths)
        tables = read_tables(structure)
    except Exception as error:
        st.error(f"The CSV files could not be loaded: {error}")
        st.stop()

    st.session_state.update(
        signature=signature,
        structure=structure,
        tables=tables,
        messages=[],
        thread_id=uuid.uuid4().hex,
        graph_key=None,
    )

structure = st.session_state.structure
tables: dict[str, pd.DataFrame] = st.session_state.tables

graph_key = (signature, top_n)
if st.session_state.graph_key != graph_key:
    st.session_state.graph = build_graph(structure, top_n)
    st.session_state.graph_key = graph_key
    st.session_state.thread_id = uuid.uuid4().hex


# --------------------------------------------------
# SIDEBAR (continued): which columns mean what
# --------------------------------------------------

table_names = list(tables)

with st.sidebar:
    with st.expander("Which columns to compare", expanded=False):
        c_table = st.selectbox("Candidates table", table_names, index=guess_column(table_names, ["cand", "applicant", "resume"]))
        j_table = st.selectbox("Jobs table", table_names, index=guess_column(table_names, ["job", "position", "role", "opening"]))
        c_cols = list(tables[c_table].columns)
        j_cols = list(tables[j_table].columns)
        c_name = st.selectbox("Candidate name", c_cols, index=guess_column(c_cols, ["name"]))
        c_skill = st.selectbox("Candidate skills", c_cols, index=guess_column(c_cols, ["skill"]))
        c_exp = st.selectbox("Candidate experience (years)", ["(none)"] + c_cols, index=1 + guess_column(c_cols, ["exp"]))
        j_title = st.selectbox("Job title", j_cols, index=guess_column(j_cols, ["title", "role", "position", "job"]))
        j_skill = st.selectbox("Required skills", j_cols, index=guess_column(j_cols, ["skill", "require"]))
        j_exp = st.selectbox("Minimum experience", ["(none)"] + j_cols, index=1 + guess_column(j_cols, ["min", "exp"]))

with st.sidebar:
    st.caption("Light or dark mode: open the ⋮ menu (top right), then Settings.")

mapping = {
    "c_name": c_name,
    "c_skill": c_skill,
    "c_exp": None if c_exp == "(none)" else c_exp,
    "j_title": j_title,
    "j_skill": j_skill,
    "j_exp": None if j_exp == "(none)" else j_exp,
}
cands = tables[c_table]
jobs = tables[j_table]


# --------------------------------------------------
# PAGE
# --------------------------------------------------

matches = compute_matches(cands, jobs, mapping)
top_match = float(matches["Overall"].max()) if len(matches) else None
st.markdown(hero(len(cands), len(jobs), top_match), unsafe_allow_html=True)

tab_chat, tab_overview, tab_match, tab_data = st.tabs(
    ["Assistant", "Overview", "Match explorer", "Data"]
)


# ---------- Assistant ----------

def show_message(message: dict) -> None:
    avatar = ":material/person:" if message["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant":
            label = ROUTE_LABELS.get(message.get("route", ""), "")
            if label:
                st.caption(f"{label}, {message.get('seconds', 0):.1f} s")
            route = message.get("route")
            if route == "sql":
                frame, note = parse_sql_reply(message["content"])
                if frame is None:
                    st.markdown(note)
                elif frame.shape == (1, 1):
                    st.metric(pretty_label(frame.columns[0]), frame.iat[0, 0])
                else:
                    frame = frame.rename(columns=pretty_label)
                    st.dataframe(frame, hide_index=True, width="stretch")
                    st.caption(f"{len(frame)} rows")
            elif route == "matching":
                st.markdown(matching_to_markdown(message["content"]))
            elif route == "metadata":
                st.markdown(schema_to_markdown(message["content"]))
            else:
                st.markdown(message["content"])
        else:
            st.markdown(message["content"])


with tab_chat:
    if provider != "ollama" and not api_key:
        st.warning("The AI model is not set up yet, so the assistant cannot answer. The other tabs still work.")

    for message in st.session_state.messages:
        show_message(message)

    clicked = None
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.markdown("Hi! I can search your candidates, rank them for a job and explain the data. Pick a question below or type your own.")
        columns = st.columns(len(SUGGESTIONS))
        for column, text in zip(columns, SUGGESTIONS):
            if column.button(text, width="stretch"):
                clicked = text

    typed = st.chat_input("Ask about candidates or jobs")
    question = typed or clicked

    if st.session_state.messages and st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.thread_id = uuid.uuid4().hex
        st.rerun()

    if question:
        user_message = {"role": "user", "content": question}
        st.session_state.messages.append(user_message)
        show_message(user_message)

        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        started = time.time()
        with st.spinner("Working on it"):
            try:
                result = st.session_state.graph.invoke({"question": question}, config=config)
                reply = {
                    "role": "assistant",
                    "content": redact(result.get("response", "Done.")),
                    "route": result.get("route", ""),
                    "seconds": time.time() - started,
                }
            except Exception as error:
                reply = {
                    "role": "assistant",
                    "content": redact(f"The request failed: {error}"),
                    "route": "",
                    "seconds": time.time() - started,
                }
        st.session_state.messages.append(reply)
        show_message(reply)


# ---------- Overview ----------

with tab_overview:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Candidates", len(cands))
    metric_cols[1].metric("Open jobs", len(jobs))
    if mapping["c_exp"]:
        years = pd.to_numeric(cands[mapping["c_exp"]], errors="coerce")
        metric_cols[2].metric("Average experience", f"{years.mean():.1f} years")
    qualified = matches[matches["Overall"] >= 70]["Candidate"].nunique()
    metric_cols[3].metric("Candidates above 70% for any job", qualified)

    st.subheader("Skills: supply and demand")
    gap = skill_gap(cands, jobs, mapping["c_skill"], mapping["j_skill"])
    st.bar_chart(gap.head(12).set_index("Skill"), color=[COBALT, MID])
    uncovered = gap[(gap["Jobs requiring skill"] > 0) & (gap["Candidates with skill"] == 0)]["Skill"].tolist()
    if uncovered:
        st.warning("No candidate has: " + ", ".join(uncovered))
    else:
        st.success("Every skill that a job requires is held by at least one candidate.")

    left, right = st.columns(2)
    with left:
        st.subheader("Best match for each job")
        best = (
            matches.sort_values("Overall", ascending=False)
            .groupby("Job", sort=False)
            .head(1)[["Job", "Candidate", "Overall"]]
            .reset_index(drop=True)
        )
        st.dataframe(
            best,
            hide_index=True,
            width="stretch",
            column_config={
                "Overall": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%.0f%%")
            },
        )
    with right:
        if mapping["c_exp"]:
            st.subheader("Experience spread")
            spread = years.dropna().astype(int).value_counts().sort_index()
            spread.index = spread.index.astype(str) + " yrs"
            st.bar_chart(spread)


# ---------- Match explorer ----------

with tab_match:
    job_choice = st.selectbox("Job", jobs[mapping["j_title"]].tolist())
    min_score = st.slider("Minimum match", 0, 100, 0, step=5, format="%d%%")

    ranked = (
        matches[(matches["Job"] == job_choice) & (matches["Overall"] >= min_score)]
        .sort_values("Overall", ascending=False)
        .reset_index(drop=True)
    )

    if ranked.empty:
        st.info("No candidate reaches this match level. Lower the minimum to see more.")
    else:
        st.markdown(candidate_grid(ranked, top_n), unsafe_allow_html=True)

        with st.expander("Full ranking table"):
            table = ranked[["Candidate", "Overall", "Skills", "Experience", "Missing"]]
            percent = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.0f%%")
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Overall": percent("Overall"),
                    "Skills": percent("Skills"),
                    "Experience": percent("Experience"),
                },
            )

        st.download_button(
            "Download this ranking (CSV)",
            ranked.to_csv(index=False).encode("utf-8"),
            file_name=f"ranking_{job_choice}.csv".replace(" ", "_"),
            mime="text/csv",
        )

    with st.expander("All candidates against all jobs"):
        matrix = matches.pivot(index="Candidate", columns="Job", values="Overall")
        st.dataframe(
            matrix,
            width="stretch",
            column_config={
                job: st.column_config.ProgressColumn(job, min_value=0, max_value=100, format="%.0f%%")
                for job in matrix.columns
            },
        )


# ---------- Data ----------

with tab_data:
    search = st.text_input("Search all tables", placeholder="For example: Python or MCA")
    for name, frame in tables.items():
        view = frame
        if search:
            hit = frame.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)
            view = frame[hit]
        st.subheader(f"{name} ({len(view)} of {len(frame)} rows)")
        st.dataframe(view, hide_index=True, width="stretch")