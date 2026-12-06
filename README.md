# Recruitment Assistant

An AI-powered assistant for HR teams. Upload a **candidates CSV** and a **jobs CSV**, then ask questions in plain English, rank candidates against jobs, and explore skill gaps through a web interface or the terminal.

Built with **Streamlit**, **LangGraph**, **SQLite** and a pluggable LLM (Ollama, Groq, OpenAI or Anthropic).

---

## Features

- **Chat with your data**: ask things like *"How many candidates know Python?"* and get a table back.
- **Candidate matching**: *"Top 3 candidates for Python Developer"* or *"candidates above 70%"*. Scores are computed locally, not by the LLM.
- **Any CSV, any columns**: each file becomes its own SQLite table, and column types are detected automatically.
- **Dashboard**: overview metrics, skill supply vs. demand chart, ranked candidate cards and a raw data browser.
- **Multiple LLM providers**: Ollama (local), Groq, OpenAI-compatible services and Anthropic.
- **Read-only SQL safety**: generated queries run on a read-only connection and only `SELECT` is allowed.

---

## How it works

```
question -> ROUTER -> one agent -> save history -> answer
```

| Agent | What it does |
|---|---|
| **metadata** | Explains the database structure (tables and columns) |
| **sql** | Turns a question into a safe `SELECT` query and runs it |
| **matching** | Ranks candidates against jobs |
| **general** | Greetings and questions about how the assistant works |
| **out_of_scope** | Politely refuses anything unrelated to the uploaded data |

**Routing:** questions with `top N` or a percentage (e.g. `70%`) go straight to matching. Everything else is classified by the LLM. If routing fails, the assistant falls back to `general`, so a database action never runs by accident.

**Matching score:** every candidate is compared with every job, field by field:
- **Text columns** (e.g. skills): share of the job's required items the candidate has.
- **Number columns** (e.g. years of experience): candidate value divided by the job's minimum, capped at 100%.
- **Overall score**: the average of the field scores.

The LLM only helps discover which tables and columns to compare. The scoring runs locally in Python, and the model sees only table and column names.

---

## Web interface

| Tab | What it shows |
|---|---|
| **Assistant** | Chat with the router and agents |
| **Overview** | Totals, skill supply vs. demand, best match per job, experience spread |
| **Match explorer** | Ranked candidate cards per job with matched and missing skills, plus CSV download |
| **Data** | Browse and search the raw tables |

Overview, Match explorer and Data work without any AI model.

---

## Example questions

- `How many candidates are there?`
- `Who knows Python and SQL?`
- `Which job needs the most experience?`
- `Top 3 candidates for Python Developer`
- `Show candidates above 70%`
- `What columns are in the candidates table?`
- `How does matching work?`

---

## Project structure

```
recruitment/
├── app.py              # Core logic: LLM calls, CSV import, SQL agent, matching agent
├── langgraph_app.py    # LangGraph router and terminal chat
├── ui.py               # Streamlit web interface
├── ui_helpers.py       # UI helpers (scoring tables, cards, formatting)
├── requirements.txt
├── sample_data/
│   ├── sample_candidates.csv
│   └── sample_jobs.csv
└── data/               # Generated at runtime (SQLite database, schema, uploads)
```

---

## Run

```bash
pip install -r requirements.txt
streamlit run ui.py
```

---

## Tech stack

Python · Streamlit · LangGraph · SQLite · pandas · Ollama / Groq / OpenAI / Anthropic
