"""Pure helper functions for the UI (no Streamlit here, so they are easy to test)."""

from __future__ import annotations

import pandas as pd

import app as core


def guess_column(columns: list[str], keys: list[str]) -> int:
    """Return the index of the first column whose name contains one of the keys."""
    for key in keys:
        for index, column in enumerate(columns):
            if key in column.lower():
                return index
    return 0


def skill_counts(series: pd.Series) -> dict[str, int]:
    """Count how many rows mention each item of a 'Python, SQL' style column."""
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for value in series.dropna():
        for key, name in core.split_items(value).items():
            names.setdefault(key, name)
            counts[key] = counts.get(key, 0) + 1
    return {names[key]: count for key, count in counts.items()}


def skill_gap(cands: pd.DataFrame, jobs: pd.DataFrame, c_skill: str, j_skill: str) -> pd.DataFrame:
    """Per skill: how many candidates have it vs how many jobs require it."""
    have = skill_counts(cands[c_skill])
    need = skill_counts(jobs[j_skill])
    lower_have = {k.casefold(): v for k, v in have.items()}
    lower_need = {k.casefold(): v for k, v in need.items()}
    display = {k.casefold(): k for k in list(have) + list(need)}
    rows = [
        {
            "Skill": display[key],
            "Candidates with skill": lower_have.get(key, 0),
            "Jobs requiring skill": lower_need.get(key, 0),
        }
        for key in display
    ]
    frame = pd.DataFrame(rows)
    return frame.sort_values(
        ["Jobs requiring skill", "Candidates with skill"], ascending=False
    ).reset_index(drop=True)


def compute_matches(cands: pd.DataFrame, jobs: pd.DataFrame, m: dict) -> pd.DataFrame:
    """
    Score every candidate against every job.
    Same rule as the assistant: skills = share of required skills the candidate has,
    experience = candidate years / required years (max 100%), overall = average.
    """
    rows = []
    for _, job in jobs.iterrows():
        required = core.split_items(job[m["j_skill"]])
        for _, cand in cands.iterrows():
            have = core.split_items(cand[m["c_skill"]])
            matched = [name for key, name in required.items() if key in have]
            missing = [name for key, name in required.items() if key not in have]

            parts = []
            skill_score = None
            if required:
                skill_score = len(matched) / len(required) * 100
                parts.append(skill_score)

            exp_score, exp_note = None, ""
            if m.get("c_exp") and m.get("j_exp"):
                result = core.compare_values(cand[m["c_exp"]], job[m["j_exp"]], "numeric_minimum")
                if result is not None:
                    exp_score, exp_note = result
                    parts.append(exp_score)

            rows.append(
                {
                    "Job": job[m["j_title"]],
                    "Candidate": cand[m["c_name"]],
                    "Overall": sum(parts) / len(parts) if parts else 0.0,
                    "Skills": skill_score,
                    "Experience": exp_score,
                    "Matched": ", ".join(matched),
                    "Missing": ", ".join(missing),
                    "Experience note": exp_note,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------
# Turn the agents' plain-text replies into something readable (no code shown)
# --------------------------------------------------

import re


def pretty_label(name: str) -> str:
    """experience_years -> Experience Years ; COUNT(*) -> Total"""
    if re.match(r"(?i)^count\(", name):
        return "Total"
    cleaned = re.sub(r"[_]+", " ", name).strip()
    return cleaned[:1].upper() + cleaned[1:]


def parse_sql_reply(text: str):
    """
    The SQL agent answers 'SQL used:\\n<sql>\\n\\n<table>'.
    Returns (DataFrame or None, message). The SQL itself is dropped.
    """
    body = text
    if body.startswith("SQL used:"):
        parts = body.split("\n\n", 1)
        body = parts[1] if len(parts) > 1 else ""
    body = body.strip()

    if body.startswith("I could not answer"):
        return None, "I couldn't answer that from the data. Try rephrasing the question."
    if not body or body.startswith("No matching records"):
        return None, "No matching records."

    lines = body.splitlines()
    if len(lines) < 3 or not set(lines[1].strip()) <= {"-"}:
        return None, body  # not a table, show as it is

    columns = [c.strip() for c in lines[0].split(" | ")]
    rows = []
    for line in lines[2:]:
        if not line.strip() or line.startswith("Rows:"):
            break
        cells = [c.strip() for c in line.split(" | ")]
        cells += [""] * (len(columns) - len(cells))
        rows.append(cells[: len(columns)])

    frame = pd.DataFrame(rows, columns=columns)
    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().all():
            frame[column] = converted
    return frame, ""


def schema_to_markdown(text: str) -> str:
    """'Table: x (8 rows)\\n  - col: TEXT' -> bold table names with bullet columns."""
    out = []
    for line in text.splitlines():
        if line.startswith("Table:"):
            out += ["", f"**{line[6:].strip()}**", ""]
        elif line.strip().startswith("- "):
            out.append(line.strip())
        elif line.strip():
            out.append(line.strip())
    return "\n".join(out).strip()


def matching_to_markdown(text: str) -> str:
    """Make the matching agent's report readable."""
    out = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or set(line.strip()) == {"="}:
            continue
        if line.startswith("Fields compared"):
            continue
        job = re.match(r"^Job: (.+)$", line)
        rank = re.match(r"^(\d+)\. (.+) - ([\d.]+)%$", line)
        detail = re.match(r"^\s+(\S+): ([\d.]+)% \((.*)\)$", line)
        if job:
            out += ["", f"### {job.group(1)}"]
        elif rank:
            out += ["", f"**{rank.group(1)}. {rank.group(2)}** &nbsp; {float(rank.group(3)):.0f}% match", ""]
        elif detail:
            out.append(f"- {pretty_label(detail.group(1))}: {float(detail.group(2)):.0f}% ({detail.group(3)})")
        else:
            out.append(line.strip())
    return "\n".join(out).strip()


# --------------------------------------------------
# Visual building blocks (HTML that works in both light and dark mode)
# Colours with transparency and "currentColor" follow whichever theme is active.
# --------------------------------------------------

import html as _html

GOOD, MID, LOW = "#12B886", "#F5A524", "#E5484D"
COBALT = "#2D5BFF"


def band_color(pct: float) -> str:
    return GOOD if pct >= 75 else MID if pct >= 50 else LOW


def score_ring(pct: float, size: int = 76) -> str:
    """Circular score gauge as inline SVG."""
    pct = max(0.0, min(100.0, float(pct)))
    radius = 30
    circumference = 2 * 3.14159265 * radius
    filled = circumference * pct / 100
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 72 72" role="img" aria-label="{pct:.0f} percent match">'
        f'<circle cx="36" cy="36" r="{radius}" fill="none" stroke="rgba(128,128,128,.28)" stroke-width="7"/>'
        f'<circle cx="36" cy="36" r="{radius}" fill="none" stroke="{band_color(pct)}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{filled:.1f} {circumference:.1f}" transform="rotate(-90 36 36)"/>'
        f'<text x="36" y="41.5" text-anchor="middle" font-size="16" font-weight="700" fill="currentColor">{pct:.0f}</text>'
        "</svg>"
    )


def chips(items: str, kind: str) -> str:
    names = [n for n in (items or "").split(", ") if n]
    return "".join(f'<span class="chip {kind}">{_html.escape(n)}</span>' for n in names)


def candidate_card(rank: int, row) -> str:
    """One candidate as a card: score ring, name, matched and missing skills."""
    skills = row["Skills"]
    experience = row["Experience"]
    parts = []
    if pd.notna(skills):
        parts.append(f"Skills {skills:.0f}%")
    if pd.notna(experience):
        parts.append(f"Experience {experience:.0f}%")
    sub = "&nbsp;&nbsp;".join(f"<span>{p}</span>" for p in parts)

    blocks = ""
    if row["Matched"]:
        blocks += f'<div><div class="chip-label">Has</div><div class="chips">{chips(row["Matched"], "ok")}</div></div>'
    if row["Missing"]:
        blocks += f'<div><div class="chip-label">Missing</div><div class="chips">{chips(row["Missing"], "miss")}</div></div>'
    note = _html.escape(str(row.get("Experience note", "") or ""))
    if note:
        blocks += f'<div class="cand-sub">Experience: {note}</div>'

    first = " first" if rank == 1 else ""
    tag = '<span class="tag">Best match</span>' if rank == 1 else f'<span class="tag quiet">#{rank}</span>'
    return (
        f'<div class="cand{first}">'
        f'<div class="cand-top">{score_ring(row["Overall"])}'
        f'<div><div class="cand-name">{_html.escape(str(row["Candidate"]))}</div>'
        f'<div class="cand-sub">{sub}</div>{tag}</div></div>'
        f"{blocks}</div>"
    )


def candidate_grid(ranked: pd.DataFrame, limit: int) -> str:
    cards = "".join(candidate_card(i + 1, row) for i, (_, row) in enumerate(ranked.head(limit).iterrows()))
    return f'<div class="cand-grid">{cards}</div>'


def hero(n_candidates: int, n_jobs: int, top_match: float | None) -> str:
    mark = (
        '<svg width="46" height="46" viewBox="0 0 72 72" aria-hidden="true">'
        '<circle cx="36" cy="36" r="30" fill="none" stroke="rgba(128,128,128,.28)" stroke-width="9"/>'
        f'<circle cx="36" cy="36" r="30" fill="none" stroke="{COBALT}" stroke-width="9" stroke-linecap="round" '
        'stroke-dasharray="141 188.5" transform="rotate(-90 36 36)"/></svg>'
    )
    stats = [(str(n_candidates), "candidates"), (str(n_jobs), "open jobs")]
    if top_match is not None:
        stats.append((f"{top_match:.0f}%", "best match found"))
    stat_html = "".join(f'<div class="hero-stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats)
    return (
        '<div class="hero"><div class="hero-title">' + mark +
        '<div><div class="hero-name">Recruitment Assistant</div>'
        '<div class="hero-sub">Ask questions, rank candidates and spot skill gaps.</div></div></div>'
        f'<div class="hero-stats">{stat_html}</div></div>'
    )