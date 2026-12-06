"""
langgraph_app.py  -  chat interface + router for the recruitment system.

Flow:   question -> ROUTER -> one agent -> SAVE HISTORY -> answer

Agents:
  metadata : explains the database structure
  sql      : searches / counts the real records
  matching : ranks candidates against jobs
  general  : greetings and how this assistant works
  out_of_scope : anything not about the uploaded data (politely refused)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app import (
    MatchingAgent,
    SQLAgent,
    call_ollama,
    prepare_data,
    structure_to_text,
)

ROUTES = ("metadata", "sql", "matching", "general", "out_of_scope")

# Plain-language description of this app, so the general agent can
# explain it correctly without inventing anything.
APP_DESCRIPTION = """
This is a recruitment assistant for HR.
- HR uploads a candidate CSV and a job description CSV.
- The files are stored in a local SQLite database.
- The AI model only sees the table and column names, never the records.
- The SQL agent answers questions about the records.
- The matching agent compares each candidate with each job:
  text columns (like skills) are scored by the share of required items
  the candidate has; number columns (like years of experience) are
  scored against the job's minimum. The final score is the average.
- HR can say things like "top 3 candidates for <job title>" or
  "candidates above 70%".
"""


# --------------------------------------------------
# CHAT STATE  (kept between questions by LangGraph)
# --------------------------------------------------

class ChatState(TypedDict, total=False):
    question: str
    route: str
    response: str
    history: list[str]


# --------------------------------------------------
# ROUTER  (LLM picks an agent; it only sees the schema)
# --------------------------------------------------

def choose_route(question: str, history: list[str]) -> str:

    # Rule 1: "top 3" or "70%" is always a ranking request.
    if re.search(r"\btop\s+\d+\b|\d+(?:\.\d+)?\s*%", question, re.I):
        return "matching"

    # Rule 2: otherwise let the LLM decide (examples help small models a lot).
    prompt = f"""
You route questions for a recruitment database assistant.
Choose ONE route.

metadata - ONLY about the database layout itself: which tables or columns exist.
sql      - about the records: find, filter, list, count, average or sort
           candidates or jobs by any value (skill, degree, experience, name).
matching - rank or compare candidates against JOBS: best fit, shortlist,
           who suits a job, match candidates with jobs.
general  - greetings, or how this assistant and its matching work.
out_of_scope - anything unrelated to the uploaded data, recruitment or this
           assistant: trivia, news, weather, jokes, coding help.

Rules:
- Filtering candidates by skills, degree or experience is sql,
  even with several conditions.
- A question about people or their values is never metadata.
- matching must compare candidates WITH jobs.

Examples:
Question: What tables do you have?
Route: metadata
Question: Show the columns of each table
Route: metadata
Question: How many candidates are there?
Route: sql
Question: List people with a given qualification
Route: sql
Question: Show everyone who has skill A and skill B
Route: sql
Question: Which job needs the most experience?
Route: sql
Question: Match candidates with jobs
Route: matching
Question: Who is the best fit for the first job?
Route: matching
Question: Shortlist people for every role
Route: matching
Question: Explain how matching works
Route: general
Question: Hello
Route: general
Question: Who won the match yesterday?
Route: out_of_scope
Question: Tell me a joke
Route: out_of_scope

Recent conversation (for follow-up questions):
{chr(10).join(history[-4:])}

Question: {question}
Route:"""

    try:
        answer = call_ollama(prompt).lower()
        found = re.search(r"\b(metadata|sql|matching|general|out_of_scope)\b", answer)
        if found:
            return found.group(1)
        print(f"Unrecognized router answer: {answer!r}")
    except Exception as error:
        print(f"Router error: {error}")

    # Safe default: never run a database action by accident.
    return "general"


# --------------------------------------------------
# BUILD THE GRAPH
# --------------------------------------------------

def build_graph(structure: dict, top_n: int):

    schema = structure_to_text(structure)
    sql_agent = SQLAgent(schema)
    matching_agent = MatchingAgent(schema, structure)

    def router(state: ChatState):
        route = choose_route(state["question"], state.get("history", []))
        print(f"\n[Agent: {route.upper()}]")
        return {"route": route}

    def metadata_node(state: ChatState):
        return {"response": schema}

    def sql_node(state: ChatState):
        return {"response": sql_agent.ask(state["question"], state.get("history", []))}

    def matching_node(state: ChatState):
        return {"response": matching_agent.match(state["question"], top_n)}

    table_names = ", ".join(structure)
    scope_message = (
        "I can only help with your uploaded recruitment data "
        f"(tables: {table_names}). You can ask me to find or count records, "
        "show the data structure, or match candidates with jobs."
    )

    def out_of_scope_node(state: ChatState):
        return {"response": scope_message}

    def general_node(state: ChatState):
        prompt = f"""
You are a helpful assistant for a recruitment system.

About the system:
{APP_DESCRIPTION}

Do not invent candidate or job records.
Do not claim to have searched the database.
Answer only greetings and questions about this assistant or recruitment
matching. For anything else reply with exactly: OUT_OF_SCOPE

Recent conversation:
{chr(10).join(state.get("history", [])[-6:])}

User question:
{state["question"]}

Give a clear, short answer.
"""
        try:
            answer = call_ollama(prompt)
            if answer.strip().upper().startswith("OUT_OF_SCOPE"):
                return {"response": scope_message}
            return {"response": answer}
        except Exception as error:
            return {"response": f"Could not generate a response: {error}"}

    def save_history(state: ChatState):
        # Keep history short: long tables would flood the next prompt.
        history = list(state.get("history", []))
        history.append("User: " + state["question"])
        history.append("Assistant: " + state.get("response", "")[:300])
        return {"history": history[-12:]}

    graph = StateGraph(ChatState)
    graph.add_node("router", router)
    graph.add_node("metadata", metadata_node)
    graph.add_node("sql", sql_node)
    graph.add_node("matching", matching_node)
    graph.add_node("general", general_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("save", save_history)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", lambda state: state["route"], {r: r for r in ROUTES}
    )
    for route in ROUTES:
        graph.add_edge(route, "save")
    graph.add_edge("save", END)

    return graph.compile(checkpointer=MemorySaver())


# --------------------------------------------------
# CHAT LOOP
# --------------------------------------------------

def run_chat(graph):

    config = {"configurable": {"thread_id": "recruitment-chat"}}

    print("\n" + "=" * 60)
    print("RECRUITMENT ASSISTANT")
    print("=" * 60)
    print("Ask about the data, or say e.g. 'top 3 candidates for <job title>'.")
    print("Type 'exit' to stop.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nChat ended.")
            break

        if question.casefold() in {"exit", "quit", "bye", "stop"}:
            print("\nChat ended.")
            break
        if not question:
            continue

        try:
            result = graph.invoke({"question": question}, config=config)
            print("\nAssistant:\n" + result.get("response", "Done."))
        except KeyboardInterrupt:
            print("\nChat interrupted.")
            break
        except Exception as error:
            print(f"\nCould not process the request: {error}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(description="Recruitment Multi-Agent System")
    parser.add_argument(
        "--csv", nargs="+", type=Path, required=True,
        help="Candidate CSV and job CSV (existing tables are replaced).",
    )
    parser.add_argument(
        "--top-n", type=int, default=5,
        help="Default number of candidates shown per job.",
    )
    args = parser.parse_args()

    if args.top_n < 1:
        parser.error("--top-n must be at least 1.")

    try:
        structure = prepare_data(args.csv)
    except Exception as error:
        print(f"\nData setup failed: {error}")
        return

    print("\nDATABASE STRUCTURE (this is all the AI model sees)")
    print(structure_to_text(structure))

    run_chat(build_graph(structure, args.top_n))


if __name__ == "__main__":
    main()