"""Streamlit front end.

Run with:  streamlit run app.py

The UI exists to show the two pauses. Everything it does is what the CLI does:
invoke the graph, show the interrupt, resume with Command(resume=...).
"""

from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.config import settings
from scout.graph import build_graph
from scout.state import initial_state

st.set_page_config(page_title="Talent Market Scout", page_icon="S", layout="wide")


def _new_run(request: str, review_plan: bool) -> None:
    cfg = settings()
    cfg.review_plan = review_plan
    st.session_state.cfg = cfg
    st.session_state.graph = build_graph(cfg)
    st.session_state.thread = {"configurable": {"thread_id": f"ui-{uuid.uuid4().hex[:8]}"}}
    with st.spinner("Reading the request..."):
        st.session_state.result = st.session_state.graph.invoke(
            initial_state(request, cfg.user_id), st.session_state.thread
        )


def _resume(reply) -> None:
    with st.spinner("Continuing..."):
        st.session_state.result = st.session_state.graph.invoke(Command(resume=reply), st.session_state.thread)


def _pending_interrupt():
    result = st.session_state.get("result") or {}
    interrupts = result.get("__interrupt__") or []
    return interrupts[0].value if interrupts else None


st.title("Talent Market Scout")
st.caption("A hiring request in, an evidence-backed market brief out.")

with st.sidebar:
    st.subheader("Run settings")
    review_plan = st.toggle("Review the search plan before fetching", value=False)
    st.caption(f"Model: {settings().provider} / {settings().model}")
    if st.button("Start over"):
        for key in ("result", "graph", "thread", "cfg"):
            st.session_state.pop(key, None)
        st.rerun()

request = st.text_input(
    "Hiring request",
    placeholder="Data Analyst in Bangalore, India",
    help="Give a role and a location. Try 'Engineer, Texas' to see the clarifying pause.",
)

if st.button("Run the agent", type="primary") and request.strip():
    _new_run(request.strip(), review_plan)

pending = _pending_interrupt()
if pending and pending.get("type") == "clarify":
    st.info(pending.get("why") or "The request needs a little more detail.")
    with st.form("clarify"):
        answers = []
        for index, question in enumerate(pending.get("questions", [])):
            answer = st.text_input(question, key=f"q{index}")
            answers.append({"question": question, "answer": answer})
        if st.form_submit_button("Send answers"):
            _resume([a for a in answers if a["answer"].strip()])
            st.rerun()

elif pending and pending.get("type") == "plan_review":
    st.write("**Search plan before fetching**")
    st.json(pending.get("plan"))
    col_a, col_b = st.columns(2)
    if col_a.button("Approve and fetch", type="primary"):
        _resume({"approved": True})
        st.rerun()
    if col_b.button("Cancel this run"):
        _resume({"approved": False})
        st.rerun()

result = st.session_state.get("result") or {}
brief = result.get("brief")
if brief and not _pending_interrupt():
    st.subheader(f"{brief['request']['role']} in {brief['request']['location']}")
    st.write(brief["summary"])
    col1, col2, col3 = st.columns(3)
    col1.metric("Postings analysed", brief["stats"]["n_postings"])
    col2.metric("Pay disclosed", f"{brief['stats']['salary']['disclosed']}")
    col3.metric("Outlook", brief["outlook"])
    st.markdown(result.get("brief_md", ""))
    st.download_button("Download brief JSON", json.dumps(brief, indent=2), file_name="brief.json")
    with st.expander("Run notes and tool calls"):
        st.write(brief.get("run_notes", []))
        st.json(brief.get("search", {}).get("queries", []))
