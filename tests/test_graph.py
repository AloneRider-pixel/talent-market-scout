"""Graph tests that need no model and no network.

The model is replaced by a fake that returns canned Pydantic objects, and the
jobs tool by a fake that returns fixed postings. That is enough to exercise the
two routing decisions, both pauses, and the widening budget.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import nodes
from scout.graph import build_graph
from scout.models import AmbiguityCheck, BatchObservation, BriefDraft, HiringRequest, IntakeResult, SearchPlan
from scout.normalize import parse_salary
from scout.models import Posting
from scout.state import initial_state


class FakeModel:
    """Answers the tool-calling loop with one tool call, then stops."""

    def __init__(self, calls: int = 1):
        self.calls = calls
        self.seen = 0

    def invoke(self, messages):
        self.seen += 1
        if self.seen <= self.calls:
            return AIMessage(
                content="",
                tool_calls=[{"name": "search_jobs", "args": {"role": "Data Analyst", "location": "Austin", "limit": 20}, "id": f"c{self.seen}"}],
            )
        return AIMessage(content="done")


class FakeTool:
    def __init__(self, collector, postings):
        self.collector = collector
        self.postings = postings

    def invoke(self, args):
        self.collector.extend(self.postings)
        return json.dumps({"returned": len(self.postings), "providers": [{"provider": "fake", "query": "x", "location": "y", "returned": len(self.postings)}], "errors": [], "sample": []})


def _postings(n: int, title="Data Analyst", city="Bengaluru"):
    return [
        Posting(
            provider="fake", provider_id=str(i), title=title, company=f"Co{i}", city=city,
            location_raw=city, country="India", posted_at=None, salary=parse_salary("12-18 LPA") if i % 3 == 0 else None,
        )
        for i in range(n)
    ]


@pytest.fixture
def patched(monkeypatch):
    def fake_structured(schema, messages, llm=None, attempts=4):
        if schema is IntakeResult:
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore"),
                check=AmbiguityCheck(is_ambiguous=False, reason="Clear title and city.", questions=[]),
            )
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore, India", target_postings=20, min_postings=5, rationale="one variant")
        if schema is HiringRequest:
            return HiringRequest(role="Software Engineer", location="Austin, Texas", seniority="mid")
        if schema is BatchObservation:
            return BatchObservation(batch_index=0, observations=["Most postings ask for SQL."])
        if schema is BriefDraft:
            return BriefDraft(summary="12 postings in Bangalore.", insight_notes={}, recommended_title="Data Analyst", top_skills=["SQL"], outlook_reason="Volume is moderate.")
        raise AssertionError(f"unexpected schema {schema}")

    monkeypatch.setattr(nodes, "structured", fake_structured)
    monkeypatch.setattr(nodes, "tool_llm", lambda tools, cfg=None: FakeModel())
    monkeypatch.setattr(
        nodes, "build_search_tool", lambda collector, providers=("workable",): FakeTool(collector, _postings(8))
    )


def test_clear_request_runs_end_to_end(patched):
    graph = build_graph()
    result = graph.invoke(initial_state("Data Analyst in Bangalore"), {"configurable": {"thread_id": "t1"}})
    assert result["brief"]["request"]["role"] == "Data Analyst"
    assert result["brief"]["stats"]["n_postings"] == 8
    assert result["broaden_rounds"] == 0


def test_ambiguous_request_pauses_then_resumes(patched, monkeypatch):
    def ambiguous_structured(schema, messages, llm=None, attempts=4):
        if schema is IntakeResult:
            return IntakeResult(
                request=HiringRequest(role="Engineer", location="Texas"),
                check=AmbiguityCheck(is_ambiguous=True, reason="Which engineering?", questions=["Which kind of engineer?", "Which city in Texas?"]),
            )
        return patched_original(schema, messages, llm, attempts)

    patched_original = nodes.structured
    monkeypatch.setattr(nodes, "structured", ambiguous_structured)

    graph = build_graph()
    config = {"configurable": {"thread_id": "t2"}}
    first = graph.invoke(initial_state("Engineer, Texas"), config)
    assert first["__interrupt__"], "the graph should pause for clarifying questions"
    assert first["__interrupt__"][0].value["type"] == "clarify"

    answers = [{"question": "Which kind of engineer?", "answer": "Software engineer"}, {"question": "Which city in Texas?", "answer": "Austin"}]
    second = graph.invoke(Command(resume=answers), config)
    assert second["answers"][0]["answer"] == "Software engineer"
    assert second["brief"]["request"]["role"] == "Software Engineer"  # the fake merge applied the answers


def test_widening_stops_at_two_attempts(patched, monkeypatch):
    monkeypatch.setattr(nodes, "build_search_tool", lambda collector, providers=("workable",): FakeTool(collector, _postings(1)))
    graph = build_graph()
    result = graph.invoke(initial_state("Data Analyst in Bangalore"), {"configurable": {"thread_id": "t3"}})
    assert result["broaden_rounds"] == 2
    log = result["broaden_log"]
    assert len(log) == 2, "two widening attempts are recorded, not just counted"
    assert log[0]["to"] != log[0]["from"]
    assert log[1]["to"]["location"] != log[0]["to"]["location"], "the second attempt drops the city"
    assert len(result["brief"]["search"]["broaden_log"]) == 2
    assert result["brief"]["stats"]["n_postings"] == 1


def test_plan_review_pause_when_enabled(patched):
    from scout.config import Settings

    cfg = Settings()
    cfg.review_plan = True
    graph = build_graph(cfg)
    config = {"configurable": {"thread_id": "t4"}}
    first = graph.invoke(initial_state("Data Analyst in Bangalore"), config)
    assert first["__interrupt__"][0].value["type"] == "plan_review"
    second = graph.invoke(Command(resume={"approved": True}), config)
    assert second["plan_approved"] is True
    assert "brief" in second


def test_clarified_city_is_preserved_by_both_widenings(patched):
    state = {"location_locked": True, "plan": SearchPlan(
        title_variants=["Software Engineer"], location="Austin, Texas", rationale="Test"
    ).model_dump(), "postings": []}
    first = nodes.broaden(state)
    second = nodes.broaden({**state, **first})
    assert [p["plan"]["location"] for p in (first, second)] == ["Austin, Texas"] * 2
    assert [p["plan"]["date_window_days"] for p in (first, second)] == [90, 135]
    assert all(p["plan"]["title_variants"] == ["Software Engineer"] for p in (first, second))


@pytest.mark.parametrize("rate_limits, expected_invokes, selected_by_model", [(1, 2, True), (3, 3, False)])
def test_tool_selection_retries_before_using_planned_queries(monkeypatch, rate_limits, expected_invokes, selected_by_model):
    from scout.config import Settings
    from scout import llm

    waits, queries = [], []
    class RateLimitError(Exception):
        pass

    class LimitedModel:
        seen = 0

        def invoke(self, messages):
            self.seen += 1
            if self.seen <= rate_limits:
                raise RateLimitError("429: try again in 500ms")
            return FakeModel().invoke(messages)

    model = LimitedModel()
    class Tool:
        def invoke(self, args):
            queries.append(args["location"])
            return '{"providers": [], "errors": []}'

    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(nodes, "tool_llm", lambda *a: model)
    monkeypatch.setattr(nodes, "build_search_tool", lambda *a: Tool())
    request = HiringRequest(role="Data Analyst", location="Bengaluru")
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bengaluru", rationale="Test")
    result = nodes.fetch({"request": request.model_dump(), "plan": plan.model_dump()}, Settings(max_tool_rounds=1))
    assert model.seen == expected_invokes
    assert waits == [1.0] * (expected_invokes - 1)
    assert queries == ["Austin" if selected_by_model else "Bengaluru"]
    assert any("Model selected" in n for n in result["run_notes"]) is selected_by_model
    assert any("planned-query fallback" in n for n in result["run_notes"]) is not selected_by_model
