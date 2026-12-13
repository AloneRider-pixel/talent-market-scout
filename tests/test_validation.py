"""Structured output is a contract, not a suggestion.

These tests show the rejection path: a malformed model response raises instead of
being half-accepted, and the graph still finishes with an artefact that says the
model failed.
"""

from __future__ import annotations

import pytest

from scout import nodes
from scout.graph import build_graph
from scout.llm import StructuredOutputError, structured
from scout.models import BriefDraft, HiringRequest, IntakeResult
from scout.state import initial_state


class MalformedModel:
    """Returns a dict that does not match the schema."""

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, messages):
        return {"is_ambiguous": "maybe", "questions": "not a list of strings"}


def test_malformed_structured_output_is_rejected():
    with pytest.raises(StructuredOutputError):
        structured(IntakeResult, "Hiring request: Data Analyst, Bangalore", llm=MalformedModel(), attempts=1)


def test_malformed_brief_falls_back_and_the_run_says_so(monkeypatch):
    from scout.models import AmbiguityCheck, BatchObservation, SearchPlan

    def fake_structured(schema, messages, llm=None, attempts=4):
        if schema is IntakeResult:
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore"),
                check=AmbiguityCheck(is_ambiguous=False, reason="Clear.", questions=[]),
            )
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore, India", rationale="one")
        if schema is BatchObservation:
            return BatchObservation(batch_index=0, observations=[])
        if schema is BriefDraft:
            raise StructuredOutputError("model returned prose instead of the schema")
        raise AssertionError(schema)

    from tests.test_graph import FakeModel, FakeTool, _postings

    monkeypatch.setattr(nodes, "structured", fake_structured)
    monkeypatch.setattr(nodes, "tool_llm", lambda tools, cfg=None: FakeModel())
    monkeypatch.setattr(nodes, "build_search_tool", lambda collector, providers=("workable",): FakeTool(collector, _postings(8)))

    result = build_graph().invoke(initial_state("Data Analyst in Bangalore"), {"configurable": {"thread_id": "v1"}})
    assert result["brief"]["summary"], "a brief is still produced"
    assert any("fallback path" in note for note in result["brief"]["run_notes"])
