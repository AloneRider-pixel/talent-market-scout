"""What happens when the jobs API fails or comes back empty.

The agent degrades: it records the failure in the run notes, keeps going through
the widening budget, and writes a brief that says there was no data instead of
pretending the market is empty or quietly showing fewer postings.
"""

from __future__ import annotations

from scout import jobs_api, nodes
from scout.graph import build_graph
from scout.models import AmbiguityCheck, BatchObservation, BriefDraft, HiringRequest, IntakeResult, SearchPlan
from scout.state import initial_state

from tests.test_graph import FakeModel


def _canned_structured(schema, messages, llm=None, attempts=4):
    if schema is IntakeResult:
        return IntakeResult(
            request=HiringRequest(role="Data Analyst", location="Bangalore"),
            check=AmbiguityCheck(is_ambiguous=False, reason="Clear.", questions=[]),
        )
    if schema is SearchPlan:
        return SearchPlan(title_variants=["Data Analyst"], location="Bangalore, India", target_postings=20, min_postings=12, rationale="one")
    if schema is BatchObservation:
        return BatchObservation(batch_index=0, observations=[])
    if schema is BriefDraft:
        return BriefDraft(summary="No postings were returned.", insight_notes={}, recommended_title="Data Analyst", top_skills=[], outlook_reason="No data.")
    raise AssertionError(schema)


def _run(monkeypatch, http_stub, thread: str):
    monkeypatch.setattr(jobs_api, "_http_json", http_stub)
    monkeypatch.setattr(nodes, "structured", _canned_structured)
    monkeypatch.setattr(nodes, "tool_llm", lambda tools, cfg=None: FakeModel())
    return build_graph().invoke(initial_state("Data Analyst in Bangalore"), {"configurable": {"thread_id": thread}})


def _raise_503(*args, **kwargs):
    raise jobs_api.ProviderError("HTTP 503 from jobs.workable.com")


def test_provider_error_is_recorded_and_the_run_completes(monkeypatch):
    result = _run(monkeypatch, _raise_503, "f1")
    notes = result["brief"]["run_notes"]
    assert result["brief"]["stats"]["n_postings"] == 0
    assert any("Provider problems" in note and "503" in note for note in notes)
    assert result["broaden_rounds"] == 2, "it still spends the widening budget before giving up"


def test_tool_splits_or_joined_titles_into_separate_searches(monkeypatch):
    calls = []

    def fake_search(role, location, limit, providers):
        calls.append(role)
        return [], [{"provider": "workable", "query": role, "location": location, "returned": 0}], []

    monkeypatch.setattr(jobs_api, "search", fake_search)
    tool = jobs_api.build_search_tool([], ("workable",))
    tool.invoke({"role": "Data Analyst OR Business Intelligence Analyst", "location": "Hyderabad, India", "limit": 10})
    assert calls == ["Data Analyst", "Business Intelligence Analyst"]


def test_empty_results_produce_an_honest_brief(monkeypatch):
    result = _run(monkeypatch, lambda *a, **k: {"jobs": []}, "f2")
    assert result["brief"]["stats"]["n_postings"] == 0
    assert any("No relevant postings" in insight["statement"] for insight in result["brief"]["insights"])
    assert result["brief"]["outlook"] in {"Favourable", "Competitive", "Hard to fill"}
    assert not result["brief"]["search"]["provider_errors"], "an empty list is not an error"
