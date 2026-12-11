"""The LangGraph graph.

    intake ──(clear?)──> plan ──(review?)──> fetch ──(thin?)──> broaden ─┐
       │                    ^                     │                      │
       └──(ambiguous?)──> clarify ┘               │<─────────────────────┘
                                                  │
                                            (enough postings)
                                                  v
                            analyze_stats ──Send x N──> analyze_batch ──> build_brief ──> remember

Two pauses: `clarify` (always when the request is ambiguous) and `review_plan`
(only when SCOUT_REVIEW_PLAN=true). Two routing decisions: clarify-or-skip and
fetch-again-or-analyse. Both live in edges, not inside nodes.
"""

from __future__ import annotations

from functools import partial

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes
from .config import Settings, settings
from .state import ScoutState


def build_graph(cfg: Settings | None = None, checkpointer=None, store=None):
    """Compile the graph. The same builder is used by the CLI, the web UI and the tests."""
    cfg = cfg or settings()
    builder = StateGraph(ScoutState)

    builder.add_node("intake", nodes.intake)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("plan", nodes.plan)
    builder.add_node("review_plan", nodes.review_plan)
    builder.add_node("fetch", partial(nodes.fetch, cfg=cfg))
    builder.add_node("broaden", partial(nodes.broaden, cfg=cfg))
    builder.add_node("analyze_stats", nodes.analyze_stats)
    builder.add_node("analyze_batch", nodes.analyze_batch)
    builder.add_node("build_brief", nodes.build_brief)
    builder.add_node("remember", nodes.remember)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        partial(nodes.route_after_intake, cfg=cfg),
        {"clarify": "clarify", "plan": "plan"},
    )
    builder.add_edge("clarify", "plan")
    builder.add_conditional_edges(
        "plan",
        partial(nodes.route_after_plan, cfg=cfg),
        {"review_plan": "review_plan", "fetch": "fetch"},
    )
    builder.add_edge("review_plan", "fetch")
    builder.add_conditional_edges(
        "fetch",
        partial(nodes.route_after_fetch, cfg=cfg),
        {"broaden": "broaden", "analyze_stats": "analyze_stats"},
    )
    builder.add_edge("broaden", "fetch")
    builder.add_conditional_edges("analyze_stats", partial(nodes.route_batches, cfg=cfg), ["analyze_batch"])
    builder.add_edge("analyze_batch", "build_brief")
    builder.add_edge("build_brief", "remember")
    builder.add_edge("remember", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )
