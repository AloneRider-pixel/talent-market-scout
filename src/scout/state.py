"""The graph state.

One typed dict, one place to read what the graph carries between nodes. Every
field is written by exactly one node (listed in the comment) and read by the
nodes that need it, which is what makes the graph explainable.
"""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict


class ScoutState(TypedDict, total=False):
    # --- input -------------------------------------------------------------
    request_raw: str            # set by the caller
    user_id: str                # set by the caller, used for the long-term store

    # --- intake and clarification -----------------------------------------
    request: dict               # written by intake, updated by clarify (HiringRequest)
    ambiguity: dict             # written by intake (AmbiguityCheck)
    questions: list[str]        # written by intake, shown to the user by clarify
    answers: list[dict]         # written by clarify (list of QAPair)
    location_locked: bool       # clarify: an explicitly answered city stays fixed
    assumptions: list[str]      # written by clarify when an answer was vague

    # --- search plan -------------------------------------------------------
    plan: dict                  # written by plan, replaced by review_plan or broaden (SearchPlan)
    plan_approved: bool         # written by review_plan
    broaden_rounds: int         # written by broaden, read by the fetch routing decision

    # --- gathering ---------------------------------------------------------
    postings: list[dict]        # written by fetch (deduped, normalised)
    postings_deduped: int       # count before screening
    postings_raw: int           # written by fetch: count before dedupe
    duplicates: list[dict]      # written by fetch: one record per dropped duplicate
    queries: Annotated[list[dict], operator.add]      # appended by every fetch, one row per tool call
    broaden_log: Annotated[list[dict], operator.add]  # appended by every broaden attempt
    provider_errors: list[str]  # written by fetch

    # --- analysis ----------------------------------------------------------
    postings_analysed: list[dict]  # written by analyze_stats: postings that survived the filters
    stats: dict                 # written by analyze_stats (MarketStats)
    batch_observations: Annotated[list[dict], operator.add]  # written by every analyze_batch

    # --- output ------------------------------------------------------------
    brief: dict                 # written by build_brief (MarketBrief)
    brief_md: str               # written by build_brief
    run_notes: Annotated[list[str], operator.add]  # appended by most nodes
    memory_used: Optional[dict] # written by intake: preferences read from the store


def initial_state(request: str, user_id: str = "default-user") -> ScoutState:
    return {
        "request_raw": request,
        "user_id": user_id,
        "answers": [],
        "assumptions": [],
        "broaden_rounds": 0,
        "postings": [],
        "postings_raw": 0,
        "duplicates": [],
        "queries": [],
        "provider_errors": [],
        "broaden_log": [],
        "batch_observations": [],
        "run_notes": [],
    }
