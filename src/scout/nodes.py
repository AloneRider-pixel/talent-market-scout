"""The nodes of the graph.

Each node is a small function over the state. Nodes that call the model return
Pydantic objects; nodes that compute numbers are pure Python. The only places
the graph pauses are `clarify` and `review_plan`, both through interrupt().
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from . import prompts, rules
from .config import Settings, settings
from .jobs_api import build_search_tool
from .llm import StructuredOutputError, get_llm, invoke_tool_selection, structured, tool_llm
from .models import (
    AmbiguityCheck,
    BatchObservation,
    BriefDraft,
    HiringRequest,
    IntakeResult,
    MarketBrief,
    MarketStats,
    Posting,
    QAPair,
    SearchPlan,
)
from .normalize import dedupe
from .stats import filter_by_location, filter_by_relevance, filter_by_window
from .state import ScoutState
from .stats import (
    build_insights,
    seniority_fit_insight,
    compute_stats,
    confidence_for,
    outlook_label,
    recent_share,
    salary_band_text,
)
from .render import render_markdown

log = logging.getLogger(__name__)

BROAD_TITLE_WORDS = ("analyst", "engineer", "developer", "manager", "specialist", "consultant")


# ---------------------------------------------------------------------------
# Step 1: intake
# ---------------------------------------------------------------------------
def intake(state: ScoutState, *, store=None) -> dict:
    """Parse the request and decide whether to ask questions."""
    cfg = settings()
    preferences: dict[str, Any] = {}
    if store is not None:
        item = store.get(("preferences", state.get("user_id", "default-user")), "profile")
        if item:
            preferences = item.value or {}

    prompt = prompts.INTAKE_USER.format(
        request=state["request_raw"],
        preferences=preferences or "none recorded",
    )
    try:
        result: IntakeResult = structured(
            IntakeResult,
            [SystemMessage(content=prompts.INTAKE_SYSTEM), HumanMessage(content=prompt)],
        )
    except StructuredOutputError:
        request = rules.parse_request(state["request_raw"])
        result = IntakeResult(request=request, check=rules.check_ambiguity(request))

    request = result.request
    # A plain region in the request needs a scope answer even if the model missed it.
    raw_request = rules.parse_request(state["request_raw"])
    if raw_request.location.casefold() in rules.WIDE_LOCATIONS:
        questions = [q for q in result.check.questions
                     if not any(word in q.lower() for word in ("city", "location", "metro", "state", "geograph"))]
        if not any(any(word in q.lower() for word in ("type", "kind", "discipline")) for q in questions):
            questions = [q for q in rules.check_ambiguity(raw_request).questions if "kind" in q.lower()] + questions
        questions = [q for q in questions if "seniority" not in q.lower()][:2]
        questions.append(f"Which city or metro in {raw_request.location} do you mean?")
        result.check = AmbiguityCheck(is_ambiguous=True, reason="The role or geographic scope needs clarification.", questions=questions)
    notes = []
    if preferences.get("currency") and not request.currency:
        request.currency = preferences["currency"]
        notes.append(f"Currency {request.currency} taken from remembered preferences.")
    return {
        "request": request.model_dump(),
        "ambiguity": result.check.model_dump(),
        "questions": result.check.questions,
        "memory_used": preferences or None,
        "run_notes": notes + [f"Intake: {result.check.reason}"],
    }


def route_after_intake(state: ScoutState, cfg: Settings | None = None) -> str:
    """Conditional edge 1: ask the user, or go straight to planning."""
    cfg = cfg or settings()
    ambiguity = state.get("ambiguity") or {}
    if ambiguity.get("is_ambiguous") and not state.get("answers"):
        return "clarify"
    return "plan"


# ---------------------------------------------------------------------------
# Step 2: the clarifying pause
# ---------------------------------------------------------------------------
def clarify(state: ScoutState) -> dict:
    """Pause and ask. Resumes with the user's answers on the same thread."""
    questions = state.get("questions") or ["Which job title and location should I search?"]
    answers = interrupt(
        {
            "type": "clarify",
            "request": state.get("request"),
            "questions": questions,
            "why": (state.get("ambiguity") or {}).get("reason", ""),
        }
    )
    pairs = _coerce_answers(questions, answers)
    request = HiringRequest.model_validate(state["request"])
    merged, assumptions = _merge_answers(request, pairs)
    explicit_place = next((p.answer.strip() for p in pairs if "," in p.answer and
                           any(word in p.question.lower() for word in ("city", "location", "metro"))), None)
    if explicit_place:
        merged.location = explicit_place
    return {
        "answers": [p.model_dump() for p in pairs],
        "request": merged.model_dump(),
        "assumptions": assumptions,
        "location_locked": bool(explicit_place),
        "run_notes": [
            f"Asked {len(pairs)} clarifying question(s) and resumed with answers."
            if pairs else "Clarifying pause was resumed with no answers."
        ],
    }


def _coerce_answers(questions: list[str], payload: Any) -> list[QAPair]:
    """Accept a list of strings, a list of dicts, or a dict keyed by question."""
    if payload is None:
        return []
    if isinstance(payload, dict):
        if "answers" in payload:
            return _coerce_answers(questions, payload["answers"])
        return [QAPair(question=q, answer=str(payload[q])) for q in questions if payload.get(q)]
    pairs: list[QAPair] = []
    for index, item in enumerate(payload if isinstance(payload, list) else [payload]):
        if isinstance(item, dict):
            question = str(item.get("question") or (questions[index] if index < len(questions) else ""))
            answer = str(item.get("answer") or "").strip()
        else:
            question = questions[index] if index < len(questions) else ""
            answer = str(item).strip()
        if answer:
            pairs.append(QAPair(question=question, answer=answer))
    return pairs


def _merge_answers(request: HiringRequest, pairs: list[QAPair]) -> tuple[HiringRequest, list[str]]:
    """Fold answers into the request with a structured call, so nothing is regex-parsed."""
    if not pairs:
        return request, []
    qa = "\n".join(f"Q: {p.question}\nA: {p.answer}" for p in pairs)
    try:
        merged = structured(
            HiringRequest,
            [
                SystemMessage(content=prompts.MERGE_SYSTEM),
                HumanMessage(content=prompts.MERGE_USER.format(request=prompts.request_block(request), qa=qa)),
            ],
        )
        assumptions = []
        if merged.location and merged.location.strip().lower() in {"unspecified", ""}:
            assumptions.append("The location could not be pinned down from the answers.")
        return merged, assumptions
    except StructuredOutputError:
        # Keep the original request and note that the answers were recorded but not applied.
        return rules.merge_answers(request, pairs)


# ---------------------------------------------------------------------------
# Step 3: plan
# ---------------------------------------------------------------------------
def plan(state: ScoutState) -> dict:
    request = HiringRequest.model_validate(state["request"])
    qa = "\n".join(f"Q: {a['question']}\nA: {a['answer']}" for a in state.get("answers", [])) or "none"
    try:
        search_plan: SearchPlan = structured(
            SearchPlan,
            [
                SystemMessage(content=prompts.PLAN_SYSTEM),
                HumanMessage(content=prompts.PLAN_USER.format(request=prompts.request_block(request), qa=qa)),
            ],
        )
    except StructuredOutputError:
        search_plan = rules.make_plan(request)
    if state.get("location_locked"):
        search_plan.location = request.location
    return {
        "plan": search_plan.model_dump(),
        "run_notes": [f"Plan: {len(search_plan.title_variants)} title variant(s), {search_plan.date_window_days}-day window."],
    }


def review_plan(state: ScoutState) -> dict:
    """The optional second pause: a human can edit the plan before any fetching."""
    decision = interrupt({"type": "plan_review", "plan": state.get("plan"), "request": state.get("request")})
    if isinstance(decision, dict) and decision.get("plan"):
        edited = SearchPlan.model_validate(decision["plan"])
        return {"plan": edited.model_dump(), "plan_approved": True,
                "run_notes": ["Plan edited by the user before fetching."]}
    approved = bool(decision.get("approved", True)) if isinstance(decision, dict) else bool(decision)
    return {"plan_approved": approved,
            "run_notes": [f"Plan {'approved' if approved else 'left unchanged'} by the user before fetching."]}


def route_after_plan(state: ScoutState, cfg: Settings | None = None) -> str:
    cfg = cfg or settings()
    return "review_plan" if cfg.review_plan else "fetch"


# ---------------------------------------------------------------------------
# Step 3: fetch through tool calls
# ---------------------------------------------------------------------------
def fetch(state: ScoutState, cfg: Settings | None = None) -> dict:
    """The model decides what to search; the tool does the searching."""
    cfg = cfg or settings()
    search_plan = SearchPlan.model_validate(state["plan"])
    request = HiringRequest.model_validate(state["request"])

    collector: list[Posting] = []
    queries: list[dict] = []
    errors: list[str] = []
    search_tool = build_search_tool(collector, cfg.providers)
    try:
        llm = tool_llm([search_tool], cfg)
    except StructuredOutputError:
        llm = None
    messages = [
        SystemMessage(content=prompts.TOOL_SYSTEM.format(max_calls=cfg.max_tool_rounds)),
        HumanMessage(
            content=(
                f"Plan:\n{prompts.plan_block(search_plan)}\n\n"
                f"Request:\n{prompts.request_block(request)}"
            )
        ),
    ]

    tool_calls_made = 0
    tool_notes = []

    def record_retry(attempt, delay):
        tool_notes.append(f"Tool selection rate-limited on attempt {attempt}/3; retrying after {delay:.1f}s.")

    for _ in range(cfg.max_tool_rounds):
        if llm is None:
            break
        try:
            reply = invoke_tool_selection(llm, messages, record_retry)
        except Exception as exc:
            tool_notes.append(f"Model tool selection stopped after {type(exc).__name__}.")
            break
        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            break
        for call in reply.tool_calls:
            if tool_calls_made >= cfg.max_tool_rounds:
                break
            try:
                args = dict(call["args"])
                if state.get("location_locked"):
                    args["location"] = search_plan.location
                output = search_tool.invoke(args)
            except Exception as exc:  # the tool itself should not raise, but never let a node die
                output = f'{{"error": "{type(exc).__name__}"}}'
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
            tool_calls_made += 1
            _record_tool_output(output, queries, errors)

    if tool_calls_made:
        tool_notes.append(f"Model selected {tool_calls_made} jobs tool call(s) in this fetch.")
    else:
        tool_notes.append("Used planned-query fallback for jobs tool calls (no usable model selection).")

    if tool_calls_made == 0:
        # Robustness: if the model will not call the tool, search the plan ourselves.
        for title in search_plan.title_variants[:max(1, cfg.max_tool_rounds)]:
            output = search_tool.invoke(
                {"role": title, "location": search_plan.location, "limit": search_plan.target_postings}
            )
            _record_tool_output(output, queries, errors)
            tool_calls_made += 1
            if len(collector) >= search_plan.target_postings:
                break

    postings, duplicates = dedupe(collector)
    # The count the routing edge sees has to be the count the brief will use, so
    # relevance, location and date screening happens here rather than later.
    relevant, irrelevant = filter_by_relevance(postings, request.role, search_plan.title_variants)
    filter_location = search_plan.location.split(",", 1)[0] if state.get("location_locked") else search_plan.location
    if state.get("location_locked"):
        from .normalize import city_variants
        cities = city_variants(filter_location)
        in_place = [p for p in relevant if (p.city or "").strip().lower() in cities]
        elsewhere = len(relevant) - len(in_place)
    else:
        in_place, elsewhere = filter_by_location(relevant, filter_location)
    in_window, stale = filter_by_window(in_place, search_plan.date_window_days)
    screened = in_window
    notes = tool_notes + [
        f"Fetch: {tool_calls_made} tool call(s), {len(collector)} postings returned, "
        f"{len(postings)} kept after removing {len(duplicates)} duplicate(s): "
        "Overlapping searches can return the same URL; similar company, title and city also count as a match."
    ]
    notes.append(
        f"Screening: {len(screened)} of {len(postings)} kept "
        f"(title relevance dropped {irrelevant}, other locations {elsewhere}, older than "
        f"{search_plan.date_window_days} days {stale})."
    )
    if errors:
        notes.append("Provider problems: " + "; ".join(errors))
    return {
        "postings": [p.model_dump() for p in screened],
        "postings_raw": len(collector),
        "postings_deduped": len(postings),
        "duplicates": duplicates,
        "queries": queries,
        "provider_errors": state.get("provider_errors", []) + errors,
        "run_notes": notes,
    }


def _record_tool_output(output: Any, queries: list[dict], errors: list[str]) -> None:
    import json

    try:
        payload = json.loads(str(output))
    except (ValueError, TypeError):
        return
    for row in payload.get("providers", []) or []:
        queries.append(row)
    for message in payload.get("errors", []) or []:
        if message not in errors:
            errors.append(message)


# ---------------------------------------------------------------------------
# Step 3b: widen, at most twice (the budget lives in the graph, not the model)
# ---------------------------------------------------------------------------
def broaden(state: ScoutState, cfg: Settings | None = None) -> dict:
    cfg = cfg or settings()
    search_plan = SearchPlan.model_validate(state["plan"])
    attempt = int(state.get("broaden_rounds", 0)) + 1
    found = len(state.get("postings", []))
    try:
        if state.get("location_locked"):
            raise StructuredOutputError("The clarified city is fixed")
        widened: SearchPlan = structured(
            SearchPlan,
            [
                SystemMessage(content=prompts.BROADEN_SYSTEM),
                HumanMessage(
                    content=prompts.BROADEN_USER.format(
                        request=prompts.request_block(HiringRequest.model_validate(state["request"])),
                        plan=prompts.plan_block(search_plan),
                        found=found,
                        attempt=attempt,
                        budget=cfg.max_broaden_rounds,
                    )
                ),
            ],
        )
    except StructuredOutputError:
        widened = _widen_plan(search_plan, attempt)
    if not _is_wider(search_plan, widened):
        widened = _widen_plan(search_plan, attempt)
    if state.get("location_locked"):
        days = min(365, search_plan.date_window_days + 45)
        widened = search_plan.model_copy(update={"date_window_days": days, "rationale": "Kept the clarified city and extended the date window."})
    before = {
        "titles": search_plan.title_variants,
        "location": search_plan.location,
        "date_window_days": search_plan.date_window_days,
    }
    after = {
        "titles": widened.title_variants,
        "location": widened.location,
        "date_window_days": widened.date_window_days,
    }
    # The change is described from the diff, not from the model's own account of
    # what it did, so the log cannot claim a change that did not happen.
    changes = []
    if before["location"] != after["location"]:
        changes.append(f"location {before['location']} -> {after['location']}")
    if before["date_window_days"] != after["date_window_days"]:
        changes.append(f"date window {before['date_window_days']} -> {after['date_window_days']} days")
    added = [t for t in after["titles"] if t not in before["titles"]]
    if added:
        changes.append("titles added " + ", ".join(added))
    if not changes:
        changes.append("no material change; deterministic widening applied instead")
    entry = {
        "attempt": attempt,
        "postings_before": found,
        "minimum": search_plan.min_postings,
        "from": before,
        "to": after,
        "changes": changes,
        "model_reason": widened.rationale,
    }
    return {
        "plan": widened.model_dump(),
        "broaden_rounds": attempt,
        "broaden_log": [entry],
        "run_notes": [
            f"Broadened the search (attempt {attempt} of {min(2, cfg.max_broaden_rounds)}) after {found} relevant postings, "
            f"below the minimum of {search_plan.min_postings}: " + "; ".join(changes)
        ],
    }


def _is_wider(before: SearchPlan, after: SearchPlan) -> bool:
    """A revision only counts if it widens: more titles, a longer window, more
    postings, or a broader location. A model that quietly narrows the search is
    overruled, because the retry budget has to buy more postings."""
    if after.location.strip().lower() != before.location.strip().lower():
        return True
    return (
        len(after.title_variants) > len(before.title_variants)
        or after.date_window_days > before.date_window_days
        or after.target_postings > before.target_postings
    )


def _widen_plan(plan: SearchPlan, attempt: int) -> SearchPlan:
    """Deterministic widening, used when the model's revision is a no-op or fails."""
    city, _, country = plan.location.partition(",")
    titles = list(plan.title_variants)
    if attempt == 1:
        extra = _broader_title(titles[0])
        if extra and extra.lower() not in BROAD_TITLE_WORDS and extra not in titles:
            titles.append(extra)
        return plan.model_copy(update={
            "title_variants": titles[:4],
            "date_window_days": min(180, plan.date_window_days * 2),
            "target_postings": min(200, int(plan.target_postings * 1.5)),
            "rationale": "Widened the date window and added a broader title.",
        })
    location = country.strip() if country.strip() else city.strip()
    return plan.model_copy(update={
        "title_variants": titles[:4],
        "location": location,
        "date_window_days": 180,
        "target_postings": min(200, plan.target_postings * 2),
        "rationale": "Dropped the city, kept the country, extended the window to 180 days.",
    })


def _broader_title(title: str) -> str | None:
    for word in BROAD_TITLE_WORDS:
        if word in title.lower():
            return word.capitalize()
    words = [w for w in title.split() if w.lower().strip(",") not in BROAD_TITLE_WORDS]
    return " ".join(words) if words else None


def route_after_fetch(state: ScoutState, cfg: Settings | None = None) -> str:
    """Conditional edge 2: enough postings, or fetch again."""
    cfg = cfg or settings()
    plan = state.get("plan") or {}
    minimum = int(plan.get("min_postings", 12))
    found = len(state.get("postings", []))
    rounds = int(state.get("broaden_rounds", 0))
    if found < minimum and rounds < min(2, cfg.max_broaden_rounds):
        return "broaden"
    return "analyze_stats"


# ---------------------------------------------------------------------------
# Step 4: analysis
# ---------------------------------------------------------------------------
def analyze_stats(state: ScoutState) -> dict:
    """Pure Python. This is where every number in the brief is produced."""
    postings = [Posting.model_validate(p) for p in state.get("postings", [])]
    plan = state.get("plan") or {}
    request = HiringRequest.model_validate(state["request"])
    stats, kept = compute_stats(
        postings,
        plan.get("location", ""),
        plan.get("date_window_days"),
        role=request.role,
        variants=plan.get("title_variants", []),
    )
    notes = [
        f"Analysed {stats.n_postings} postings after dropping {stats.n_after_location_filter} "
        f"outside the requested location."
    ]
    if stats.n_postings == 0:
        notes.append("No postings matched, so the brief carries no market claims.")
    if stats.salary.excluded_other_currency:
        notes.append(
            f"{stats.salary.excluded_other_currency} posting(s) priced in another currency were left out of the pay range."
        )
    return {
        "stats": stats.model_dump(),
        "postings_analysed": [p.model_dump() for p in kept],
        "run_notes": notes,
    }


def route_batches(state: ScoutState, cfg: Settings | None = None) -> list:
    """Fan out one analysis task per batch with LangGraph's Send API."""
    from langgraph.types import Send

    cfg = cfg or settings()
    postings = state.get("postings_analysed") or state.get("postings", [])
    plan = state.get("plan") or {}
    size = max(5, cfg.batch_size)
    batches = [postings[i : i + size] for i in range(0, len(postings), size)] or [[]]
    return [
        Send(
            "analyze_batch",
            {
                "batch_index": index,
                "postings": batch,
                "role": (state.get("request") or {}).get("role", ""),
                "location": plan.get("location", ""),
            },
        )
        for index, batch in enumerate(batches)
    ]


def analyze_batch(payload: dict) -> dict:
    """One batch of postings in, a few observations out."""
    postings = [Posting.model_validate(p) for p in payload.get("postings", [])]
    if not postings:
        return {"batch_observations": [BatchObservation(batch_index=payload.get("batch_index", 0)).model_dump()]}
    try:
        observation: BatchObservation = structured(
            BatchObservation,
            [
                SystemMessage(content=prompts.BATCH_SYSTEM),
                HumanMessage(
                    content=prompts.BATCH_USER.format(
                        role=payload.get("role", ""),
                        location=payload.get("location", ""),
                        postings=prompts.postings_block(postings),
                    )
                ),
            ],
        )
    except StructuredOutputError:
        observation = BatchObservation(batch_index=payload.get("batch_index", 0))
    observation.batch_index = int(payload.get("batch_index", 0))
    return {"batch_observations": [observation.model_dump()]}


# ---------------------------------------------------------------------------
# Step 5: the brief
# ---------------------------------------------------------------------------
def build_brief(state: ScoutState) -> dict:
    """Assemble the brief: numbers from stats.py, sentences from the model."""
    from .models import Recommendation

    stats = MarketStats.model_validate(state.get("stats") or {})
    postings = [
        Posting.model_validate(p)
        for p in (state.get("postings_analysed") or state.get("postings", []))
    ]
    request = HiringRequest.model_validate(state["request"])
    plan = state.get("plan") or {}

    recent = recent_share(postings, days=14)
    insights = build_insights(stats, recent, request.currency or stats.salary.currency)
    notes = []
    fit = seniority_fit_insight(stats, request.seniority)
    if fit is not None:
        insights.append(fit)
        notes.append(
            "The request asked for a level and some sampled titles are above it; the brief says what to do about that."
        )
    outlook, outlook_confidence = outlook_label(stats)

    observations = [
        line
        for batch in sorted(state.get("batch_observations", []), key=lambda b: b.get("batch_index", 0))
        for line in batch.get("observations", [])
    ][:12]
    notes += [
        f"Outlook {outlook!r} with {outlook_confidence} confidence, from posting volume and seniority mix."
    ]

    try:
        draft: BriefDraft = structured(
            BriefDraft,
            [
                SystemMessage(content=prompts.BRIEF_SYSTEM),
                HumanMessage(
                    content=prompts.BRIEF_USER.format(
                        role=request.role,
                        location=plan.get("location", request.location),
                        stats=prompts.stats_block(stats),
                        observations="\n".join(f"- {line}" for line in observations) or "- none",
                        keys=", ".join(i.key for i in insights),
                        outlook=outlook,
                        request=prompts.request_block(request),
                    )
                ),
            ],
        )
    except StructuredOutputError:
        draft = rules.brief_draft(stats, insights, outlook, request.model_copy(update={"location": plan.get("location", request.location)}))
        notes.append("The brief text came from the fallback path; the model was not configured or did not return valid output.")

    else:
        notes.append("Narrative generated by the configured model and validated against the BriefDraft schema.")

    allowed_skills = [s.skill for s in stats.top_skills]
    chosen = [skill for skill in draft.top_skills if skill in allowed_skills][:5]
    if not chosen:
        chosen = allowed_skills[:3]
        notes.append("Recommended skills were taken from the computed list; the model's picks were not in it.")

    for insight in insights:
        note = (draft.insight_notes or {}).get(insight.key)
        if not note or (stats.n_postings < 6 and insight.key in {"demand", "recency"}):
            continue
        if any(char.isdigit() for char in note):
            # The statistics own every number. A note that repeats or invents one
            # is dropped rather than trusted.
            notes.append(f"An interpretation for '{insight.key}' was dropped because it restated a number.")
            continue
        insight.statement = f"{insight.statement}. {note.strip()}"

    if not any(char.isdigit() for char in draft.summary):
        notes.append("The summary contains no figure from the statistics.")

    summary = _scrub_single_point(draft.summary.strip(), stats, notes)
    summary = _scrub_vague_window(summary, stats, notes)

    run_notes = list(state.get("run_notes", [])) + notes
    for pair in state.get("answers", []):
        run_notes.append(f"Asked: {pair['question']} Answered: {pair['answer']}")
    for assumption in state.get("assumptions", []):
        run_notes.append(f"Assumption: {assumption}")
    if not state.get("answers"):
        run_notes.append("No clarifying questions were needed.")
    if stats.n_postings < int(plan.get("min_postings", 12)):
        run_notes.append("The final sample was below the target minimum; do not read it as a count of the whole market.")
    if plan.get("location") and plan["location"].casefold() != request.location.casefold():
        run_notes.append(f"The final search covered {plan['location']}; the results are not specific to {request.location}.")
    run_notes.append(f"{stats.n_postings} postings analysed, {stats.salary.disclosed} with pay disclosed.")

    brief = MarketBrief(
        request=request,
        search={
            "plan": plan,
            "queries": state.get("queries", []),
            "postings_fetched": len(postings),
            "dedupe": {
                "returned": state.get("postings_raw", len(postings)),
                "kept": state.get("postings_deduped", len(postings)),
                "removed": len(state.get("duplicates", [])),
                "examples": state.get("duplicates", [])[:10],
            },
            "broaden_rounds": state.get("broaden_rounds", 0),
            "broaden_log": state.get("broaden_log", []),
            "provider_errors": state.get("provider_errors", []),
        },
        summary=summary,
        insights=insights,
        recommendations=Recommendation(
            title=f"Mid-level {request.role.removeprefix('Mid-level ')}" if (request.seniority or "").lower().startswith("mid") else draft.recommended_title,
            salary_band=salary_band_text(stats, request.currency or ""),
            top_skills=chosen,
        ),
        outlook=outlook,
        outlook_reason=("Too few relevant postings to assess hiring difficulty." if outlook == "Insufficient evidence"
                        else draft.outlook_reason.strip()),
        run_notes=run_notes,
        stats=stats,
    )
    return {"brief": brief.model_dump(), "brief_md": render_markdown(brief)}


def _scrub_single_point(summary: str, stats: MarketStats, notes: list[str]) -> str:
    """A median of one disclosed salary is not a median. Say it plainly instead."""
    if stats.salary.disclosed >= 3 or "median" not in summary.lower():
        return summary
    fixed = re.sub(r"median disclosed (salary|pay)", r"the single disclosed \1", summary, flags=re.I)
    fixed = re.sub(r"median (salary|pay)", r"the single disclosed \1", fixed, flags=re.I)
    if fixed != summary:
        notes.append("The summary called a single disclosed salary a median; it was reworded.")
    return fixed


VAGUE_WINDOW = re.compile(r"(?:over|in|during|across) the (?:past|last) (?:month|few weeks|six weeks|quarter)", re.I)


def _scrub_vague_window(summary: str, stats: MarketStats, notes: list[str]) -> str:
    """Say the dates the postings actually carry, not "over the past month"."""
    if not (stats.date_oldest and stats.date_newest) or not VAGUE_WINDOW.search(summary):
        return summary
    fixed = VAGUE_WINDOW.sub(f"between {stats.date_oldest} and {stats.date_newest}", summary)
    if fixed != summary:
        notes.append("A vague time span in the summary was replaced with the postings' actual date range.")
    return fixed


def _fallback_draft(stats: MarketStats, insights: list, outlook: str) -> BriefDraft:
    """A plain draft built only from computed numbers, used when the model fails."""
    first = insights[0].statement if insights else "No postings were found."
    return BriefDraft(
        summary=f"{first}. The outlook is {outlook}.",
        insight_notes={},
        recommended_title="See the computed statistics",
        top_skills=[s.skill for s in stats.top_skills[:3]],
        outlook_reason="Rules-based label; the model did not return a reason.",
    )


# ---------------------------------------------------------------------------
# Long-term memory (stretch goal)
# ---------------------------------------------------------------------------
def remember(state: ScoutState, *, store=None) -> dict:
    """Remember the currency and the last search so the next run needs fewer answers."""
    if store is None:
        return {}
    request = state.get("request") or {}
    plan = state.get("plan") or {}
    value = {
        "currency": request.get("currency"),
        "last_role": request.get("role"),
        "last_location": plan.get("location") or request.get("location"),
    }
    store.put(("preferences", state.get("user_id", "default-user")), "profile", value)
    return {"run_notes": [f"Remembered for the next run: {value}."]}
