"""Deterministic stand-ins for the model.

The repo has to run with nothing configured: no key, no account, no network
beyond the free jobs API. When no model key is set, every structured call in the
graph is answered here instead, with plain rules. The graph, the pauses, the jobs
tool, the dedupe, the statistics and the brief are all the same code; only the
language comes from templates instead of a model.

This is also the last-resort fallback: if the model call fails twice, the same
functions produce the brief so a run still ends with an artefact.
"""

from __future__ import annotations

import re

from .models import (
    AmbiguityCheck,
    BatchObservation,
    BriefDraft,
    HiringRequest,
    IntakeResult,
    MarketStats,
    QAPair,
    SearchPlan,
)
from .stats import salary_band_text

GENERIC_ROLES = {
    "engineer", "analyst", "manager", "developer", "designer", "consultant",
    "specialist", "scientist", "architect", "administrator",
}
DISCIPLINES = (
    "software", "data", "civil", "mechanical", "electrical", "electronics", "chemical",
    "backend", "back end", "frontend", "front end", "full stack", "devops", "qa",
    "machine learning", "platform", "cloud", "security", "network", "industrial",
)
WIDE_LOCATIONS = {
    "texas", "california", "florida", "new york", "washington", "illinois", "georgia",
    "india", "usa", "united states", "uk", "united kingdom", "germany", "canada",
    "australia", "singapore", "netherlands", "europe", "apac", "remote",
}
ROLE_SPLIT = re.compile(r"\s+(?:in|at|for)\s+", re.I)
SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "head"}


def _distinctive_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if t not in SENIORITY_WORDS and len(t) > 2]


def parse_request(raw: str) -> HiringRequest:
    """Split "Role in Location" or "Role, Location" without a model."""
    text = (raw or "").strip().rstrip(".")
    parts = ROLE_SPLIT.split(text, maxsplit=1)
    if len(parts) == 2:
        role, location = parts[0].strip(), parts[1].strip()
    elif "," in text:
        role, location = [p.strip() for p in text.split(",", 1)]
    else:
        role, location = text, "unspecified"
    return HiringRequest(role=role.title(), location=location.title())


def check_ambiguity(request: HiringRequest) -> AmbiguityCheck:
    """Two rules: a discipline-less role, or a location with no city in it."""
    role_words = _distinctive_tokens(request.role)
    location_low = request.location.lower().strip()
    reasons = []
    if len(role_words) == 1 and role_words[0] in GENERIC_ROLES:
        reasons.append(f"'{request.role}' does not say which discipline")
    if "," not in request.location and location_low in WIDE_LOCATIONS:
        reasons.append(f"'{request.location}' is a region, not a city")
    if location_low in {"", "unspecified"}:
        reasons.append("the location is missing")
    if not reasons:
        return AmbiguityCheck(is_ambiguous=False, reason="The title and the location are specific enough to search.")
    questions = []
    if any("discipline" in r for r in reasons):
        questions.append(
            f"Which kind of {request.role.lower()} do you mean? For example software, civil or mechanical."
        )
    if any("region" in r for r in reasons):
        questions.append(f"Which city or metro in {request.location} do you mean?")
    if location_low in {"", "unspecified"}:
        questions.append("Which city and country should I search?")
    return AmbiguityCheck(is_ambiguous=True, reason=" and ".join(reasons).capitalize() + ".", questions=questions[:3])


def merge_answers(request: HiringRequest, pairs: list[QAPair]) -> tuple[HiringRequest, list[str]]:
    """Fold answers in by question wording: discipline answers change the role,
    place answers narrow the location. Anything else becomes a note."""
    merged = request.model_copy(deep=True)
    notes: list[str] = []
    for pair in pairs:
        question = pair.question.lower()
        answer = pair.answer.strip()
        if not answer:
            continue
        if re.search(r"\bmid[ -]level\b", answer, re.I):
            merged.seniority = "mid-level"
        if "kind of" in question or "which role" in question or "type of" in question:
            discipline = next((d for d in DISCIPLINES if d in answer.lower()), None)
            if discipline:
                head = request.role.split()[-1].lower()
                head = head if head in GENERIC_ROLES else "specialist"
                merged.role = f"{discipline.title()} {head.title()}"
            else:
                notes.append(f"Recorded but not applied to the title: '{answer}'.")
        elif "city" in question or "metro" in question or "where" in question:
            if answer.lower() in {"not answered", "anywhere", "not sure", "i don't know", "no preference"}:
                notes.append("Location was left as originally stated.")
                continue
            place = answer.split(",")[0].strip()
            region = request.location.split(",")[-1].strip() if "," in request.location else request.location
            merged.location = f"{place}, {region}" if region and region.lower() != "unspecified" and region.lower() not in place.lower() else place
        else:
            notes.append(f"Recorded as a note: '{answer}'.")
    return merged, notes


def make_plan(request: HiringRequest) -> SearchPlan:
    role = request.role.strip()
    variants = [role]
    if not request.seniority and not role.lower().startswith("senior"):
        variants.append(f"Senior {role}")
    return SearchPlan(
        title_variants=variants[:4],
        location=request.location,
        date_window_days=45,
        target_postings=40,
        min_postings=12,
        rationale="Deterministic plan: the requested title and a senior variant.",
    )


def batch_observation(index: int = 0) -> BatchObservation:
    return BatchObservation(
        batch_index=index,
        observations=["No model configured, so the postings were not read for patterns; the numbers are unaffected."],
    )


def brief_draft(stats: MarketStats, insights: list, outlook: str, request: HiringRequest) -> BriefDraft:
    """Template prose built only from computed numbers."""
    n = stats.n_postings
    pieces = [f"{n} relevant postings for {request.role.lower()} in {request.location}"]
    if stats.date_oldest and stats.date_newest:
        pieces.append(f"dated between {stats.date_oldest} and {stats.date_newest}")
    summary = ", ".join(pieces) + "."
    if stats.salary.disclosed:
        summary += f" Pay evidence: {salary_band_text(stats, request.currency or '')}."
    else:
        summary += " No posting disclosed pay, so no salary range is claimed."
    if stats.top_skills:
        top = stats.top_skills[0]
        summary += f" {top.skill} is the most requested skill, named in {top.postings} of {n} postings."
    notes = {}
    return BriefDraft(
        summary=summary,
        insight_notes=notes,
        recommended_title=request.role.title(),
        top_skills=[s.skill for s in stats.top_skills[:4]],
        outlook_reason=f"{n} postings from {stats.n_employers} employers, with {round(100 * stats.seniority_hits.get('share', 0))}% senior titles.",
    )

