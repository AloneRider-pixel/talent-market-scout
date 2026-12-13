"""Deterministic market statistics.

Every number that appears in the brief is computed here, in plain Python, from
the postings that were actually fetched. The language model writes sentences
around these numbers; it never produces one. That is the main defence against
a plausible looking brief that is not backed by evidence.
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from .models import (
    Confidence,
    Insight,
    MarketStats,
    Outlook,
    Posting,
    SalarySummary,
    SkillCount,
)
from .normalize import location_match

SENIOR_WORDS = ("senior", "sr.", "lead", "principal", "staff", "head of", "manager", "director")

# Words that say nothing about which job it is, so they cannot decide relevance.
GENERIC_TITLE_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "of", "the", "and",
    "a", "an", "in", "at", "for", "manager", "specialist", "executive", "associate", "intern",
    "internship", "consultant", "remote", "full", "time", "part", "contract", "ii", "iii", "iv",
}

# Confidence thresholds, in postings behind the claim. Stated here once so the
# rule is auditable and the same in every brief.
CONFIDENCE_HIGH = 15
CONFIDENCE_MEDIUM = 6


def confidence_for(evidence_n: int) -> Confidence:
    if evidence_n >= CONFIDENCE_HIGH:
        return "high"
    if evidence_n >= CONFIDENCE_MEDIUM:
        return "medium"
    return "low"


def _title_tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text or "")
    return {word for word in cleaned.split() if word and word not in GENERIC_TITLE_WORDS and len(word) > 2}


def filter_by_relevance(
    postings: Iterable[Posting], role: str, variants: Iterable[str] = ()
) -> tuple[list[Posting], int]:
    """Keep postings whose title shares a distinctive word with the role.

    A "Data Analyst" search on a public board also returns marketing directors,
    because the board matches the words somewhere in the description. Counting
    those would put the wrong salaries in the brief, so relevance is decided on
    the title, in code, with the same rule every time.
    """
    wanted: set[str] = set()
    for text in [role, *list(variants)]:
        wanted |= _title_tokens(text)
    if not wanted:
        return list(postings), 0
    kept, dropped = [], 0
    for posting in postings:
        if _title_tokens(posting.title) & wanted:
            kept.append(posting)
        else:
            dropped += 1
    return kept, dropped


def filter_by_location(postings: Iterable[Posting], plan_location: str) -> tuple[list[Posting], int]:
    """Keep city, country and remote matches; drop postings in another country."""
    kept, dropped = [], 0
    for posting in postings:
        if location_match(posting, plan_location) == "other":
            dropped += 1
            continue
        kept.append(posting)
    return kept, dropped


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(text[:19], fmt)
                break
            except ValueError:
                continue
        else:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def salary_summary(postings: Iterable[Posting]) -> SalarySummary:
    """Median and middle 50% in the currency most postings use.

    Mixed currencies are not converted (that would need a rate source and a
    date). Postings in other currencies are excluded and counted, and the brief
    says so.
    """
    annual: list[tuple[float, str]] = []
    for posting in postings:
        salary = posting.salary
        if not salary:
            continue
        low = salary.annual_min if salary.annual_min is not None else salary.annual_max
        high = salary.annual_max if salary.annual_max is not None else salary.annual_min
        if low is None and high is None:
            continue
        values = [v for v in (low, high) if v is not None]
        annual.append((sum(values) / len(values), salary.currency))

    total = len([p for p in postings])
    if not annual:
        return SalarySummary(disclosed=0, share_disclosed=0.0)

    currency = Counter(cur for _, cur in annual).most_common(1)[0][0]
    values = sorted(value for value, cur in annual if cur == currency)
    excluded = len(annual) - len(values)
    summary = SalarySummary(
        currency=currency,
        disclosed=len(values),
        share_disclosed=round(len(values) / total, 3) if total else 0.0,
        excluded_other_currency=excluded,
    )
    if len(values) == 1:
        summary.median = summary.p25 = summary.p75 = round(values[0])
    else:
        summary.median = round(statistics.median(values))
        quartiles = statistics.quantiles(values, n=4, method="inclusive")
        summary.p25, summary.p75 = round(quartiles[0]), round(quartiles[2])
    return summary


def skill_counts(postings: Iterable[Posting], top_n: int = 8) -> list[SkillCount]:
    """Count each skill once per posting, then rank."""
    postings = list(postings)
    counter: Counter[str] = Counter()
    for posting in postings:
        for skill in set(posting.skills):
            counter[skill] += 1
    total = max(1, len(postings))
    return [
        SkillCount(skill=skill, postings=count, share=round(count / total, 3))
        for skill, count in counter.most_common(top_n)
    ]


def senior_share(postings: Iterable[Posting]) -> float:
    postings = list(postings)
    if not postings:
        return 0.0
    hits = sum(1 for p in postings if any(word in p.title.lower() for word in SENIOR_WORDS))
    return round(hits / len(postings), 3)


def filter_by_window(postings: Iterable[Posting], days: int | None) -> tuple[list[Posting], int]:
    """Drop postings older than the plan's date window. Undated postings are kept."""
    if not days:
        return list(postings), 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    kept, dropped = [], 0
    for posting in postings:
        parsed = _parse_date(posting.posted_at)
        if parsed and parsed < cutoff:
            dropped += 1
            continue
        kept.append(posting)
    return kept, dropped


def compute_stats(
    postings: list[Posting],
    plan_location: str,
    window_days: int | None = None,
    role: str = "",
    variants: Iterable[str] = (),
) -> tuple[MarketStats, list[Posting]]:
    relevant, irrelevant = filter_by_relevance(postings, role, variants)
    relevant, dropped = filter_by_location(relevant, plan_location)
    dropped += irrelevant
    relevant, stale = filter_by_window(relevant, window_days)
    dropped += stale
    dates = sorted(d for d in (_parse_date(p.posted_at) for p in relevant) if d)
    employers = Counter(p.company for p in relevant if p.company)
    workplace = Counter((p.workplace or "unspecified") for p in relevant)
    senior = sum(1 for p in relevant if any(w in p.title.lower() for w in SENIOR_WORDS))
    stats = MarketStats(
        n_postings=len(relevant),
        n_after_location_filter=dropped,
        n_employers=len(employers),
        date_oldest=dates[0].date().isoformat() if dates else None,
        date_newest=dates[-1].date().isoformat() if dates else None,
        top_employers=employers.most_common(6),
        workplace_mix=dict(workplace),
        salary=salary_summary(relevant),
        top_skills=skill_counts(relevant),
        seniority_hits={"senior_titles": senior, "share": senior_share(relevant)},
    )
    return stats, relevant


def recent_share(postings: Iterable[Posting], days: int = 14) -> tuple[int, int]:
    """How many postings are newer than `days`. Returns (recent, dated)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    recent = dated = 0
    for posting in postings:
        parsed = _parse_date(posting.posted_at)
        if not parsed:
            continue
        dated += 1
        if parsed >= cutoff:
            recent += 1
    return recent, dated


def outlook_label(stats: MarketStats) -> tuple[Outlook, Confidence]:
    """Demand-side read of the market.

    Postings show demand, not talent supply, so the label is built from the two
    things that are observable: how many employers are hiring and how senior the
    roles are. The brief states that limitation in its run notes.
    """
    n = stats.n_postings
    employers = stats.n_employers
    senior = stats.seniority_hits.get("share", 0.0)
    if n < 6:
        return "Insufficient evidence", "low"
    if n >= 25 and senior >= 0.35:
        label: Outlook = "Hard to fill"
    elif n >= 25 or employers >= 12 or (senior >= 0.35 and n >= 10):
        label = "Competitive"
    else:
        label = "Favourable"
    return label, confidence_for(n)


def seniority_fit_insight(stats: MarketStats, asked: str | None) -> Insight | None:
    """When the client asked for a level and most postings are above it, say so.

    This is the difference between reporting a number and using it: 55% senior
    titles is not a fact about the market, it is a fact about what the client will
    be competing against for the level they asked for.
    """
    if not asked or stats.n_postings < 5:
        return None
    share = stats.seniority_hits.get("share", 0.0)
    senior_titles = int(stats.seniority_hits.get("senior_titles", 0))
    asked_low = asked.lower()
    if any(word in asked_low for word in ("senior", "lead", "principal", "staff")):
        return None
    if share < 0.35:
        return None
    return Insight(
        key="seniority_fit",
        statement=(
            f"{senior_titles} of {stats.n_postings} postings ({round(100 * share)}%) carry senior or lead titles, "
            f"above the level the request asked for ({asked}); advertising a mid-level title, or filtering the "
            f"senior roles out, is what matches this brief"
        ),
        evidence_n=senior_titles,
        confidence=confidence_for(senior_titles),
    )


def build_insights(stats: MarketStats, recent: tuple[int, int], currency_hint: str) -> list[Insight]:
    """Insight statements with their evidence count and confidence tag."""
    n = stats.n_postings
    insights: list[Insight] = []

    employers = stats.n_employers
    insights.append(
        Insight(
            key="demand",
            statement=(
                f"{n} relevant postings from {employers} employers in the search window"
                if n
                else "No relevant postings were returned for this search"
            ),
            evidence_n=n,
            confidence=confidence_for(n),
        )
    )

    recent_n, dated = recent
    if dated:
        share = round(100 * recent_n / dated)
        insights.append(
            Insight(
                key="recency",
                statement=f"{recent_n} of {dated} dated postings ({share}%) went up in the last 14 days",
                evidence_n=dated,
                confidence=confidence_for(dated),
            )
        )

    salary = stats.salary
    if salary.disclosed >= 3:
        band = _money(salary.p25, salary.currency) + " to " + _money(salary.p75, salary.currency)
        insights.append(
            Insight(
                key="pay",
                statement=(
                    f"Median annual pay is {_money(salary.median, salary.currency)} "
                    f"with the middle 50% between {band}; "
                    f"{salary.disclosed} of {n} postings ({round(100 * salary.share_disclosed)}%) disclose pay"
                ),
                evidence_n=salary.disclosed,
                confidence=confidence_for(salary.disclosed),
            )
        )
    elif salary.disclosed:
        insights.append(
            Insight(
                key="pay",
                statement=(
                    f"Only {salary.disclosed} of {n} postings disclose pay "
                    f"({_money(salary.median, salary.currency)} per year); too few for a range"
                ),
                evidence_n=salary.disclosed,
                confidence="low",
            )
        )
    else:
        insights.append(
            Insight(
                key="pay",
                statement="None of the postings disclose pay, so no salary range is claimed",
                evidence_n=0,
                confidence="low",
            )
        )

    if stats.top_skills:
        top = stats.top_skills[0]
        insights.append(
            Insight(
                key="skills",
                statement=(
                    f"{top.skill} is the most requested skill, named in {top.postings} of {n} postings "
                    f"({round(100 * top.share)}%)"
                ),
                evidence_n=top.postings,
                confidence=confidence_for(top.postings),
            )
        )
    return insights


def _money(value: Optional[float], currency: str) -> str:
    if value is None:
        return "unknown"
    symbol = {"INR": "INR ", "USD": "$", "EUR": "EUR ", "GBP": "GBP "}.get(currency, f"{currency} ")
    if currency == "INR" and value >= 100_000:
        return f"{symbol}{value / 100_000:.1f}L"
    if value >= 10_000:
        return f"{symbol}{value:,.0f}"
    return f"{symbol}{value:,.0f}"


def salary_band_text(stats: MarketStats, currency_hint: str) -> str:
    salary = stats.salary
    if not salary.disclosed or salary.median is None:
        return "No salary band available: no postings disclosed pay"
    if salary.disclosed < 3:
        return (
            f"Only {salary.disclosed} posting disclosed pay "
            f"({_money(salary.median, salary.currency)} per year); treat it as a single data point"
        )
    low = salary.p25 if salary.p25 is not None else salary.median
    high = salary.p75 if salary.p75 is not None else salary.median
    return f"{_money(low, salary.currency)} to {_money(high, salary.currency)} per year"
