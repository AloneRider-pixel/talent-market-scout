"""Pydantic models.

Two groups live here:

* LLM-facing schemas. Every model call in the graph returns one of these through
  ``with_structured_output``, so no node ever parses free text.
* The data shapes the graph carries in state (postings, stats, brief). They are
  plain Pydantic models so they serialise into the checkpoint cleanly.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["high", "medium", "low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Insufficient evidence"]
Period = Literal["year", "month", "hour", "day", "unknown"]


# ---------------------------------------------------------------------------
# Step 1 and 2: intake and clarification
# ---------------------------------------------------------------------------
class HiringRequest(BaseModel):
    """The hiring request, normalised just enough to plan a search."""

    role: str = Field(description="Job title as the user described it")
    location: str = Field(description="City, region or country the user asked about")
    seniority: Optional[str] = Field(
        default=None, description="e.g. intern, junior, mid, senior, lead. Null if not stated."
    )
    remote_ok: Optional[bool] = Field(
        default=None, description="True if remote roles are acceptable, False if on-site only, null if unstated."
    )
    currency: Optional[str] = Field(
        default=None, description="ISO 4217 code for salary reporting, e.g. INR, USD, EUR. Null if unstated."
    )
    notes: Optional[str] = Field(default=None, description="Anything else the user said that matters.")


class AmbiguityCheck(BaseModel):
    """Output of the intake call: is the request clear enough to search?"""

    is_ambiguous: bool = Field(
        description="True when a wrong guess would send the search in a different direction."
    )
    reason: str = Field(description="One sentence explaining the decision.")
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 questions when ambiguous, each answerable in one short sentence. Empty when clear.",
    )

    @field_validator("questions")
    @classmethod
    def _max_three(cls, value: list[str]) -> list[str]:
        return value[:3]


class QAPair(BaseModel):
    question: str
    answer: str


# ---------------------------------------------------------------------------
# Step 3: search plan
# ---------------------------------------------------------------------------
class SearchPlan(BaseModel):
    """A small, auditable plan. The graph, not the model, decides when to widen it."""

    title_variants: list[str] = Field(description="1 to 4 search titles, most specific first")
    location: str = Field(description="Location string to send to the jobs API")
    date_window_days: int = Field(default=45, ge=1, le=365, description="How far back to look")
    target_postings: int = Field(default=40, ge=5, le=400)
    min_postings: int = Field(
        default=12, ge=1, le=200, description="Below this the graph widens the search and fetches again"
    )
    rationale: str = Field(description="One or two sentences on why these titles and this window")

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, value: list[str]) -> list[str]:
        cleaned = [t.strip() for t in value if t and t.strip()]
        if not cleaned:
            raise ValueError("title_variants cannot be empty")
        return cleaned[:4]


class PlanDecision(BaseModel):
    """Answer to the optional second pause: approve or edit the plan."""

    approved: bool
    edited_plan: Optional[SearchPlan] = None
    comment: Optional[str] = None


# ---------------------------------------------------------------------------
# Postings and derived stats
# ---------------------------------------------------------------------------
class Salary(BaseModel):
    """One normalised salary figure. Annualised, single currency, with its provenance."""

    min: Optional[float] = None
    max: Optional[float] = None
    currency: str
    period: Period = "unknown"
    annual_min: Optional[float] = None
    annual_max: Optional[float] = None
    source_text: str = ""
    annualised: bool = False


class Posting(BaseModel):
    provider: str
    provider_id: str
    title: str
    company: str
    location_raw: str = ""
    city: Optional[str] = None
    country: Optional[str] = None
    workplace: Optional[str] = None  # remote / hybrid / on_site / None
    posted_at: Optional[str] = None
    url: str = ""
    description: str = ""
    salary_text: Optional[str] = None
    salary: Optional[Salary] = None
    skills: list[str] = Field(default_factory=list)


class SalarySummary(BaseModel):
    currency: str = "unknown"
    period: Literal["year"] = "year"
    disclosed: int = 0
    share_disclosed: float = 0.0
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    excluded_other_currency: int = 0


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class MarketStats(BaseModel):
    """Everything numeric in the brief comes from here. Computed in code, never by the model."""

    n_postings: int = 0
    n_after_location_filter: int = 0
    date_oldest: Optional[str] = None
    date_newest: Optional[str] = None
    n_employers: int = 0
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    workplace_mix: dict[str, int] = Field(default_factory=dict)
    salary: SalarySummary = Field(default_factory=SalarySummary)
    top_skills: list[SkillCount] = Field(default_factory=list)
    seniority_hits: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Step 4 and 5: analysis and the brief
# ---------------------------------------------------------------------------
class BatchObservation(BaseModel):
    """What the model reads out of one batch of postings. Wording only, no arithmetic."""

    batch_index: int = 0
    observations: list[str] = Field(
        default_factory=list,
        description="Up to 5 short factual observations about these postings",
    )
    notable_employers: list[str] = Field(default_factory=list)


class BriefDraft(BaseModel):
    """The model's language, kept inside the numbers the code computed."""

    summary: str = Field(description="2 to 3 sentences on the market for this role and location")
    insight_notes: dict[str, str] = Field(
        default_factory=dict,
        description="Short interpretation per metric key, e.g. {'demand': '...', 'pay': '...', 'skills': '...'}",
    )
    recommended_title: str
    top_skills: list[str] = Field(default_factory=list, description="Skills to lead the job description with")
    outlook_reason: str = Field(description="One sentence justifying the outlook label")


class Insight(BaseModel):
    key: str
    statement: str
    evidence_n: int
    confidence: Confidence


class Recommendation(BaseModel):
    title: str
    salary_band: str
    top_skills: list[str]


class MarketBrief(BaseModel):
    """Step 5 output. Same object is serialised to JSON and rendered to Markdown."""

    request: HiringRequest
    search: dict = Field(default_factory=dict)
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation
    outlook: Outlook
    outlook_reason: str
    run_notes: list[str] = Field(default_factory=list)
    stats: MarketStats = Field(default_factory=MarketStats)


class IntakeResult(BaseModel):
    """One call returns both the parsed request and the ambiguity decision."""

    request: HiringRequest
    check: AmbiguityCheck
