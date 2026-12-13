"""Every prompt in one file, so the wording can be reviewed and diffed."""

from __future__ import annotations

from .models import HiringRequest, MarketStats, SearchPlan

INTAKE_SYSTEM = """You read a hiring request for a talent market study.

Decide whether the request can be searched as it stands.

Mark it ambiguous when a wrong guess would send the search somewhere different:
"Engineer" (software, civil, mechanical), "Texas" (state or one city), a title
that names a level but no discipline, or a location that is a whole country when
the user probably means one city. Do not ask about anything you can reasonably
default: a missing salary currency, a missing date window, or a missing
seniority level when the title already implies one.

When ambiguous, ask at most 3 questions, each answerable in one short sentence,
each one changing the search if answered differently. When clear, return no
questions.

Also fill the request fields with what the user actually said. Use null for
anything they did not say. Do not invent a location, a seniority level or a
currency."""

INTAKE_USER = """Hiring request: {request}

Known user preferences from earlier runs: {preferences}"""

MERGE_SYSTEM = """You fold a user's answers to clarifying questions into a hiring request.

Rules:
- Keep every field the user did not contradict.
- Use the answer to fill or replace a field. "Software engineer" replaces
  "Engineer". "Austin" replaces "Texas" only if the answer says the city.
- If an answer is vague or off topic, leave the field as it was and record the
  vague answer in notes. Never invent a value to look complete.
- Currency is an ISO code (INR, USD, EUR, GBP)."""

MERGE_USER = """Current request:
{request}

Questions and answers:
{qa}"""

PLAN_SYSTEM = """You plan one job-board search for a talent market study.

Return:
- title_variants: 1 to 4 realistic job titles an employer would post. Most
  specific first. Include close synonyms only when they would find different
  postings ("Data Analyst" and "Business Intelligence Analyst"), not spelling
  variants of the same title.
- location: the location string for the API. City and country when known
  ("Bangalore, India"), otherwise the region the user gave.
- date_window_days: how far back to look. 30 to 60 days for most roles.
- target_postings: how many postings you want (20 to 100 for a normal brief).
- min_postings: below this the search is too thin to describe a market. 10 to 15
  for a city, higher for a country.
- rationale: two sentences at most.

The graph enforces the retry budget; you only describe the search."""

PLAN_USER = """Request:
{request}

Answers already given:
{qa}"""

BROADEN_SYSTEM = """The first search came back thin. Widen it once.

Ways to widen, in order of preference:
1. Drop the city and keep the country, or keep the city and add nearby ones.
2. Add one broader title ("Data Analyst" -> "Analyst", "Business Analyst").
3. Extend date_window_days (up to 180).
4. Raise target_postings so the API pages further.

Change one or two things, not everything: the next attempt has to stay
recognisably the same search. Say what you changed and why in rationale."""

BROADEN_USER = """Request:
{request}

Plan that came back thin:
{plan}

Postings found so far: {found}
Attempt: {attempt} of {budget}"""

BATCH_SYSTEM = """You are reading a batch of job postings to describe what employers are asking for.

Report only what is visible in the postings. No numbers, no market commentary,
no advice. Each observation is one short sentence that a recruiter would agree
with after reading the same postings. Say when the batch is too small or too
mixed to support an observation.

Do not restate the job titles as observations. Notice patterns: seniority mix,
domain language, tool combinations, unusual requirements, contract versus
permanent, on-site versus remote."""

BATCH_USER = """Role and location being studied: {role} in {location}

Postings in this batch:
{postings}"""

BRIEF_SYSTEM = """You write the narrative of a talent market brief for a client success manager.

You are given computed statistics and short observations from reading the postings.
The statistics are the only source of numbers. Rules:

- Never state a number that is not in the statistics. Do not estimate, round from
  memory, or add a range the statistics do not contain.
- summary: 2 to 3 sentences on the market for this role and location. Use at least
  one number from the statistics. If you mention the time span, use the exact date
  range from the statistics, never a phrase like "over the past month".
- insight_notes: one short sentence per key you are given, interpreting that metric.
  Do not repeat the number, explain what it means for someone hiring.
- recommended_title: one title to advertise, close to what employers actually post.
- recommended_salary_band: copy the computed band. If no band was computed, say
  "No salary band available" and recommend asking candidates directly.
- top_skills: 3 to 5 skills, each one from the computed skill list, ordered by how
  often employers ask for them.
- If pay is disclosed in fewer than 3 postings, do not call it a median and do not
  describe it as strong, competitive or above market. Say that one or two postings
  disclosed pay and leave it there.
- outlook_reason: one sentence that justifies the outlook label you are given, using the\n  posting count and the share of senior titles. Do not contradict the label.

Write plainly. Describe the sample, not total market demand. Say postings were returned or analysed, not that the whole market posted that many. No hype, no adjectives that the data does not support. If fewer
than 20 postings were analysed, do not call demand strong, high or robust: say the
sample is small and what it shows."""

BRIEF_USER = """Role and location: {role} in {location}

Computed statistics (the only numbers you may use):
{stats}

Observations from reading the postings:
{observations}

Insight keys to interpret: {keys}
Outlook label decided by the rules: {outlook}

Request details, including anything the user told us:
{request}"""

TOOL_SYSTEM = """You are gathering job postings for a talent market study.

You have one tool, search_jobs(role, location, limit). Use it. Do not answer from
memory and do not describe postings you have not fetched.

Search the title variants in the plan. Put every tool call you need in one reply
rather than one per turn: they run in parallel and it keeps the run fast. Use the
plan's location, and a limit that matches the target number of postings. You may
make up to {max_calls} tool calls in total.

When you have made the calls you need, stop calling tools and reply with one
short sentence saying what you searched."""


def postings_block(postings: list) -> str:
    """Compact posting text for a batch prompt. Titles, companies, pay, and a description slice."""
    lines = []
    for index, posting in enumerate(postings, start=1):
        pay = posting.salary.source_text if posting.salary else "no pay stated"
        lines.append(
            f"{index}. {posting.title} at {posting.company} "
            f"({posting.city or posting.location_raw or 'location unstated'}, "
            f"{posting.workplace or 'workplace unstated'}, posted {str(posting.posted_at)[:10]}). "
            f"Pay: {pay}. {(posting.description or '')[:420]}"
        )
    return "\n".join(lines)


def stats_block(stats: MarketStats, extra: dict | None = None) -> str:
    payload = {
        "postings_analysed": stats.n_postings,
        "date_range": [stats.date_oldest, stats.date_newest],
        "employers": stats.top_employers,
        "workplace_mix": stats.workplace_mix,
        "salary": stats.salary.model_dump(),
        "top_skills": [s.model_dump() for s in stats.top_skills],
        "senior_titles": stats.seniority_hits,
    }
    if extra:
        payload.update(extra)
    import json

    return json.dumps(payload, indent=2, ensure_ascii=False)


def request_block(request: HiringRequest) -> str:
    return request.model_dump_json(indent=2)


def plan_block(plan: SearchPlan) -> str:
    return plan.model_dump_json(indent=2)
