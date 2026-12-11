"""Markdown rendering of the brief.

The JSON is the machine-readable artefact; this is the version a client success
manager would paste into an email.
"""

from __future__ import annotations

from .models import MarketBrief


def render_markdown(brief: MarketBrief) -> str:
    stats = brief.stats
    lines: list[str] = []
    add = lines.append

    add(f"# Talent market brief: {brief.request.role} in {brief.request.location}")
    add("")
    add(brief.summary)
    add("")

    add("## Insights")
    add("")
    add("| Insight | Confidence | Postings behind it |")
    add("| --- | --- | --- |")
    for insight in brief.insights:
        add(f"| {insight.statement} | {insight.confidence} | {insight.evidence_n} |")
    add("")

    add("## Recommendation")
    add("")
    add(f"- **Title to advertise:** {brief.recommendations.title}")
    add(f"- **Salary band:** {brief.recommendations.salary_band}")
    add(f"- **Skills to lead the job description with:** {', '.join(brief.recommendations.top_skills) or 'not enough data'}")
    add("")

    add("## Hiring outlook")
    add("")
    add(f"**{brief.outlook}.** {brief.outlook_reason}")
    add("")

    add("## Numbers behind the brief")
    add("")
    add(f"- Postings analysed: {stats.n_postings}")
    add(f"- Dropped for being outside the requested location: {stats.n_after_location_filter}")
    if stats.date_oldest and stats.date_newest:
        add(f"- Posting dates: {stats.date_oldest} to {stats.date_newest}")
    if stats.top_employers:
        employers = ", ".join(f"{name} ({count})" for name, count in stats.top_employers[:5])
        add(f"- Top employers: {employers}")
    salary = stats.salary
    if salary.disclosed:
        add(
            f"- Pay disclosed in {salary.disclosed} postings ({round(100 * salary.share_disclosed)}% of {stats.n_postings})"
        )
    else:
        add("- Pay: no posting disclosed a salary")
    if stats.top_skills:
        skills = ", ".join(f"{s.skill} {round(100 * s.share)}%" for s in stats.top_skills)
        add(f"- Most requested skills: {skills}")
    add("")

    add("## Run notes")
    add("")
    for note in brief.run_notes:
        add(f"- {note}")
    add("")
    add("---")
    add("")
    add(
        "_Numbers come from the postings fetched during this run and are computed in code. "
        "Language is written by the model from those numbers. See the README for the method and "
        "the write-up for known limits._"
    )
    return "\n".join(lines)
