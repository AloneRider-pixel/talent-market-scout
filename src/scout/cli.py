"""Command line runner.

    python -m scout "Data Analyst in Bangalore"
    python -m scout "Engineer, Texas" --answers-file answers.json --save-dir samples/ambiguous_engineer_texas

The CLI is the honest reference for how the pause works: invoke returns an
interrupt, the script asks the user, then it resumes the same thread with
Command(resume=...).
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .config import settings
from .graph import build_graph
from .state import initial_state


def run(request: str, cfg=None, answers: list[Any] | None = None, interactive: bool = True) -> tuple[dict, list[dict]]:
    """Run the graph to completion, answering any pauses."""
    cfg = cfg or settings()
    graph = build_graph(cfg)
    thread = {"configurable": {"thread_id": f"scout-{uuid.uuid4().hex[:8]}"}}
    result = graph.invoke(initial_state(request, cfg.user_id), thread)

    pauses: list[dict] = []
    pending = list(answers or [])
    while True:
        interrupts = result.get("__interrupt__") or []
        if not interrupts:
            break
        payload = interrupts[0].value
        reply = _answer(payload, pending, interactive)
        pauses.append({"pause": payload, "reply": reply})
        result = graph.invoke(Command(resume=reply), thread)
    return result, pauses


def _answer(payload: dict, pending: list[Any], interactive: bool) -> Any:
    kind = payload.get("type")
    if kind == "clarify":
        questions = payload.get("questions", [])
        if pending:
            given = pending.pop(0)
            if isinstance(given, dict):
                return given
            return [{"question": q, "answer": str(a)} for q, a in zip(questions, given)]
        if not interactive:
            return [{"question": q, "answer": "not answered"} for q in questions]
        print("\nThe agent needs a little more detail:")
        answers = []
        for question in questions:
            print(f"  Q: {question}")
            answers.append({"question": question, "answer": input("  A: ").strip()})
        return answers
    if kind == "plan_review":
        if pending:
            return pending.pop(0)
        if not interactive:
            return {"approved": True}
        print("\nSearch plan:")
        print(json.dumps(payload.get("plan"), indent=2))
        return {"approved": input("Approve this plan? [Y/n] ").strip().lower() not in {"n", "no"}}
    return None


def save_run(result: dict, pauses: list[dict], request: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    brief = result.get("brief", {})
    (directory / "request.txt").write_text(request + "\n", encoding="utf-8")
    (directory / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (directory / "brief.md").write_text(result.get("brief_md", ""), encoding="utf-8")
    questions = [
        {"question": q, "answer": a.get("answer")}
        for pause in pauses
        for q, a in zip(
            (pause["pause"].get("questions") or []),
            pause["reply"] if isinstance(pause["reply"], list) else [],
        )
    ]
    (directory / "questions.json").write_text(
        json.dumps({"pauses": [p["pause"].get("type") for p in pauses], "qa": questions}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    search = brief.get("search") or {}
    (directory / "dedupe.json").write_text(
        json.dumps(search.get("dedupe", {}), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "transcript.md").write_text(_transcript(result, pauses, request), encoding="utf-8")


def _transcript(result: dict, pauses: list[dict], request: str) -> str:
    lines = [f"# Run transcript", "", f"**Request:** {request}", ""]
    if not pauses:
        lines += ["**Pauses:** none. The request was clear enough to search straight away.", ""]
    for index, pause in enumerate(pauses, start=1):
        kind = pause["pause"].get("type")
        lines.append(f"## Pause {index}: {kind}")
        lines.append("")
        if kind == "clarify":
            lines.append(f"_Why:_ {pause['pause'].get('why', '')}")
            lines.append("")
            for qa in pause["reply"] or []:
                lines.append(f"- **Q:** {qa.get('question')}")
                lines.append(f"  **A:** {qa.get('answer')}")
        else:
            lines.append("```json")
            lines.append(json.dumps(pause["pause"].get("plan"), indent=2))
            lines.append("```")
            lines.append(f"Reply: {json.dumps(pause['reply'])}")
        lines.append("")
    brief = result.get("brief", {})
    lines += ["## What the agent did", ""]
    for note in brief.get("run_notes", []):
        lines.append(f"- {note}")
    lines.append("")
    search = brief.get("search") or {}
    dedupe = search.get("dedupe") or {}
    if dedupe:
        lines += [
            "## Duplicates removed",
            "",
            f"{dedupe.get('returned')} postings came back from the API, {dedupe.get('kept')} were kept, "
            f"{dedupe.get('removed')} duplicates were removed.",
            "",
        ]
        examples = dedupe.get("examples") or []
        if examples:
            lines += ["| dropped title | company | city | provider | why |", "| --- | --- | --- | --- | --- |"]
            for row in examples[:5]:
                dropped = row.get("dropped") or {}
                lines.append(
                    f"| {dropped.get('title','')} | {dropped.get('company','')} | {dropped.get('city') or ''} "
                    f"| {dropped.get('provider','')} | {row.get('reason','')} |"
                )
            lines.append("")
    broaden_log = search.get("broaden_log") or []
    lines += ["## Widening", ""]
    if not broaden_log:
        lines += ["The first search returned enough postings, so the search was not widened.", ""]
    else:
        for entry in broaden_log:
            lines.append(
                f"- Attempt {entry.get('attempt')}: {entry.get('postings_before')} relevant postings, below the "
                f"minimum of {entry.get('minimum')}. " + "; ".join(entry.get("changes", [])) + "."
            )
        lines.append("")
        lines.append(f"Widening stopped after {len(broaden_log)} attempt(s); the limit is two.")
        lines.append("")

    queries = search.get("queries", [])
    if queries:
        lines += ["## Tool calls", "", "| provider | query | location | returned |", "| --- | --- | --- | --- |"]
        for row in queries:
            lines.append(
                f"| {row.get('provider')} | {row.get('query')} | {row.get('location')} | {row.get('returned')} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", help='Hiring request, for example "Data Analyst in Bangalore"')
    parser.add_argument("--answers-file", help="JSON file with canned answers for the pauses, for scripted runs")
    parser.add_argument("--save-dir", help="Write request, questions, brief.json, brief.md and transcript.md here")
    parser.add_argument("--review-plan", action="store_true", help="Pause for plan approval before fetching")
    parser.add_argument("--non-interactive", action="store_true", help="Answer pauses with defaults instead of prompting")
    parser.add_argument("--json", action="store_true", help="Print the brief JSON instead of Markdown")
    args = parser.parse_args(argv)

    cfg = settings()
    if args.review_plan:
        cfg.review_plan = True
    canned = json.loads(Path(args.answers_file).read_text(encoding="utf-8")) if args.answers_file else None

    result, pauses = run(args.request, cfg, answers=canned, interactive=not args.non_interactive)
    if args.save_dir:
        save_run(result, pauses, args.request, Path(args.save_dir))

    if args.json:
        print(json.dumps(result.get("brief", {}), indent=2, ensure_ascii=False))
    else:
        print(result.get("brief_md", "No brief produced."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
