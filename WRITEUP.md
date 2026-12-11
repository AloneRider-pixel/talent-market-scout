# Write-up: Talent Market Scout Agent

## Architecture

The agent is one LangGraph `StateGraph` with ten nodes and one typed state
(`src/scout/state.py`). I kept it flat on purpose: a linear spine
(`intake -> plan -> fetch -> analyze_stats -> build_brief`) with two conditional
edges that do the actual deciding.

`intake` makes one structured call that both parses the request and decides
whether it is ambiguous. Keeping those together means the routing edge reads a
field in state (`ambiguity.is_ambiguous`) instead of a decision the model made in
prose. `plan` produces a small, reviewable `SearchPlan`: up to four title
variants, a location, a date window, a target count and a minimum count. The
minimum is what the second conditional edge tests, so "too few postings" is a
number in state, not a judgement call inside a prompt.

`fetch` binds the jobs API to the model as a `@tool` and lets the model choose the
calls, inside a fixed budget of tool rounds. Everything the tool returns goes into
a collector the node owns; the model only sees a compact summary, so the postings
are never re-parsed out of the conversation. `analyze_stats` is pure Python and
produces every number in the brief. `analyze_batch` fans out with the `Send` API,
one call per batch of postings, and appends observations to state through an
`operator.add` reducer. `build_brief` assembles the Pydantic `MarketBrief`, and
`remember` writes the currency and last search to a LangGraph `Store`.

The split that matters: **the rules decide, the model writes.** Confidence tags
come from evidence counts (`>= 15` high, `>= 6` medium, else low). The outlook
label comes from posting volume and the share of senior titles. The salary band
comes from the computed quartiles. The model's job is the summary, one
interpretation per metric, a recommended title and the outlook reason. Any
interpretation that contains a digit is dropped before it reaches the brief,
because a number in a sentence is a number nobody checked.

## Human in the loop

`clarify` calls `interrupt()` with one to three questions and returns nothing
until the caller resumes. The caller (CLI, Streamlit, or a test) sees
`__interrupt__`, asks the user, and calls `graph.invoke(Command(resume=...))` on
the same `thread_id`. `MemorySaver` restores the state at the paused node, so the
resume continues from the same point with the parsed request, the ambiguity
decision and the questions still in place. The answers are merged into the request
by a second structured call rather than by parsing free text, and anything vague
is recorded as an assumption instead of being guessed into a field.

The second pause (`review_plan`) is the same mechanism in a different place: the
plan is shown before any fetching and can be approved or replaced. It is off by
default because most requests do not need it, and on with `SCOUT_REVIEW_PLAN=true`
or the toggle in the Streamlit app.

## Failure modes

These are the ways it goes wrong today.

* **Thin evidence reads like a finding.** A city-level search returns ten to
  twenty postings. The brief labels that medium confidence, but "12 postings" is a
  weak basis for a market view, and a reader who skips the confidence column will
  over-read it.
* **Pay is mostly absent.** Few postings disclose salary, so the compensation
  section is often one or two data points. The brief says so, but a single
  disclosed salary is not a market rate.
* **Salary parsing is heuristic.** "12-18 LPA", "Rs 2200000 - Rs 2800000" and
  "$45 per hour" parse correctly; a bonus split across a range, equity, or a
  currency written as a word can be missed or misread. Missed is the common case,
  which biases the disclosed share down rather than inventing a number.
* **Title-based relevance is blunt.** A posting titled "BI Lead" for a "Data
  Analyst" search is dropped even though it is arguably relevant, and a
  "Data Engineer" posting is kept because it shares the word "data".
* **Dedupe can merge different roles.** Company plus title plus city collapses two
  genuinely different openings at the same company.
* **Location is not distance.** City aliases (Bangalore and Bengaluru) are handled;
  neighbouring cities are not.
* **The outlook is demand-side only.** Postings show hiring, not how many
  candidates exist. A "Favourable" label can simply mean the board is thin.
* **Free-tier rate limits.** The default model runs on Groq's free tier, which is
  token-limited per minute; the retry path keeps a run alive but slows it down, and
  a batch of analysis can come back empty when the limit is hit hard.

## What is next

* Swap the heuristic salary parser for a small extraction step with a schema, and
  keep the heuristic as a cross-check.
* Add Adzuna by default when a key is present, and compare two providers for the
  same query so the brief can say where the postings came from.
* Make confidence a function of both volume and agreement between sources, rather
  than volume alone.
* Persist the checkpointer and store (SQLite or Postgres) so paused threads survive
  a restart and preferences accumulate across users.
* Deploy the Streamlit app so the pause can be demonstrated with a link.
