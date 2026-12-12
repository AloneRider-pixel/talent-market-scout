# Talent Market Scout Agent

Takes a hiring request ("Data Analyst in Bangalore"), asks the user a question or two
when the request is genuinely ambiguous, searches real job postings through a tool
call, and writes a short structured market brief: how many jobs, what they pay,
which skills employers ask for, and how hard the role looks to fill.

Built with LangGraph and LangChain. Every number in the brief is computed in Python
from the postings that were fetched. The model writes sentences around those numbers;
it never produces one.

![The Talent Market Scout graph: intake, an optional clarifying pause, plan, fetch, a broaden loop when postings are too few, then Python-computed statistics and the brief](docs/graph.svg)

## What it produces

Two artefacts from one run: `brief.json` (Pydantic model, same shape every time) and
`brief.md` (the version a recruiter would paste into an email). Both are in
[`samples/`](samples/), from two real runs:

| Sample | Request | What it shows |
| --- | --- | --- |
| [`clear_data_analyst_bangalore`](samples/clear_data_analyst_bangalore) | Data Analyst in Bangalore, India | Clear request, no pause, straight to a brief |
| [`ambiguous_engineer_texas`](samples/ambiguous_engineer_texas) | Engineer, Texas | The clarifying pause: 2 questions, then resume on the same thread |

Each sample folder holds `request.txt`, `questions.json`, `brief.json`, `brief.md`
and `transcript.md` (what was asked, what was answered, which tool calls ran).

## The graph

```
START -> intake --(ambiguous?)--> clarify --+
              |                             |
              +--(clear)--> plan --(review?)--> review_plan --+
                                |                             |
                                +-------------------> fetch <---+
                                                        |
                                              (too few postings and
                                               fewer than 2 widenings)
                                                        v
                                                     broaden --> fetch
                                                        |
                                              (enough, or budget spent)
                                                        v
                            analyze_stats --Send x N--> analyze_batch --> build_brief --> remember -> END
```

| Node | What it does | Why it is a separate node |
| --- | --- | --- |
| `intake` | One structured call: parse the request, decide whether it is ambiguous, write the questions | The pause decision is data in state, so the edge can route on it |
| `clarify` | `interrupt()` with 1 to 3 questions, then merge the answers with a second structured call | Keeps the pause in one place and the merge out of regexes |
| `plan` | Structured `SearchPlan`: title variants, location, date window, target count | The plan is reviewable and diffable before any fetching |
| `review_plan` | Optional second pause, off by default, on with `SCOUT_REVIEW_PLAN=true` | A human can edit the plan before the agent spends tool calls |
| `fetch` | Binds the jobs tool to the model and runs a bounded tool-calling loop, then dedupes | Tool choice belongs to the model; the round budget belongs to the graph |
| `broaden` | One revision of the plan when postings are thin, with a deterministic fallback | The retry budget is enforced by the edge, not requested in a prompt |
| `analyze_stats` | Pure Python: relevance filter, date window, location filter, pay statistics, skill counts | Numbers must be reproducible and testable without a model |
| `analyze_batch` | One LLM call per batch of postings, fan out with `Send` | Keeps every prompt inside the context window |
| `build_brief` | Rules decide confidence and outlook, the model writes prose inside them, Pydantic assembles | Separates judgement (rules) from language (model) |
| `remember` | Writes currency and last search to a LangGraph `Store` | Stretch goal: the next run needs fewer questions |

### State

One `TypedDict` in [`src/scout/state.py`](src/scout/state.py), one owner per field:

| Field | Written by | Holds |
| --- | --- | --- |
| `request_raw` | caller | What the user typed |
| `request` | intake, clarify | `HiringRequest`: role, location, seniority, remote flag, currency |
| `ambiguity`, `questions` | intake | The decision and the questions to ask |
| `answers`, `assumptions` | clarify | Question/answer pairs, and anything vague that was recorded rather than guessed |
| `plan`, `plan_approved` | plan, review_plan, broaden | `SearchPlan` |
| `broaden_rounds` | broaden | How many times the search was widened (max 2) |
| `postings` | fetch | Deduped, normalised postings |
| `queries`, `provider_errors` | fetch | One row per tool call, and provider failures |
| `postings_analysed`, `stats` | analyze_stats | The postings that survived the filters, and `MarketStats` |
| `batch_observations` | analyze_batch | Appended by every parallel batch (`operator.add`) |
| `brief`, `brief_md` | build_brief | `MarketBrief` and its Markdown |
| `run_notes` | most nodes | Appended (`operator.add`); becomes the brief's run notes |

### The two routing decisions

Both are conditional edges, so the routing is visible in the graph rather than buried
in a prompt:

* `intake -> clarify | plan`: ambiguous and no answers yet means ask.
* `fetch -> broaden | analyze_stats`: fewer than `plan.min_postings` and fewer than two
  widenings used means widen; otherwise carry on and say so in the brief.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY (free tier is enough)
export PYTHONPATH=src

python -m scout "Data Analyst in Bangalore, India"        # interactive
python -m scout "Engineer, Texas"                          # will pause and ask
streamlit run app.py                                       # same graph, with a UI
```

Scripted runs (what produced the samples):

```bash
python -m scout "Data Analyst in Bangalore, India" \
  --non-interactive --save-dir samples/clear_data_analyst_bangalore

python -m scout "Engineer, Texas" \
  --answers-file answers.json --save-dir samples/ambiguous_engineer_texas
```

`answers.json` is a list of lists, one list of answers per pause:

```json
[["Software engineering, mainly backend.", "Austin, Texas.", "Mid-level."]]
```

## How the pause works

```python
# inside the clarify node
answers = interrupt({"type": "clarify", "questions": questions})

# the caller sees __interrupt__, asks the user, then resumes the same thread
result = graph.invoke(initial_state(request), {"configurable": {"thread_id": tid}})
while result.get("__interrupt__"):
    reply = ask_the_user(result["__interrupt__"][0].value)
    result = graph.invoke(Command(resume=reply), {"configurable": {"thread_id": tid}})
```

`MemorySaver` keeps the paused thread's state, so the resume continues from the same
node with everything the earlier nodes wrote still in place.

## Jobs data

| Provider | Key | Notes |
| --- | --- | --- |
| Workable (`jobs.workable.com/api/v1/jobs`) | none | Default. Public search across companies on Workable, returns city, workplace type and posting date. |
| Adzuna | free key | Optional. Adds salary fields and denser city coverage. Used automatically when `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` are set. |
| Jobicy | none | Implemented, not enabled by default: remote-only postings. |

No paid API, no scraping of sites whose terms forbid it. Salary is extracted from
posting text when the board does not provide it: "12-18 LPA", "Rs 2200000 - Rs 2800000",
"$45 per hour" and "EUR 4,500 per month" all normalise to one annual figure, hourly at
2080 hours and monthly at 12 months. Mixed currencies are not converted; the dominant
currency is reported and the rest are excluded and counted.

## Design decisions worth knowing

* **Numbers are code, language is the model.** `stats.py` produces every figure;
  `build_brief` passes them to the model as JSON and refuses any interpretation that
  contains a digit. If the model returns a salary band, it is ignored in favour of the
  computed one.
* **Confidence is a threshold, not a vibe.** `evidence_n >= 15` is high, `>= 6` medium,
  below that low. The threshold is one constant in `stats.py`.
* **Outlook is a rule.** Posting volume and the share of senior titles decide
  Favourable, Competitive or Hard to fill. The model only writes the one-line reason.
* **Relevance is filtered on the title.** A "Data Analyst" search also returns marketing
  directors because the board matches the words somewhere in the description. Counting
  those put a 58 LPA median into a first draft, so postings are kept only when the title
  shares a distinctive word with the role or its variants.
* **Widening is bounded in the graph.** `max_broaden_rounds` is a setting, the edge
  enforces it, and the deterministic fallback widens the date window and drops the city
  if the model's revision is a no-op.
* **Structured output uses JSON schema mode.** On Groq, tool-calling structured output
  fails when a small model answers in prose instead of calling the tool. `json_schema`
  mode makes the shape part of the request.

## Known limitations

* **Thin samples.** Workable returns 10 to 70 relevant postings for a city-level query,
  so most briefs sit at medium confidence. Adzuna keys roughly double the volume.
* **Pay disclosure is low.** A minority of postings state a salary, so the pay section
  is often one or two data points. The brief says so rather than inventing a range.
* **Location is city or country, not commute distance.** A "Bangalore" search keeps
  Bengaluru rows via an alias table, but a posting in Mysore is not "near Bangalore".
* **Seniority and currency are taken from what the user said.** If the user gives
  neither, the search is broad and the brief says so.
* **Talent supply is not observable.** The outlook reads demand from postings; it
  cannot see how many candidates exist.
* **The dedupe key is company + title + city.** Two genuinely different roles with the
  same title at the same company collapse into one.
* **Not deployed, not multi-user, no database.** `MemorySaver` and `InMemoryStore` are
  in-process; a restart loses the paused threads.

## Tests

```bash
pip install -r requirements.txt
pytest -q      # 18 tests, no network and no model needed
```

`tests/test_graph.py` runs the whole graph with a fake model and a fake jobs tool. It
covers the clear path, the clarifying pause and resume, the plan-review pause, and the
widening budget stopping at two attempts.

## Layout

```
src/scout/
  graph.py      graph assembly: nodes, edges, conditional edges
  nodes.py      one function per node
  state.py      the typed state and its field owners
  models.py     Pydantic models: LLM schemas and data shapes
  prompts.py    every prompt in one file
  jobs_api.py   providers, normalisation, the @tool wrapper
  normalize.py  salary parsing, skill aliases, dedupe, location matching
  stats.py      deterministic statistics, confidence and outlook rules
  render.py     Markdown brief
  llm.py        provider selection, structured output with retries
  cli.py        command line runner with pause handling
app.py          Streamlit UI over the same graph
tests/          unit tests plus an end-to-end graph test with a fake model
samples/        two real runs
```
