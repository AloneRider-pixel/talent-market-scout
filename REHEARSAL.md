# Screen-share rehearsal

From the repo root, using the environment you set up from the README:

```bash
source .venv/bin/activate
export PYTHONPATH=src
python -m scout "ROLE in CITY, COUNTRY" --save-dir /tmp/scout-live
```

Replace `ROLE` and `CITY, COUNTRY` with the interviewer's request. For `Engineer, Texas`, answer the discipline question with `Mid-level Software Engineer, 3 to 5 years` and the location question with `Austin, Texas`. Answer the question actually shown. Open `/tmp/scout-live/transcript.md` to show the pause and tool calls, then `brief.md` to show the result. Configure your own Groq key **before** the call if you intend to demonstrate model-selected tool calls. Don't open `.env` on screen.

| Node | What I would say |
| --- | --- |
| `intake` | I parse the role and place here so the edge can decide whether there's enough to search. |
| `clarify` | I pause before fetching, then resume the same checkpoint and merge the answers into the request. |
| `plan` | I make titles, geography, date window and the minimum explicit so the search can be inspected. |
| `review_plan` | This optional pause shows the plan before fetching; I leave it off unless I want human review. |
| `fetch` | A LangChain tool queries Workable, and I log the queries, dedupe the rows and screen them before counting. |
| `broaden` | If the count is too low, I revise the search and record what changed, at most twice. |
| `analyze_stats` | I compute counts, pay and skills in Python rather than asking the model for arithmetic. |
| `analyze_batch` | I give the model small batches for qualitative reading when configured; keyless runs skip that reading. |
| `build_brief` | I validate one Pydantic brief, then render both formats from it. |
| `remember` | I keep preferences in the graph's in-memory store, which is lost when the process exits. |

If someone asks why pay is missing: "I'd rather say the board did not give me enough pay data than recommend a range from one listing." If asked what changes first: "I'd compare a second job source and measure title matching against labelled examples."
