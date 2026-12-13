# Talent Market Scout

Turn a hiring request into a short market brief. The graph asks for missing details, fetches real Workable postings, removes duplicates, and writes a validated JSON brief plus readable Markdown.

```text
start -> intake -> [clarify if needed] -> plan -> [optional review] -> fetch
                                                                      |
                                           [thin and budget left] -> broaden -> fetch
                                                                      |
                           otherwise -> analyze_stats -> analyze_batch -> build_brief -> remember -> end
```

## Run it

Python 3.10+ and internet access are required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m scout 'Data Analyst in Bangalore, India' --save-dir /tmp/scout-clear
python -m scout 'Engineer, Texas' --save-dir /tmp/scout-austin
```

On the second run, answer `Mid-level Software Engineer, 3 to 5 years` and `Austin, Texas` if asked for discipline and city. For a scripted run, add `--answers-file samples/ambiguous_engineer_texas/answers.json` with no model key configured. The CLI saves JSON, Markdown, questions and answers, a transcript, and dedupe evidence. For the local UI, run `streamlit run app.py`.

**Two modes.** With nothing configured, code parses simple input, drives the LangChain jobs tool and renders a template. Workable calls are live in both modes and need no key. To show model-selected tool calls, copy `.env.example` to `.env` and set your own `GROQ_API_KEY`. The model then handles intake, planning and narrative; Python still computes the figures. Run `python -m pytest -q` for offline tests.

## Evidence

- [Clear request](samples/clear_data_analyst_bangalore/transcript.md): skips clarification and shows returned, kept and deduped counts.
- [Ambiguous request](samples/ambiguous_engineer_texas/transcript.md): two questions, same-thread resume, and the tool queries run after the answer.
- [Thin request](samples/thin_technical_writer_coimbatore/transcript.md): two widening attempts, then a brief that flags wider geography and thin evidence.

The clear and Austin briefs use Groq (`openai/gpt-oss-20b`) for schema-validated narrative over live Workable results. The transcripts log when rate limits switched tool selection to the planned-query fallback. The thin example is a live keyless run. Results can change as postings change. A specific city supplied during clarification stays fixed; widening extends only the date window. Samples below six relevant postings get no directional outlook. [Design write-up](WRITEUP.md) and [screen-share rehearsal](REHEARSAL.md).

**Limits:** One board is a sample, not the market. It does not show candidate supply, and sparse pay evidence is not a salary benchmark. The in-memory checkpoint does not survive a restart.
