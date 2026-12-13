"""Jobs API clients, exposed to the model as a LangChain tool.

Providers
---------
workable  Public, keyless, and location aware (jobs.workable.com/api/v1/jobs).
          This is the default source and the one the sample runs use.
adzuna    Optional. Free key from developer.adzuna.com; adds salary fields and
          denser city coverage. Enabled when ADZUNA_APP_ID and ADZUNA_APP_KEY are set.
jobicy    Optional secondary, keyless, remote-only postings with occasional salary fields.

No provider needs a paid key, and no site is scraped.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable

from langchain_core.tools import tool

from .models import Posting
from .normalize import clean_text, extract_skills, parse_salary

USER_AGENT = "talent-market-scout/1.0 (assessment project)"
TIMEOUT_SECONDS = 20
MAX_ATTEMPTS = 3


class ProviderError(RuntimeError):
    """Raised when a provider fails after retries."""


def _http_json(url: str, params: dict[str, Any] | None = None) -> dict:
    """GET a JSON document with bounded retries on rate limits, 5xx and timeouts."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_ATTEMPTS:
                time.sleep(1.5 * attempt)
                continue
            raise ProviderError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < MAX_ATTEMPTS:
                time.sleep(1.5 * attempt)
                continue
            raise ProviderError(f"{type(exc).__name__} from {urllib.parse.urlsplit(url).netloc}") from exc
    raise ProviderError(str(last_error))


# ---------------------------------------------------------------------------
# Workable
# ---------------------------------------------------------------------------
def fetch_workable(query: str, location: str, limit: int) -> list[Posting]:
    """Public Workable job search. Returns at most `limit` postings."""
    postings: list[Posting] = []
    token: str | None = None
    for _ in range(10):  # 10 pages of 20 is 200 postings, the brief's batching threshold
        params = {"query": query, "location": location}
        if token:
            params["pageToken"] = token
        payload = _http_json("https://jobs.workable.com/api/v1/jobs", params)
        for item in payload.get("jobs", []):
            postings.append(_workable_posting(item))
            if len(postings) >= limit:
                return postings
        token = payload.get("nextPageToken")
        if not token:
            break
    return postings


def _workable_posting(item: dict) -> Posting:
    loc = item.get("location") or {}
    locations = item.get("locations") or []
    description = clean_text(
        " ".join(
            filter(
                None,
                [
                    item.get("description") or "",
                    item.get("requirementsSection") or "",
                    item.get("benefitsSection") or "",
                ],
            )
        )
    )
    salary_text = None
    for field in ("salary", "compensation"):
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            salary_text = value
            break
    salary = parse_salary(salary_text) if salary_text else parse_salary(_salary_window(description))
    return Posting(
        provider="workable",
        provider_id=str(item.get("id") or item.get("shortcode") or ""),
        title=(item.get("title") or "").strip(),
        company=((item.get("company") or {}).get("title") or "").strip(),
        location_raw=", ".join(str(x) for x in locations if x and x != "TELECOMMUTE"),
        city=loc.get("city") or None,
        country=loc.get("countryName") or None,
        workplace=(item.get("workplace") or None),
        posted_at=item.get("created") or item.get("updated"),
        url=item.get("url") or "",
        description=description,
        salary_text=salary_text,
        salary=salary,
        skills=extract_skills(f"{item.get('title','')} {description}"),
    )


def _salary_window(description: str, width: int = 160) -> str:
    """Grab the sentence around the first currency symbol or 'LPA' in a description."""
    lowered = description.lower()
    for marker in ("₹", "lpa", "per annum", "usd", "salary", "ctc", "compensation"):
        index = lowered.find(marker)
        if index != -1:
            start = max(0, index - width)
            return description[start : index + width]
    return ""


# ---------------------------------------------------------------------------
# Adzuna (optional, free key)
# ---------------------------------------------------------------------------
ADZUNA_COUNTRY = {"india": "in", "united states": "us", "usa": "us", "united kingdom": "gb", "uk": "gb",
                  "germany": "de", "canada": "ca", "australia": "au", "singapore": "sg", "netherlands": "nl"}


def fetch_adzuna(query: str, location: str, limit: int) -> list[Posting]:
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise ProviderError("Adzuna keys not configured")
    country = "in"
    for name, code in ADZUNA_COUNTRY.items():
        if name in location.lower():
            country = code
            break
    payload = _http_json(
        f"https://api.adzuna.com/v1/api/jobs/{country}/search/1",
        {
            "app_id": app_id,
            "app_key": app_key,
            "what": query,
            "where": location,
            "results_per_page": min(limit, 50),
            "content-type": "application/json",
        },
    )
    postings = []
    for item in payload.get("results", []):
        description = clean_text(item.get("description") or "")
        salary = None
        if item.get("salary_min") or item.get("salary_max"):
            salary = parse_salary(f"{item.get('salary_min') or ''} - {item.get('salary_max') or ''} per year")
        postings.append(
            Posting(
                provider="adzuna",
                provider_id=str(item.get("id") or ""),
                title=(item.get("title") or "").strip(),
                company=((item.get("company") or {}).get("display_name") or "").strip(),
                location_raw=((item.get("location") or {}).get("display_name") or ""),
                city=((item.get("location") or {}).get("area") or [None])[-1] if item.get("location") else None,
                country=country.upper(),
                workplace=None,
                posted_at=item.get("created"),
                url=item.get("redirect_url") or "",
                description=description,
                salary_text=None,
                salary=salary,
                skills=extract_skills(f"{item.get('title','')} {description}"),
            )
        )
    return postings


# ---------------------------------------------------------------------------
# Jobicy (optional secondary, keyless, remote only)
# ---------------------------------------------------------------------------
def fetch_jobicy(query: str, location: str, limit: int) -> list[Posting]:
    payload = _http_json("https://jobicy.com/api/v2/remote-jobs", {"count": min(limit, 50), "tag": query})
    postings = []
    for item in payload.get("jobs", []):
        description = clean_text(item.get("jobDescription") or item.get("jobExcerpt") or "")
        salary = None
        if item.get("annualSalaryMin") or item.get("annualSalaryMax"):
            salary = parse_salary(
                f"{item.get('salaryCurrency') or 'USD'} {item.get('annualSalaryMin') or ''} - "
                f"{item.get('annualSalaryMax') or ''} per year"
            )
        postings.append(
            Posting(
                provider="jobicy",
                provider_id=str(item.get("id") or ""),
                title=(item.get("jobTitle") or "").strip(),
                company=(item.get("companyName") or "").strip(),
                location_raw=item.get("jobGeo") or "Remote",
                city=None,
                country=None,
                workplace="remote",
                posted_at=item.get("pubDate"),
                url=item.get("url") or "",
                description=description,
                salary_text=None,
                salary=salary,
                skills=extract_skills(f"{item.get('jobTitle','')} {description}"),
            )
        )
    return postings


PROVIDERS: dict[str, Callable[[str, str, int], list[Posting]]] = {
    "workable": fetch_workable,
    "jobicy": fetch_jobicy,
    "adzuna": fetch_adzuna,
}


def search(
    role: str,
    location: str,
    limit: int = 40,
    providers: Iterable[str] = ("workable", "adzuna"),
) -> tuple[list[Posting], list[dict], list[str]]:
    """Fan out across providers. Returns (postings, query log, errors)."""
    collected: list[Posting] = []
    log: list[dict] = []
    errors: list[str] = []
    for name in providers:
        fetcher = PROVIDERS.get(name)
        if fetcher is None:
            continue
        try:
            found = fetcher(role, location, limit)
            collected.extend(found)
            log.append({"provider": name, "query": role, "location": location, "returned": len(found)})
        except ProviderError as exc:
            errors.append(f"{name}: {exc}")
            log.append({"provider": name, "query": role, "location": location, "returned": 0, "error": str(exc)})
    return collected, log, errors


def build_search_tool(collector: list[Posting], provider_names: tuple[str, ...] = ("workable", "adzuna")):
    """Wrap `search` as a LangChain tool.

    The tool returns a compact summary to the model (titles, companies, counts)
    to keep the prompt small. Full postings go into `collector`, which the fetch
    node owns, so nothing the model sees has to be re-parsed.
    """

    @tool
    def search_jobs(role: str, location: str, limit: int = 40) -> str:
        """Search live job postings for one job title in one location.

        Args:
            role: Job title to search for, for example "Data Analyst".
            location: City and country, for example "Bangalore, India".
            limit: Maximum postings to return for this query (5 to 200).
        """
        limit = max(5, min(int(limit), 200))
        # A model sometimes joins the plan's titles with OR. The board does not
        # understand OR, so run one search per title instead of one bad search.
        titles = [t.strip() for t in role.replace(" OR ", " or ").split(" or ") if t.strip()][:4] or [role]
        postings, log, errors = [], [], []
        for title in titles:
            found, rows, problems = search(title, location, limit, provider_names)
            postings.extend(found)
            log.extend(rows)
            errors.extend(problems)
        collector.extend(postings)
        summary = {
            "returned": len(postings),
            "providers": log,
            "errors": errors,
            "queries": [row.get("query") for row in log],
            "sample": [
                {
                    "title": p.title,
                    "company": p.company,
                    "city": p.city,
                    "workplace": p.workplace,
                    "posted_at": p.posted_at,
                }
                for p in postings[:8]
            ],
        }
        return json.dumps(summary, ensure_ascii=False)
    return search_jobs
