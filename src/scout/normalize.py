"""Text and number normalisation.

The three jobs here are the ones that decide whether the brief is trustworthy:
turning messy salary strings into one comparable figure, merging skill spelling
variants, and removing the same posting arriving twice from two providers.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, Optional

from .models import Posting, Salary

# ---------------------------------------------------------------------------
# HTML and whitespace
# ---------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_BULLET_RE = re.compile(r"\s*(?:&nbsp;|•|·|\u2022)\s*")


def clean_text(raw: str, limit: int = 6000) -> str:
    """Strip HTML, unescape entities, collapse whitespace, and cap the length."""
    if not raw:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", raw))
    text = _BULLET_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:limit]


# ---------------------------------------------------------------------------
# Salary parsing
# ---------------------------------------------------------------------------
CURRENCY_TOKENS = [
    ("₹", "INR"), ("rs.", "INR"), ("rs", "INR"), ("inr", "INR"),
    ("$", "USD"), ("usd", "USD"), ("us$", "USD"),
    ("€", "EUR"), ("eur", "EUR"),
    ("£", "GBP"), ("gbp", "GBP"),
]

_LPA_RE = re.compile(r"(?P<a>\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(?P<b>\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?)\b", re.I)
_SINGLE_LPA_RE = re.compile(r"(?P<a>\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?)\b", re.I)
_CR_RE = re.compile(r"(?P<a>\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(?P<b>\d+(?:\.\d+)?)\s*(?:cr|crores?)\b", re.I)
_RANGE_RE = re.compile(
    r"(?P<cur>₹|rs\.?|inr|\$|usd|us\$|€|eur|£|gbp)?\s*"
    r"(?P<a>\d[\d,]*(?:\.\d+)?)\s*(?P<ak>k)?\s*(?:-|to|–|—)\s*"
    r"(?P<cur2>₹|rs\.?|inr|\$|usd|us\$|€|eur|£|gbp)?\s*"
    r"(?P<b>\d[\d,]*(?:\.\d+)?)\s*(?P<bk>k)?",
    re.I,
)
_SINGLE_RE = re.compile(
    r"(?P<cur>₹|rs\.?|inr|\$|usd|us\$|€|eur|£|gbp)\s*(?P<a>\d[\d,]*(?:\.\d+)?)\s*(?P<ak>k)?", re.I
)
_PERIOD_PATTERNS = [
    ("hour", re.compile(r"(?:per\s*hour|/\s*h(?:r|our)?\b|hourly|an hour)", re.I)),
    ("month", re.compile(r"(?:per\s*month|/\s*month|monthly|per\s*mth|a month|p\.m\.)", re.I)),
    ("day", re.compile(r"(?:per\s*day|/\s*day|daily|a day)", re.I)),
    ("year", re.compile(r"(?:per\s*annum|/\s*year|per\s*year|annual(?:ly)?|p\.a\.|lpa|ctc|per\s*yr)", re.I)),
]


def _to_currency(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    low = token.lower().replace(" ", "")
    for raw, code in CURRENCY_TOKENS:
        if low == raw or low.startswith(raw):
            return code
    return None


def _num(value: str, k_suffix: Optional[str]) -> float:
    number = float(value.replace(",", ""))
    if k_suffix:
        number *= 1_000
    return number


def detect_period(text: str) -> str:
    for period, pattern in _PERIOD_PATTERNS:
        if pattern.search(text):
            return period
    return "unknown"


def parse_salary(text: Optional[str], default_currency: str = "INR") -> Optional[Salary]:
    """Extract one salary from a free-text field.

    Handles the shapes that actually appear in postings: "12-18 LPA",
    "INR 12,00,000 - 18,00,000 per year", "$90k - $120k", "$45 per hour",
    "EUR 4,500 per month". Returns None when nothing usable is found.
    """
    if not text:
        return None
    snippet = clean_text(text, 400)
    if not snippet:
        return None

    period = detect_period(snippet)
    low = snippet.lower()

    # Indian lakh / crore shorthand first: it carries its own currency and period.
    match = _LPA_RE.search(snippet)
    if match:
        a, b = float(match.group("a")), float(match.group("b"))
        return Salary(min=a * 100_000, max=b * 100_000, currency="INR", period="year",
                      annual_min=a * 100_000, annual_max=b * 100_000, source_text=snippet)
    match = _SINGLE_LPA_RE.search(snippet)
    if match:
        a = float(match.group("a")) * 100_000
        return Salary(min=a, max=None, currency="INR", period="year", annual_min=a, annual_max=None,
                      source_text=snippet)
    match = _CR_RE.search(snippet)
    if match:
        a, b = float(match.group("a")) * 10_000_000, float(match.group("b")) * 10_000_000
        return Salary(min=a, max=b, currency="INR", period="year", annual_min=a, annual_max=b,
                      source_text=snippet)

    match = _RANGE_RE.search(snippet)
    if match:
        currency = _to_currency(match.group("cur")) or _to_currency(match.group("cur2"))
        if not currency:
            currency = default_currency if ("₹" in snippet or "lpa" in low) else "USD"
        a = _num(match.group("a"), match.group("ak"))
        b = _num(match.group("b"), match.group("bk"))
        if 0 < a <= b:
            salary = Salary(min=a, max=b, currency=currency, period=period, source_text=snippet)
            return annualise(salary)

    match = _SINGLE_RE.search(snippet)
    if match:
        currency = _to_currency(match.group("cur")) or default_currency
        a = _num(match.group("a"), match.group("ak"))
        if a > 0:
            salary = Salary(min=a, max=None, currency=currency, period=period, source_text=snippet)
            return annualise(salary)
    return None


HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260


def annualise(salary: Salary) -> Salary:
    """Convert to a yearly figure so hourly and annual postings can be compared."""
    factor = {"year": 1, "month": 12, "day": DAYS_PER_YEAR, "hour": HOURS_PER_YEAR}.get(salary.period)
    if factor is None:
        return salary
    salary.annual_min = None if salary.min is None else salary.min * factor
    salary.annual_max = None if salary.max is None else salary.max * factor
    salary.annualised = salary.period != "year"
    return salary


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
# One canonical spelling per skill, with the variants seen in real postings.
# Soft skills such as communication are left out on purpose: nearly every posting
# mentions them, so they do not separate one role from another.
SKILL_ALIASES: dict[str, list[str]] = {
    "SQL": ["sql"],
    "Python": ["python"],
    "R": ["r programming", "rstudio"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "power-bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker", "looker studio", "google data studio"],
    "PostgreSQL": ["postgres", "postgresql"],
    "MySQL": ["mysql"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],
    "Redshift": ["redshift"],
    "dbt": ["dbt"],
    "Airflow": ["airflow", "apache airflow"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Machine Learning": ["machine learning", "ml models"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "A/B Testing": ["a/b testing", "ab testing", "a-b testing", "experimentation"],
    "Data Visualisation": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "ETL": ["etl", "elt", "data pipelines", "data pipeline"],
    "Data Warehousing": ["data warehouse", "data warehousing"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs"],
    "Go": ["golang"],
    "Scala": ["scala"],
    "Salesforce": ["salesforce"],
    "HubSpot": ["hubspot"],
    "Google Analytics": ["google analytics", "ga4"],
    "SEO": ["seo", "search engine optimization", "search engine optimisation"],
}


def _alias_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for canonical, aliases in SKILL_ALIASES.items():
        for alias in sorted(set(aliases + [canonical.lower()]), key=len, reverse=True):
            patterns.append((canonical, re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", re.I)))
    return patterns


_ALIAS_PATTERNS = _alias_patterns()


def extract_skills(text: str) -> list[str]:
    """Return canonical skill names found in a posting, each counted once."""
    if not text:
        return []
    haystack = text.lower()
    found: list[str] = []
    for canonical, pattern in _ALIAS_PATTERNS:
        if canonical in found:
            continue
        if pattern.search(haystack):
            found.append(canonical)
    return sorted(found)


# ---------------------------------------------------------------------------
# Location matching
# ---------------------------------------------------------------------------
REMOTE_WORDS = {"remote", "telecommute", "anywhere", "worldwide", "distributed"}

# The same city is spelled two ways often enough that a strict string match
# throws away good postings: a "Bangalore" search returns "Bengaluru" rows.
CITY_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bengaluru", "bengalooru"),
    "bengaluru": ("bangalore", "bengalooru"),
    "mumbai": ("bombay", "navi mumbai"),
    "chennai": ("madras",),
    "kolkata": ("calcutta",),
    "kochi": ("cochin", "ernakulam"),
    "gurugram": ("gurgaon",),
    "gurgaon": ("gurugram",),
    "new delhi": ("delhi", "ncr", "gurugram", "noida"),
    "delhi": ("new delhi", "ncr"),
    "hyderabad": ("secunderabad", "hitech city", "gachibowli"),
    "new york": ("nyc", "new york city", "manhattan", "brooklyn"),
    "san francisco": ("sf", "bay area", "south san francisco"),
    "washington": ("washington dc", "dc"),
}


def city_variants(city: str) -> set[str]:
    """Every spelling of a city that should count as a match."""
    city = (city or "").strip().lower()
    variants = {city} if city else set()
    variants |= set(CITY_ALIASES.get(city, ()))
    return {v for v in variants if v}


def split_location(plan_location: str) -> tuple[str, str]:
    """'Bangalore, India' -> ('bangalore', 'india')."""
    parts = [p.strip().lower() for p in plan_location.split(",") if p.strip()]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[-1]


def location_match(posting: Posting, plan_location: str) -> str:
    """Classify how well a posting matches the requested location.

    city: the posting names the requested city
    country: same country, different city
    remote: no location, or remote-eligible
    other: a different country
    """
    city, country = split_location(plan_location)
    haystack = " ".join(
        filter(None, [posting.location_raw or "", posting.city or "", posting.country or ""])
    ).lower()
    workplace = (posting.workplace or "").lower()

    if city and any(variant in haystack for variant in city_variants(city)):
        return "city"
    if workplace in REMOTE_WORDS or any(word in haystack for word in REMOTE_WORDS):
        return "remote"
    if country and country in haystack:
        return "country"
    if not haystack.strip():
        return "remote"
    return "other"


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _slug(value: str) -> str:
    return _NON_ALNUM.sub("-", (value or "").lower()).strip("-")


def posting_key(posting: Posting) -> str:
    """Company plus normalised title plus city. The same role reposted by a
    provider under a different id still collapses to one key."""
    return "|".join([_slug(posting.company), _slug(posting.title), _slug(posting.city or "")])


def dedupe(postings: Iterable[Posting]) -> tuple[list[Posting], list[dict]]:
    """Drop duplicates, preferring the copy that carries salary information.

    Returns the kept postings and one record per dropped copy, so a run can show
    what it removed instead of only how many.
    """
    seen: dict[str, Posting] = {}
    seen_urls: set[str] = set()
    removed: list[dict] = []
    for posting in postings:
        key = posting_key(posting)
        url = (posting.url or "").split("?")[0]
        if url and url in seen_urls:
            removed.append(_duplicate_record(posting, key, "same url"))
            continue
        if key in seen:
            kept = seen[key]
            replaced = kept.salary is None and posting.salary is not None
            if replaced:
                # The copy that loses is the one without pay, not the one arriving.
                removed.append(_duplicate_record(kept, key, "kept the copy with pay"))
                seen[key] = posting
                if url:
                    seen_urls.add(url)
            else:
                removed.append(_duplicate_record(posting, key, "first copy kept"))
            continue
        seen[key] = posting
        if url:
            seen_urls.add(url)
    return list(seen.values()), removed


def _duplicate_record(posting: Posting, key: str, reason: str) -> dict:
    return {
        "key": key,
        "reason": reason,
        "dropped": {
            "title": posting.title,
            "company": posting.company,
            "city": posting.city,
            "provider": posting.provider,
            "provider_id": posting.provider_id,
            "has_salary": posting.salary is not None,
        },
    }
