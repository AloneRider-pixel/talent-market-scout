from scout.models import Posting
from scout.normalize import parse_salary
from scout.stats import confidence_for, filter_by_relevance, outlook_label, compute_stats, salary_summary


def _posting(title="Data Analyst", company="Acme", city="Bengaluru", pay=None, posted="2026-12-01T00:00:00Z"):
    return Posting(
        provider="test", provider_id=f"{company}-{title}", title=title, company=company,
        city=city, location_raw=city, posted_at=posted, salary=parse_salary(pay) if pay else None,
    )


def test_confidence_thresholds_are_explicit():
    assert confidence_for(0) == "low"
    assert confidence_for(5) == "low"
    assert confidence_for(6) == "medium"
    assert confidence_for(14) == "medium"
    assert confidence_for(15) == "high"


def test_salary_summary_uses_dominant_currency_and_counts_exclusions():
    postings = [_posting(pay="INR 10-12 LPA"), _posting(pay="INR 14-16 LPA"), _posting(pay="$120k - $140k per year")]
    summary = salary_summary(postings)
    assert summary.currency == "INR"
    assert summary.disclosed == 2
    assert summary.excluded_other_currency == 1
    assert summary.median == 1_300_000


def test_relevance_filter_drops_other_jobs():
    postings = [_posting(title="Data Analyst"), _posting(title="Assistant Director Marketing"), _posting(title="Senior Data Analyst")]
    kept, dropped = filter_by_relevance(postings, "Data Analyst", ["Business Intelligence Analyst"])
    assert len(kept) == 2
    assert dropped == 1


def test_thin_volume_has_insufficient_evidence_and_large_senior_sample_is_hard_to_fill():
    thin = compute_stats([_posting() for _ in range(5)], "Bengaluru", None, role="Data Analyst")[0]
    assert outlook_label(thin)[0] == "Insufficient evidence"
    many = compute_stats(
        [_posting(company=f"Co{i}", title="Senior Data Analyst") for i in range(30)], "Bengaluru", None, role="Data Analyst"
    )[0]
    assert outlook_label(many)[0] == "Hard to fill"


def test_date_window_drops_old_postings():
    postings = [_posting(posted="2026-01-01T00:00:00Z"), _posting(posted="2026-12-01T00:00:00Z")]
    stats, kept = compute_stats(postings, "Bengaluru", 45, role="Data Analyst")
    assert stats.n_postings == 1
    assert len(kept) == 1
