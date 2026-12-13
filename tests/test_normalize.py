from scout.models import Posting
from scout.normalize import annualise, dedupe, extract_skills, parse_salary


def test_lpa_range():
    salary = parse_salary("Salary range: Rs 2200000 - Rs 2800000 (ie INR 22-28 LPA)")
    assert salary.currency == "INR"
    assert salary.annual_min == 2_200_000
    assert salary.annual_max == 2_800_000


def test_plain_lakh_shorthand():
    salary = parse_salary("12-18 LPA depending on experience")
    assert salary.period == "year"
    assert salary.annual_min == 1_200_000
    assert salary.annual_max == 1_800_000


def test_hourly_is_annualised():
    salary = parse_salary("$45 per hour")
    assert salary.currency == "USD"
    assert salary.period == "hour"
    assert salary.annual_min == 45 * 2080
    assert salary.annualised is True


def test_monthly_is_annualised():
    salary = parse_salary("EUR 4,500 per month")
    assert salary.period == "month"
    assert salary.annual_min == 54_000


def test_thousands_suffix():
    salary = parse_salary("$90k - $120k per year")
    assert salary.annual_min == 90_000
    assert salary.annual_max == 120_000


def test_no_salary_returns_none():
    assert parse_salary("Competitive salary, DOE") is None
    assert parse_salary("") is None


def test_skill_variants_merge():
    skills = extract_skills("We use Postgres, PostgreSQL and postgres daily. Power BI too.")
    assert skills.count("PostgreSQL") == 1
    assert "Power BI" in skills


def test_dedupe_collapses_same_role_and_keeps_the_one_with_pay():
    without_pay = Posting(provider="workable", provider_id="1", title="Data Analyst", company="Acme", city="Bengaluru")
    with_pay = Posting(
        provider="workable", provider_id="2", title="Data Analyst", company="Acme", city="Bengaluru",
        salary=parse_salary("12-18 LPA"),
    )
    kept, removed = dedupe([without_pay, with_pay])
    assert len(removed) == 1
    assert removed[0]["reason"] == "kept the copy with pay"
    assert removed[0]["dropped"]["provider_id"] == "1"
    assert kept[0].salary is not None


def test_annualise_leaves_yearly_numbers_alone():
    salary = parse_salary("INR 20-30 LPA")
    before = salary.annual_min
    assert annualise(salary).annual_min == before
