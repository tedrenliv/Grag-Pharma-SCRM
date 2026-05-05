"""
Freshness function φ(c, t) for the G-RAG retriever (Equation 1, ω term).
Decays monotonically with age relative to evaluation time t.
"""
from __future__ import annotations
from datetime import datetime, date
import math


def parse_date(date_str: str | None) -> date | None:
    """Parse a year string or ISO date string into a date object."""
    if not date_str:
        return None
    date_str = str(date_str).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y", "%Y-%z"):
        try:
            return datetime.strptime(date_str[:len(fmt.replace("%Y", "0000"))], fmt).date()
        except ValueError:
            continue
    # Try parsing just a year
    try:
        year = int(date_str[:4])
        return date(year, 1, 1)
    except Exception:
        return None


def freshness(
    publication_date: str | date | None,
    evaluation_time: date | None = None,
    half_life_days: float = 365.0,
) -> float:
    """
    Exponential freshness decay: φ(c, t) = exp(-ln2 · age_days / half_life_days).
    age_days = (evaluation_time - publication_date).days.
    Returns 1.0 if date is unavailable (assume maximally fresh for unattributed docs).
    Half-life defaults to 1 year.
    """
    if evaluation_time is None:
        evaluation_time = date.today()

    pub = publication_date if isinstance(publication_date, date) else parse_date(str(publication_date))
    if pub is None:
        return 1.0

    age_days = (evaluation_time - pub).days
    if age_days <= 0:
        return 1.0

    return math.exp(-math.log(2) * age_days / half_life_days)


def freshness_from_year(year: int, evaluation_year: int = 2025, half_life_years: float = 3.0) -> float:
    """Simplified year-based freshness for batch processing."""
    age_years = max(0, evaluation_year - year)
    return math.exp(-math.log(2) * age_years / half_life_years)
