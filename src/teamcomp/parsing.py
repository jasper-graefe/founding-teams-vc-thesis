"""Small parsers for the raw LinkedIn and PitchBook fields."""

from __future__ import annotations

import re

# A person counts as a founder only if a job title at the startup says so.
STRICT_FOUNDER = re.compile(r"\b(co[-\s]?founder|cofounder|founder|founding)\b", re.I)
FOUNDER_WORD = re.compile(r"\b(co[-\s]?founder|cofounder|founder)\b", re.I)
NOT_FOUNDER = re.compile(
    r"founders?['’]?s?[\s-]+(associate|assistant|office|relations|in[\s-]residence|fund)"
    r"|\b(to|for|of)\s+(the\s+)?(co-?)?founders?\b",
    re.I,
)
BROAD_FOUNDER = re.compile(r"\b(co[-\s]?founder|founder|chief|director|owner|entrepreneur)\b", re.I)

# PitchBook deal types that count as a first financing before Series A.
PRE_A = {
    "Seed Round",
    "Angel (individual)",
    "Accelerator/Incubator",
    "Grant",
    "University Spin-Out",
    "Equity Crowdfunding",
    "Product Crowdfunding",
}
EARLY = {"Early Stage VC"}
LATER = {"Later Stage VC", "PE Growth/Expansion"}

# Last deals that cannot show a stage: a Series A before them stays invisible.
OPAQUE_LAST_DEALS = {
    "Merger/Acquisition",
    "Buyout/LBO",
    "Secondary Transaction - Private",
    "Debt - General",
    "Debt - PPP",
}

# Crunchbase round types (from the LinkedIn company pages) at Series A or beyond.
CB_SERIES_A_PLUS = {f"SERIES_{letter}" for letter in "ABCDEFGHIJ"} | {
    "PRIVATE_EQUITY",
    "POST_IPO_EQUITY",
    "POST_IPO_DEBT",
    "POST_IPO_SECONDARY",
}
# Total raised (USD million) above which a firm has almost surely passed the seed stage:
# notebook 01 compares it with the sizes of seed rounds.
MONEY_THRESHOLD = 10

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTHS = {m: i for i, m in enumerate(_MONTHS, start=1)}


def is_founder_title(title: str | None, word_only: bool = False) -> bool:
    """Does a job title say founder? word_only drops titles like 'Founding Team Member'."""
    title = title or ""
    rule = FOUNDER_WORD if word_only else STRICT_FOUNDER
    return bool(rule.search(title)) and not NOT_FOUNDER.search(title)


def norm(text: object) -> str:
    text = "" if text is None or text != text else text  # None and NaN both mean no text
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def iso_month(text: object) -> int | None:
    """Months since year 0 for a date like 2016-03-14, on the same scale as month_index."""
    m = re.match(r"((?:19|20)\d{2})-(\d{2})", str(text or ""))
    return int(m.group(1)) * 12 + int(m.group(2)) - 1 if m else None


def year(text: object) -> int | None:
    m = re.search(r"(19|20)\d{2}", str(text or ""))
    return int(m.group()) if m else None


def li_key(url: object) -> str | None:
    """Company identifier inside a LinkedIn company URL."""
    m = re.search(r"linkedin\.com/company/([^/?#]+)", str(url or ""), re.I)
    return m.group(1).lower() if m else None


def domain(url: object) -> str:
    host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", str(url or "").strip().lower())
    host = re.split(r"[/?#]", host, maxsplit=1)[0]
    return host[4:] if host.startswith("www.") else host


def month_index(text: object, end: bool = False) -> tuple[int | None, str]:
    """Months since year 0 and the precision of a date.

    'Mar 2017' has month precision. '2017' has year precision and becomes January for a start
    date and December for an end date. Anything else ('Present', empty) is an open date.
    """
    text = str(text or "").strip()
    y = year(text)
    if y is None:
        return None, "open"
    m = re.match(r"([A-Za-z]{3})", text)
    if m and m.group(1).lower() in MONTHS:
        return y * 12 + MONTHS[m.group(1).lower()] - 1, "month"
    return y * 12 + (11 if end else 0), "year"


def employer_key(job: dict) -> str | None:
    """Stable employer identifier: the LinkedIn company URL, else the normalized name."""
    return li_key(job.get("company_linked_url")) or norm(job.get("company_name")) or None
