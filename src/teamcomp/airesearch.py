"""AI web research for the hand-check list: quotes checked against their pages, founders matched to
the scraped names on this machine, and both sheets filled in the format of the hand check.

The research saw company names and websites only (register E12, E34; plan, section 10). The
scraped names enter only the matching, which runs locally. Nothing here returns a row to print.

A claim counts if one of its quotes appears on a cited page, or if no page could be read well
enough to tell. A claim with a page that was read and holds none of its quotes is dropped, even
if another page could not be read, because that is the mark of an invented quote (T07). Sources
on LinkedIn, Crunchbase, PitchBook and similar databases never count: the check tests what those
sources show.
"""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from html.parser import HTMLParser

FORBIDDEN = re.compile(
    r"(^|\.)(linkedin\.com|crunchbase\.com|pitchbook\.com|cbinsights\.com|tracxn\.com|"
    r"dealroom\.co|zoominfo\.com|rocketreach\.co|apollo\.io|contactout\.com)$"
)
FUNCTIONS = {"tech", "business", "other", "unclear"}
TITLES = {"dr", "prof", "mr", "ms", "mrs", "phd", "mba", "md", "jr", "sr"}
MATCH = 0.85  # a found founder and a scraped name are the same person from this score on
SHORT_PAGE = 1500  # characters; less is usually a page that needs a browser to show its text
# An allow-list on the whole stage, after normalize(): "series", a letter A to K, optionally a
# digit or "extension" (DR05). "pre-Series A", "not a Series A" and "Series A planned" fail.
LATER_SERIES = re.compile(r"series ([a-k])(?: ?\d+| extension)?")
PRICED = "priced equity"  # the only round type that counts; "other" and an empty type do not
MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}


STEPS = ("pass1", "pass2")
SOURCES = ("agents", "perplexity")


def research_files(folder, step: str, source: str = "agents") -> list:
    """The files that hold one step's research from one source, in the order they are read: the
    agents' batches and then their top-ups, whose entries replace the first ones, or Perplexity's
    batches. scripts/ai_research.py reads them, and the freeze hashes them (DR16)."""
    if source == "agents":
        return sorted(folder.glob(f"{step}_batch*.json")) + sorted(
            folder.glob(f"{step}_topup*.json")
        )
    return sorted((folder / "perplexity").glob(f"{step}_batch*.json"))


def normalize(text: object) -> str:
    """Lower case, no accents, curly quotes and dashes made plain, words split by single spaces."""
    text = unicodedata.normalize("NFKD", str(text or "")).replace("&", " and ")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style", "noscript")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style", "noscript") and self.skip > 0

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def page_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    return " ".join(parser.parts)


def domain(url: str) -> str:
    found = re.match(r"^(?:https?://)?([^/:?#]+)", str(url or "").strip().lower())
    return found.group(1) if found else ""


def forbidden(url: str) -> bool:
    return bool(FORBIDDEN.search(domain(url)))


def _on_page(words: list[str], page: str) -> bool:
    if " ".join(words) in page:
        return True
    runs = [" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))]
    return sum(run in page for run in runs) >= 0.8 * len(runs)


def quote_status(quote: str, text: str | None, company: str) -> str:
    """'found', 'missing' or 'unverifiable' for one quote on one page.

    Small differences in punctuation pass: the quote counts as found if four fifths of its
    five-word runs appear on the page. A quote that joins fields of a page with "..." counts if
    every piece of three words or more is found. A page too short to hold real text, or one that
    does not name the company, cannot show that a quote is missing.
    """
    if text is None:
        return "unverifiable"
    page = normalize(text)
    pieces = [normalize(p).split() for p in re.split(r"\.\.\.|…", str(quote or ""))]
    pieces = [p for p in pieces if len(p) >= 3] or [normalize(quote).split()]
    if not pieces[0]:
        return "unverifiable"
    if all(_on_page(words, page) for words in pieces):
        return "found"
    name = normalize(company)
    if len(page) < SHORT_PAGE or (name and name.split()[0] not in page):
        return "unverifiable"
    return "missing"


def claim_status(sources: list[dict], status_of) -> str:
    """'verified', 'unverifiable', 'contradicted', 'forbidden' or 'unsourced' for one claim.

    status_of maps a source to the status of its quote on its page.
    """
    if not sources:
        return "unsourced"
    allowed = [s for s in sources if not forbidden(s.get("url", ""))]
    if not allowed:
        return "forbidden"
    statuses = [status_of(s) for s in allowed]
    if "found" in statuses:
        return "verified"
    if "missing" in statuses:  # a page that was read and lacks the quote outweighs an unread one
        return "contradicted"
    return "unverifiable"


def counts(status: str) -> bool:
    return status in ("verified", "unverifiable")


def name_tokens(name: str) -> list[str]:
    return [t for t in normalize(name).split() if t not in TITLES]


def name_score(a: str, b: str) -> float:
    """How likely two names belong to one person: same first and last name, a first name that is
    a short form or an initial of the other, or close spelling."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return 0.0
    if ta[-1] == tb[-1]:
        first_a, first_b = ta[0], tb[0]
        if first_a == first_b:
            return 1.0
        short, long = sorted((first_a, first_b), key=len)
        if long.startswith(short) and (len(short) == 1 or len(short) >= 3):
            return 0.9
    return SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()


def match(
    listed: list[str], found: list[str], same: frozenset[tuple[str, str]] = frozenset()
) -> dict[int, int]:
    """Each found founder paired with at most one listed name, best scores first.

    same holds (listed name, found name) pairs that a person confirmed as one person, such as a
    nickname or a maiden name that the score misses; they pair as if the names were equal.
    """
    pairs = sorted(
        (
            (1.0 if (lname, fname) in same else name_score(lname, fname), i, j)
            for i, lname in enumerate(listed)
            for j, fname in enumerate(found)
        ),
        reverse=True,
    )
    taken_listed, taken_found, result = set(), set(), {}
    for score, i, j in pairs:
        if score < MATCH:
            break
        if i not in taken_listed and j not in taken_found:
            result[j] = i
            taken_listed.add(i)
            taken_found.add(j)
    return result


def clean_date(text: object) -> str:
    """YYYY-MM, YYYY or '?', from what the research wrote."""
    text = str(text or "").strip()
    found = re.fullmatch(r"((?:19|20)\d{2})(?:-(\d{1,2}))?(?:-\d{1,2})?", text)
    if found:
        month = found.group(2)
        return f"{found.group(1)}-{int(month):02d}" if month else found.group(1)
    found = re.fullmatch(r"([A-Za-z]{3})[a-z]*\.?\s+((?:19|20)\d{2})", text)
    if found and found.group(1).lower() in MONTHS:
        return f"{found.group(2)}-{MONTHS[found.group(1).lower()]:02d}"
    return "?"


def cell(text: object) -> str:
    """A value that cannot break the sheet: no separators inside one entry."""
    return re.sub(r"\s*[;,]\s*", " / ", str(text or "").strip()) or "founder"


def founder_row(
    listed_users: list[str],
    names: dict[str, str],
    research: dict | None,
    status_of,
    same: frozenset[tuple[str, str]] = frozenset(),
) -> dict:
    """The answers of the first sheet for one startup, from the research.

    Listed founders not found by the research keep 'unclear' as function. They count as no
    founder only if the research calls its own list complete; then the research would have had
    to find them. Found founders without a listed match are the missed co-founders.
    """
    unknown = {
        "real_founders": "?",
        "not_founders_among_identified": "",
        "function_of_each_founder": "; ".join("unclear" for _ in listed_users),
        "missed_founder_roles": "",
        "missed_founder_joined": "",
    }
    if not research or not research.get("identified"):
        return unknown
    founders = [
        f
        for f in research.get("founders") or []
        if counts(claim_status(f.get("sources"), status_of))
    ]
    if not founders:
        return unknown
    pairs = match(
        [names.get(u, "") for u in listed_users], [f.get("name", "") for f in founders], same
    )
    listed_of = {i: founders[j] for j, i in pairs.items()}
    functions = []
    for i in range(len(listed_users)):
        function = str(listed_of[i].get("function", "unclear")).lower() if i in listed_of else ""
        functions.append(function if function in FUNCTIONS else "unclear")
    complete = str(research.get("founders_complete", "")).lower() == "yes"
    not_founders = [str(i + 1) for i in range(len(listed_users)) if i not in listed_of and complete]
    missed = [f for j, f in enumerate(founders) if j not in pairs]
    return {
        "real_founders": str(len(listed_users) - len(not_founders) + len(missed)),
        "not_founders_among_identified": "; ".join(not_founders),
        "function_of_each_founder": "; ".join(functions),
        "missed_founder_roles": "; ".join(cell(f.get("role")) for f in missed),
        "missed_founder_joined": "; ".join(clean_date(f.get("joined")) for f in missed),
    }


def later_round(entry: dict) -> bool:
    """A priced round of Series A or later, as the research named it (T07).

    The stage must name Series A to K without a "pre-" prefix, and the type must be priced equity.
    A round typed "other", or not typed, does not count by itself; a person adjudicates it.
    """
    stage, kind = normalize(entry.get("stage")), normalize(entry.get("type"))
    return bool(LATER_SERIES.fullmatch(stage)) and kind == PRICED


def round_row(research: dict | None, status_of, first_month: int | None = None) -> dict:
    """The answers of the second sheet for one startup: the earliest counted round of Series A or
    later with its date and a source that is not a database, else the research's no or unclear.

    Among several rounds, the earliest one that counts under the date rule of the audit and the
    labels wins (handcheck.round_status, with the first financing first_month); only if none
    counts does the earliest round stand, so that a round before the first financing cannot hide
    a later one that counts (DR05).
    """
    from teamcomp.handcheck import round_status  # the date rule lives there

    empty = {"priced_round_series_a_or_later": "unclear", "round_date": "", "source": ""}
    if not research or not research.get("identified"):
        return empty
    candidates = []
    for entry in research.get("rounds") or []:
        date = clean_date(entry.get("date"))
        if (
            later_round(entry)
            and date != "?"
            and counts(claim_status(entry.get("sources"), status_of))
        ):
            allowed = [s for s in entry["sources"] if not forbidden(s.get("url", ""))]
            verifying = [s for s in allowed if status_of(s) == "found"]
            url = (verifying or allowed)[0].get("url", "")  # the page that holds the quote
            if not re.match(r"(?i)https?://|www\.", url):
                url = f"https://{url}"
            candidates.append((date, url))
    if candidates:
        eligible = [
            c for c in candidates if round_status("yes", c[1], c[0], first_month) == "counts"
        ]
        date, url = min(eligible or candidates)
        return {"priced_round_series_a_or_later": "yes", "round_date": date, "source": url}
    answer = str(research.get("series_a_or_later", "")).lower()
    return {**empty, "priced_round_series_a_or_later": "no" if answer == "no" else "unclear"}


_KEY = re.compile(r'^\s*[“"]([a-z_]+)[”"]\s*:\s*(.*?)\s*$')
_OPEN, _CLOSE = '“"', '”"'


def _chat_value(raw: str) -> str | None:
    raw = raw.rstrip()
    if raw[:1] not in _OPEN:
        return re.sub(r"\s*\[[^\]]*\+\d+\]\s*$", "", raw)
    # a citation chip after the last quote turns the closing quote into an opening one: . “[prweb]
    chipped = re.sub(r"(\s*\[[^\]]*\])+\s*$", "", raw)
    if chipped != raw and len(chipped) > 1 and chipped[-1:] in _OPEN + _CLOSE:
        return json.dumps(chipped[1:-1].rstrip(), ensure_ascii=False)
    end = max(raw.rfind(c) for c in _CLOSE)
    if end <= 0:
        return None
    rest = re.sub(r"\[[^\]]*\]", "", raw[end + 1 :]).strip()
    if rest not in ("", ","):
        return None
    return json.dumps(raw[1:end], ensure_ascii=False) + rest


def chat_to_json(text: str) -> tuple[list, list[int]]:
    """Perplexity's answer as copied from the chat: curly quotes, citation chips like [7wdata +1].

    Line by line: a line is a bracket, or "key": value. A string value runs from the first quote
    after the colon to the last closing quote on the line and is kept as written. The export
    functions of Perplexity drop everything in square brackets, so only a copy of the chat itself
    keeps the founder lists and their sources. An answer that Perplexity gave as a code block is
    already valid JSON and is read as it is. Returns the data and the numbers of unread lines.
    """
    try:
        return json.loads(text), []
    except json.JSONDecodeError:
        pass
    out, bad = [], []
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"[\[\]{},]+", stripped):
            out.append(stripped)
            continue
        found = _KEY.match(line)
        value = _chat_value(found.group(2)) if found else None
        if value is None:
            bad.append(n)
            continue
        out.append(f'"{found.group(1)}": {value}')
    joined = re.sub(r",(\s*[\]}])", r"\1", "\n".join(out))
    return json.loads(joined), bad
