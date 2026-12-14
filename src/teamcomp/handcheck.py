"""The check by hand: read the two filled sheets and turn them into the shares the plan names.

ANALYSIS_PLAN.md, section 10, fixed the consequences before any sheet was filled. The sheets name
people, so nothing here returns a row: the functions return counts, shares and intervals. A
founder's position in a sheet refers to the order of its `profiles` column, the order in which the
person filling it saw the founders.

Positive and negative refer to the outcome as it enters the analysis, after a verified round has
turned a negative into a positive (register E31), because that is the outcome the H1 regressions
and the model comparison use. The split by the outcome before the check is reported beside it.
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from teamcomp.pseudonym import founder_id
from teamcomp.sample import DEPTH_LEVELS, JOIN_TOLERANCE

RULE_POINTS = 15  # a gap of more than 15 points between positive and negative teams, section 10
# The three rules of section 10 and the hypotheses each one touches; the report writes them and
# the publication accepts exactly these (DR08).
RULES = {
    "missed co-founders, all positives": ("H1a", "H1b", "Similarity"),
    "missed co-founders, same depth": ("H2a", "H2b"),
    "function": ("H1a", "H2a"),
}
DRAWS = 2000  # bootstrap draws for the gap in function accuracy
SEED = 2026
DATA_CUT = 2026 * 12 + 2  # March 2026, the end of the follow-up in the PitchBook file
UNKNOWN = "?"  # a firm the checker could not find enough about
HAND_FUNCTIONS = {"tech": "technical", "business": "business", "other": "neither", "unclear": None}
# An empty machine class means the titles and degrees said nothing or tied. H1a flags such teams
# (function_unknown), so it is a missing value, not the class "neither".
MACHINE_FUNCTIONS = {"technical": "technical", "business": "business", "": "unknown"}
ROUND_ANSWERS = {"yes", "no", "unclear"}
DATE = re.compile(r"^((?:19|20)\d{2})(?:-(\d{1,2}))?$")
LINK = re.compile(r"^(https?://|www\.)\S+$", re.I)


def read_sheet(path: Path) -> pd.DataFrame:
    """A sheet as Numbers or Excel saves it, every cell as text.

    Excel writes UTF-8 with a byte order mark, and in German with semicolons. The header decides
    the separator, because a note in a row may hold a comma.
    """
    with open(path, encoding="utf-8-sig") as file:
        header = file.readline()
    separator = ";" if header.count(";") > header.count(",") else ","
    sheet = pd.read_csv(path, encoding="utf-8-sig", sep=separator, dtype=str, keep_default_na=False)
    if "check_id" not in sheet.columns:
        raise ValueError(f"{Path(path).name} has no column check_id; save it with its header row")
    ids = sheet["check_id"].map(number)
    sheet["check_id"] = ids.astype(int) if ids.notna().all() else ids
    return sheet


def entries(cell: object, separators: str = ";,") -> list[str]:
    """The items of a cell. Semicolons separate them; a comma is read the same way."""
    if not isinstance(cell, str) and pd.isna(cell):
        return []
    return [part.strip() for part in re.split(f"[{separators}]", str(cell)) if part.strip()]


def number(cell: object) -> int | None:
    """A count or a position, also when a spreadsheet saved it as 2.0."""
    try:
        value = float(str(cell).strip())
    except ValueError:
        return None
    return int(value) if value.is_integer() and value >= 0 else None


def parse_month(text: object) -> tuple[int | None, bool, bool]:
    """A date like 2017-03 or 2017 in months, whether it could be read, and whether it gives the
    year alone. A spreadsheet's 2017.0 is a year alone too, read once here, so that the audit and
    the labels cannot tell the two spellings apart (DR03).
    """
    text = "" if not isinstance(text, str) and pd.isna(text) else str(text).strip()
    if text in ("", UNKNOWN):
        return None, True, False
    if re.fullmatch(r"(19|20)\d{2}\.0", text):  # a year a spreadsheet saved as a number
        text = text[:4]
    found = DATE.match(text)
    if not found:
        return None, False, False
    calendar_month = int(found.group(2) or 1)
    if not 1 <= calendar_month <= 12:
        return None, False, False
    return int(found.group(1)) * 12 + calendar_month - 1, True, found.group(2) is None


def month(text: object) -> tuple[int | None, bool]:
    """A date like 2017-03 or 2017 in months, read as the founder rule reads a start date.

    A year alone becomes January. '?' and an empty cell are a valid unknown. The second value is
    False if the text cannot be read.
    """
    index, readable, _ = parse_month(text)
    return index, readable


def _same_rows(filled: pd.DataFrame, listing: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    valid = filled[filled["check_id"].notna()]
    ids_filled, ids_listed = set(valid["check_id"]), set(listing["check_id"])
    both = valid.drop_duplicates("check_id").merge(
        listing[["check_id", *columns]], on="check_id", suffixes=("", "_listed")
    )
    changed = np.zeros(len(both), dtype=bool)
    for column in columns:
        filled_text = both[column].astype(str).str.strip()
        changed |= (filled_text != both[f"{column}_listed"].astype(str).str.strip()).to_numpy()
    return {
        "check_id empty or not a number": int(filled["check_id"].isna().sum()),
        "check_id twice": int(valid["check_id"].duplicated().sum()),
        "rows missing from the filled sheet": len(ids_listed - ids_filled),
        "rows not on the list": len(ids_filled - ids_listed),
        "rows whose company or profiles changed": int(changed.sum()),
    }


def checkable(cell: object) -> bool:
    """False if the checker marked the firm '?': too little found to count its founders."""
    return str(cell).strip() != UNKNOWN


def founder_problems(first: pd.DataFrame, listing: pd.DataFrame) -> dict[str, int]:
    """Rows of the first sheet that break the format of the instructions. All zero: it reads."""
    problems = _same_rows(first, listing, ["company", "profiles"])
    counts = dict.fromkeys(
        (
            "real_founders empty, not a count and not ?",
            "functions not one per profile",
            "unknown function word",
            "not-founder position outside the list",
            "roles and joining dates differ in number",
            "unreadable joining date",
            "founder count does not add up",
        ),
        0,
    )
    for row in first.itertuples():
        users = entries(row.profiles, ";")
        functions = entries(row.function_of_each_founder)
        positions = [number(p) for p in entries(row.not_founders_among_identified)]
        roles, joins = entries(row.missed_founder_roles), entries(row.missed_founder_joined)
        real = number(row.real_founders)
        unclear_firm = not checkable(row.real_founders)
        counts["real_founders empty, not a count and not ?"] += real is None and not unclear_firm
        counts["functions not one per profile"] += len(functions) != len(users)
        counts["unknown function word"] += any(f.lower() not in HAND_FUNCTIONS for f in functions)
        counts["not-founder position outside the list"] += any(
            p is None or not 1 <= p <= len(users) for p in positions
        )
        counts["roles and joining dates differ in number"] += bool(joins) and len(roles) != len(
            joins
        )
        counts["unreadable joining date"] += any(not month(j)[1] for j in joins)
        missed = max(len(roles), len(joins))
        counts["founder count does not add up"] += (
            real is not None and real != len(users) - len(set(positions)) + missed
        )
    return problems | counts


def round_problems(rounds: pd.DataFrame, listing: pd.DataFrame) -> dict[str, int]:
    """Rows of the second sheet that break the format.

    A yes without any source is not an error: it does not count, and the summary reports it. A yes
    needs a date, because a round after March 2026 is reported apart.
    """
    problems = _same_rows(rounds, listing, ["company"])
    answers = rounds["priced_round_series_a_or_later"].astype(str).str.strip().str.lower()
    sources = rounds["source"].astype(str).str.strip()
    dates = [month(d) for d in rounds["round_date"]]
    yes = answers.eq("yes").to_numpy()
    problems["answer empty or not yes, no, unclear"] = int((~answers.isin(ROUND_ANSWERS)).sum())
    problems["unreadable round date"] = sum(not valid for _, valid in dates)
    problems["yes without a date"] = int(
        sum(y and m is None for y, (m, _) in zip(yes, dates, strict=True))
    )
    problems["yes with a source that is not a link"] = int(
        (yes & sources.ne("").to_numpy() & ~sources.str.match(LINK).to_numpy()).sum()
    )
    return problems


def founder_table(first: pd.DataFrame, key: pd.DataFrame, first_month: pd.Series) -> pd.DataFrame:
    """One row per checked startup, keyed by pseudonymous startup id, with counts only.

    A missed co-founder falls under the founder rule if the person joined no later than
    JOIN_TOLERANCE months after the first financing, or at an unknown date, because the rule keeps
    an undated job (register E21). A co-founder who joined later would not be on the team even with
    a complete scrape. A firm marked '?' is not checkable: its missed co-founders stay unknown.
    """
    rows = []
    merged = first.merge(key[["check_id", "sid", "team"]], on="check_id", validate="one_to_one")
    for row in merged.itertuples():
        roles, joins = entries(row.missed_founder_roles), entries(row.missed_founder_joined)
        missed = max(len(roles), len(joins))
        months = [month(j)[0] for j in joins] + [None] * (missed - len(joins))
        limit = first_month[row.sid] + JOIN_TOLERANCE
        positions = {number(p) for p in entries(row.not_founders_among_identified)}
        rows.append(
            {
                "sid": row.sid,
                "team": bool(row.team),
                "checkable": checkable(row.real_founders),
                "identified": len(entries(row.profiles, ";")),
                "not_founders": len(positions),
                "missed": missed,
                "missed_in_rule": sum(m is None or m <= limit for m in months),
            }
        )
    table = pd.DataFrame(rows)
    table["true_team"] = table["identified"] - table["not_founders"] + table["missed_in_rule"] >= 2
    return table


def function_pairs(first: pd.DataFrame, key: pd.DataFrame, founders: pd.DataFrame) -> pd.DataFrame:
    """One row per listed person of a checked team: the class by hand and by the machine.

    founders holds sid, founder_id and function, as notebook 02 saves them. Solo cases have no
    machine class, because team features exist for teams only. 'unclear' by hand becomes None. A
    listed person without a row in founders means the pseudonyms or the file do not belong to this
    list, and the evaluation stops rather than read the gap as zero.
    """
    machine = founders.set_index(["sid", "founder_id"])["function"].map(MACHINE_FUNCTIONS)
    rows, unmatched = [], 0
    merged = first.merge(key[["check_id", "sid", "team"]], on="check_id", validate="one_to_one")
    for row in merged.itertuples():
        users = entries(row.profiles, ";")
        functions = entries(row.function_of_each_founder)
        if not row.team or len(functions) != len(users):
            continue
        for user, function in zip(users, functions, strict=True):
            found = machine.get((row.sid, founder_id(user)))
            unmatched += found is None
            rows.append(
                {"sid": row.sid, "hand": HAND_FUNCTIONS.get(function.lower()), "machine": found}
            )
    if unmatched:
        raise ValueError(
            f"{unmatched} listed founders have no row in founder_features.parquet. "
            "Check TEAMCOMP_SALT and rerun notebooks 01 and 02."
        )
    return pd.DataFrame(rows, columns=["sid", "hand", "machine"])


def round_status(answer: object, source: object, text: object, first: object) -> str:
    """Whether one yes of the round sheet counts, by one rule for the audit, the labels and the
    converter (T07, DR05).

    A yes counts if it has a source and a date after the first financing and by March 2026, the end
    of the follow-up, because the positives had no later rounds counted either (E31, Jasper,
    2026-11-08). A date with a month must fall after the first financing month and by March 2026.
    A year alone must fall after the first financing year and before 2026: in either boundary year
    it could lie on the wrong side, so it is an uncertain date and does not count. first is the
    first financing on the scale of month(). Returns "counts", "late", "before the first
    financing", "uncertain date", "no date", "no source", or "" for any answer but yes.
    """
    answer = "" if not isinstance(answer, str) and pd.isna(answer) else str(answer).strip().lower()
    source = "" if not isinstance(source, str) and pd.isna(source) else str(source).strip()
    index, _, year_only = parse_month(text)
    if answer != "yes":
        return ""
    if source == "":
        return "no source"
    if index is None:
        return "no date"
    if first is None or pd.isna(first):
        return "uncertain date"
    if year_only:
        year, first_year = index // 12, int(first) // 12
        if year < first_year:
            return "before the first financing"
        if year == first_year or year == DATA_CUT // 12:
            return "uncertain date"
        return "late" if year > DATA_CUT // 12 else "counts"
    if index < first:
        return "before the first financing"
    if index == first:
        return "uncertain date"
    return "late" if index > DATA_CUT else "counts"


def round_eligibility(rounds: pd.DataFrame, first_month: pd.Series) -> pd.Series:
    """round_status for every row of the round sheet; first_month gives each row's first financing
    on the scale of month()."""
    return pd.Series(
        [
            round_status(answer, source, text, first)
            for answer, source, text, first in zip(
                rounds["priced_round_series_a_or_later"],
                rounds["source"],
                rounds["round_date"],
                first_month,
                strict=True,
            )
        ],
        index=rounds.index,
    )


ADJUDICATIONS = "hand_check_round_adjudications.csv"
ADJUDICATION_COLUMNS = ("check_id", "round_date", "source", "confirmed")
ADJUDICATION_PROBLEMS = (
    "open",
    "rejected but counted",
    "confirmed but not counted",
    "two decisions on one candidate",
    "undecided",
    "unknown id",
    "not a negative",
)


def _text(column: pd.Series) -> list[str]:
    return [str(cell).strip() if isinstance(cell, str) or pd.notna(cell) else "" for cell in column]


def _ids(candidates: set) -> list[str]:
    return [str(c) for c in sorted({candidate[0] for candidate in candidates})]


def adjudication_problems(
    rounds: pd.DataFrame,
    key: pd.DataFrame,
    first_month: pd.Series,
    adjudications: pd.DataFrame | None,
) -> dict[str, list[str]]:
    """What in the person's decisions on yes among negatives stops the report (T07, DR04).

    A yes among machine negatives changes the outcome, so the converter only proposes it, and a
    person opens the source and decides whether it names a priced round of Series A or later. The
    file is a history with one row per candidate: the check id, the round date and the source the
    decision was made on, and the decision yes or no.
    - A counting candidate needs a yes on exactly that date and source.
    - A no stays in the file when the sheet is corrected; the sheet may then no longer count that
      candidate. A round found later for the same firm is a new candidate with its own decision.
    - A yes whose candidate the sheet no longer counts stops the report: person and sheet disagree.
    Returns the check ids under each problem, an unreadable id as its row number; empty lists mean
    the report may run. adjudications is None while the file does not exist.
    """
    table = rounds.merge(
        key[["check_id", "sid", "reached_machine"]], on="check_id", validate="one_to_one"
    )
    counting = round_eligibility(table, table["sid"].map(first_month)).eq("counts")
    chosen = table[counting & ~table["reached_machine"].astype(bool)]
    wanted = set(
        zip(
            chosen["check_id"].astype(int),
            _text(chosen["round_date"]),
            _text(chosen["source"]),
            strict=True,
        )
    )
    record = pd.DataFrame(columns=ADJUDICATION_COLUMNS) if adjudications is None else adjudications
    missing = [column for column in ADJUDICATION_COLUMNS if column not in record.columns]
    if missing:
        raise ValueError(f"{ADJUDICATIONS} lacks the columns {missing}")
    known = set(key["check_id"].astype(int))
    positives = set(key.loc[key["reached_machine"].astype(bool), "check_id"].astype(int))
    problems: dict[str, list[str]] = {name: [] for name in ADJUDICATION_PROBLEMS}
    decided: dict[str, list[tuple]] = {"yes": [], "no": []}
    rows = zip(
        [number(cell) for cell in record["check_id"]],
        _text(record["round_date"]),
        _text(record["source"]),
        [text.lower() for text in _text(record["confirmed"])],
        strict=True,
    )
    for position, (check_id, date, source, decision) in enumerate(rows, start=1):
        if check_id is None or check_id not in known:
            problems["unknown id"].append(f"row {position}" if check_id is None else str(check_id))
        elif check_id in positives:
            problems["not a negative"].append(str(check_id))
        elif decision not in decided:
            problems["undecided"].append(str(check_id))
        else:
            decided[decision].append((check_id, date, source))
    every = decided["yes"] + decided["no"]
    problems["two decisions on one candidate"] = _ids({c for c in every if every.count(c) > 1})
    yes, no = set(decided["yes"]), set(decided["no"])
    problems["open"] = _ids(wanted - yes - no)
    problems["rejected but counted"] = _ids(wanted & no)
    problems["confirmed but not counted"] = _ids(yes - wanted)
    return problems


def round_table(rounds: pd.DataFrame, key: pd.DataFrame, first_month: pd.Series) -> pd.DataFrame:
    """One row per checked startup: the answer, and whether a yes counts (round_eligibility).

    first_month holds the first financing by sid. A later round is kept apart and reported. The
    same rule turns a negative positive in sample.apply_hand_check.
    """
    table = rounds.merge(
        key[["check_id", "sid", "team", "reached_machine"]], on="check_id", validate="one_to_one"
    )
    answer = table["priced_round_series_a_or_later"].astype(str).str.strip().str.lower()
    status = round_eligibility(table, table["sid"].map(first_month))
    return pd.DataFrame(
        {
            "sid": table["sid"],
            "team": table["team"].astype(bool),
            "reached_machine": table["reached_machine"].astype(bool),
            "answer": answer,
            "verified": status.eq("counts"),
            "late": status.eq("late"),
            "uncertain": status.isin(["uncertain date", "before the first financing"]),
            "yes_without_source": status.eq("no source"),
        }
    )


def share(count: int, n: int) -> dict:
    """A share with its Wilson interval."""
    if n == 0:
        return {"count": count, "n": n, "share": np.nan, "low": np.nan, "high": np.nan}
    low, high = proportion_confint(count, n, method="wilson")
    return {"count": count, "n": n, "share": count / n, "low": low, "high": high}


def gap(count_pos: int, n_pos: int, count_neg: int, n_neg: int) -> dict:
    """Positive minus negative share, with Newcombe's hybrid score interval (his method 10)."""
    counts = {"count_pos": count_pos, "n_pos": n_pos, "count_neg": count_neg, "n_neg": n_neg}
    if min(n_pos, n_neg) == 0:
        return {"gap": np.nan, "low": np.nan, "high": np.nan, **counts}
    low, high = confint_proportions_2indep(
        count_pos, n_pos, count_neg, n_neg, method="newcomb", compare="diff"
    )
    return {"gap": count_pos / n_pos - count_neg / n_neg, "low": low, "high": high, **counts}


def cluster_gap(
    correct: pd.Series, sid: pd.Series, positive: pd.Series, draws: int = DRAWS, seed: int = SEED
) -> dict:
    """Gap in accuracy, positive minus negative teams, with a bootstrap interval over teams.

    Founders of one team share a profile source and often a career, so the team is drawn, not the
    founder. A founder-level interval would treat them as independent and come out too narrow.
    """
    rng = np.random.default_rng(seed)
    by_team = pd.DataFrame({"sid": sid, "correct": correct.astype(int), "positive": positive})
    teams = by_team.groupby("sid").agg(
        right=("correct", "sum"), n=("correct", "size"), positive=("positive", "first")
    )
    results = {}
    for group, label in ((True, "pos"), (False, "neg")):
        part = teams[teams["positive"] == group]
        results[f"count_{label}"], results[f"n_{label}"] = (
            int(part["right"].sum()),
            int(part["n"].sum()),
        )
        if part.empty:
            return {"gap": np.nan, "low": np.nan, "high": np.nan, **results}
        drawn = rng.integers(0, len(part), size=(draws, len(part)))
        right, n = part["right"].to_numpy()[drawn].sum(1), part["n"].to_numpy()[drawn].sum(1)
        results[label] = right / n
    boot = results.pop("pos") - results.pop("neg")
    low, high = np.percentile(boot, [2.5, 97.5])
    point = results["count_pos"] / results["n_pos"] - results["count_neg"] / results["n_neg"]
    return {"gap": point, "low": low, "high": high, **results}


def depth_weights(checked: pd.Series, everyone: pd.Series) -> dict[str, Fraction]:
    """How many positive teams each checked positive team stands for, by depth level.

    The positive part of the list was matched to the negatives on depth and period, so it carries
    the depth mix of the negatives. H1 compares the negatives with all positive teams and does not
    control for depth, and missed co-founders follow depth. So each checked positive counts for
    the positives at its level (E34, Jasper, 2026-11-08). A level without a checked positive hands
    its teams to the nearest level that has one, the deeper one on a tie.
    """
    have = checked.astype(str).value_counts().to_dict()
    target = {level: int((everyone.astype(str) == level).sum()) for level in DEPTH_LEVELS}
    for i, level in enumerate(DEPTH_LEVELS):
        if target[level] and not have.get(level):
            order = sorted(range(len(DEPTH_LEVELS)), key=lambda j: (abs(j - i), -j))
            nearest = next(DEPTH_LEVELS[j] for j in order if have.get(DEPTH_LEVELS[j]))
            target[nearest] += target[level]
            target[level] = 0
    return {
        level: Fraction(target[level], have[level]) for level in DEPTH_LEVELS if have.get(level)
    }


def weighted_gap(
    hit: pd.Series,
    depth: pd.Series,
    positive: pd.Series,
    positive_before: pd.Series,
    depth_of_positives: pd.Series,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict:
    """Share among all positive teams minus share among the negatives, for the rule on H1.

    Every negative team is on the list, so its share needs no weight. Positives come in two kinds:
    the matched positives, which stand for all positives before the check through depth_weights,
    and negatives that a verified round turned positive, which are all on the list and count once.
    The interval comes from a bootstrap that draws negatives, converted teams, and matched
    positives within their depth level. The exact gap is kept as a fraction for the rule.
    """
    hit = hit.astype(int)
    matched = positive & positive_before
    converted = positive & ~positive_before
    weights = depth_weights(depth[matched], depth_of_positives)
    level = depth[matched].astype(str)

    def rate(m_hits, m_levels, c_hits, exact=False):
        w = {k: (v if exact else float(v)) for k, v in weights.items()}
        top = sum(w[lv] * h for lv, h in zip(m_levels, m_hits, strict=True)) + sum(c_hits)
        bottom = sum(w[lv] for lv in m_levels) + len(c_hits)
        return top / bottom

    neg_hits = hit[~positive].to_numpy()
    m_hits, c_hits = hit[matched].to_numpy(), hit[converted].to_numpy()
    counts = {
        "count_pos": int(m_hits.sum() + c_hits.sum()),
        "n_pos": int(len(m_hits) + len(c_hits)),
        "count_neg": int(neg_hits.sum()),
        "n_neg": len(neg_hits),
    }
    if not len(neg_hits) or not len(m_hits):
        return {"gap": np.nan, "low": np.nan, "high": np.nan, **counts}
    share_pos = rate([int(h) for h in m_hits], list(level), [int(h) for h in c_hits], exact=True)
    exact = share_pos - Fraction(int(neg_hits.sum()), len(neg_hits))
    rng = np.random.default_rng(seed)
    by_level = {lv: m_hits[(level == lv).to_numpy()] for lv in weights}
    boot = np.empty(draws)
    for b in range(draws):
        levels, hits = [], []
        for lv, part in by_level.items():
            hits.extend(rng.choice(part, size=len(part)))
            levels.extend([lv] * len(part))
        conv = rng.choice(c_hits, size=len(c_hits)) if len(c_hits) else []
        boot[b] = rate(hits, levels, conv) - rng.choice(neg_hits, size=len(neg_hits)).mean()
    low, high = np.percentile(boot, [2.5, 97.5])
    represented = sum(w * int((level == lv).sum()) for lv, w in weights.items()) + len(c_hits)
    return {
        "gap": float(exact),
        "low": low,
        "high": high,
        "exact": exact,
        "share_pos": float(share_pos),
        "positives represented": float(represented),
        **counts,
    }


def standardised_gap(
    hit: pd.Series,
    depth: pd.Series,
    positive: pd.Series,
    positive_before: pd.Series,
    machine_positive_depth: pd.Series,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict:
    """Share among positives minus share among negatives, at the depth mix of checked negatives.

    The rule on missed co-founders for H2 (section 10; E52, T02). The rows are the checkable teams
    of the list. Inside each depth band, the positive share combines the matched positives, which
    stand for all positives of the band before the check (each weighs machine positives of the band
    divided by matched positives of the band), and the negatives a verified round turned positive,
    which are all on the list and count once. The negative share is that of the checkable negatives
    of the band. Both shares are averaged over the bands with the weights of the checkable
    negatives, so equal shares inside every band give a gap of exactly zero. A band that carries
    weight but has positives no checked team stands for makes the gap not estimable; the weight of
    such bands is reported. Matching also used the period; the assumption that matched positives
    stand for the machine positives of their band is stated in the plan. The interval comes from a
    bootstrap that draws teams within band and source (matched, converted, negative) with the band
    weights fixed. The exact gap is kept as a fraction for the rule.
    """
    hit = hit.astype(int)
    level = depth.astype(str)
    matched = positive & positive_before
    converted = positive & ~positive_before
    negative = ~positive
    target = level[negative].value_counts()
    total = int(target.sum())
    machine = machine_positive_depth.astype(str).value_counts()
    counts = {
        "count_pos": int(hit[positive].sum()),
        "n_pos": int(positive.sum()),
        "count_neg": int(hit[negative].sum()),
        "n_neg": int(negative.sum()),
    }
    groups, unsupported = {}, Fraction(0)
    for band, weight in target.items():
        m = hit[matched & (level == band)].to_numpy()
        c = hit[converted & (level == band)].to_numpy()
        n = hit[negative & (level == band)].to_numpy()
        stand_in = int(machine.get(band, 0))
        if (stand_in and not len(m)) or (not stand_in and not len(c)):
            unsupported += Fraction(int(weight), total)
            continue
        groups[band] = (Fraction(int(weight), total), stand_in, m, c, n)
    if unsupported or not groups:
        nan = float("nan")
        return {
            "gap": nan,
            "low": nan,
            "high": nan,
            **counts,
            "share_pos": nan,
            "positives represented": nan,
            "unsupported weight": float(unsupported),
            "status": "not estimable: part of the target lacks a checked positive",
        }

    def shares(sample, exact=False):
        pos = neg = Fraction(0) if exact else 0.0
        for band, (weight, stand_in, m, c, n) in groups.items():
            mm, cc, nn = sample(band, m, c, n)
            w = Fraction(stand_in, len(mm)) if len(mm) else Fraction(0)
            if not exact:
                w, weight = float(w), float(weight)
            pos_b = (w * int(mm.sum()) + int(cc.sum())) / (w * len(mm) + len(cc))
            neg_b = Fraction(int(nn.sum()), len(nn)) if exact else nn.mean()
            pos, neg = pos + weight * pos_b, neg + weight * neg_b
        return pos, neg

    exact_pos, exact_neg = shares(lambda band, m, c, n: (m, c, n), exact=True)
    rng = np.random.default_rng(seed)

    def redraw(band, m, c, n):
        pick = lambda part: rng.choice(part, size=len(part)) if len(part) else part  # noqa: E731
        return pick(m), pick(c), pick(n)

    boot = np.array([np.subtract(*shares(redraw)) for _ in range(draws)])
    low, high = np.percentile(boot, [2.5, 97.5])
    exact = exact_pos - exact_neg
    represented = sum(stand_in + len(c) for _, stand_in, _, c, _ in groups.values())
    return {
        "gap": float(exact),
        "low": low,
        "high": high,
        "exact": exact,
        **counts,
        "share_pos": float(exact_pos),
        "share_neg": float(exact_neg),
        "positives represented": float(represented),
        "unsupported weight": 0.0,
        "status": "ok",
    }


def positive(sids: pd.Series, outcome: pd.Series) -> pd.Series:
    """The outcome of each startup. A startup without one stops the evaluation, because a missing
    value would otherwise read as True."""
    mapped = sids.map(outcome)
    if mapped.isna().any():
        raise ValueError(f"{int(mapped.isna().sum())} checked startups have no outcome")
    return mapped.astype(bool)


def fires(result: dict, points: int = RULE_POINTS) -> bool:
    """Section 10: a gap of more than 15 points whose 95% interval excludes zero.

    The size is compared in exact fractions, so that 2 of 40 against 8 of 40, exactly 15 points,
    does not fire through a rounding error. A rule that cannot be evaluated stops the run rather
    than read as "does not fire".
    """
    needed = ("count_pos", "n_pos", "count_neg", "n_neg", "low", "high")
    if any(pd.isna(result.get(k)) for k in needed) or min(result["n_pos"], result["n_neg"]) == 0:
        raise ValueError("A rule of section 10 cannot be evaluated: a group is empty.")
    if "exact" in result:  # a weighted gap brings its own exact value
        size = abs(result["exact"])
    else:
        size = abs(
            Fraction(int(result["count_pos"]), int(result["n_pos"]))
            - Fraction(int(result["count_neg"]), int(result["n_neg"]))
        )
    return bool(size > Fraction(points, 100) and (result["low"] > 0 or result["high"] < 0))


def evaluate(
    founders_checked: pd.DataFrame,
    pairs: pd.DataFrame,
    rounds_checked: pd.DataFrame,
    outcome: pd.Series,
    population: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The summary of both passes and the rules of section 10.

    outcome maps each startup id to the outcome after the check. population holds every startup
    of the sample with sid, team, reached_machine (the outcome before the check) and depth.
    The rule on missed co-founders runs twice, both times with the checked positives weighted by
    depth: to the depth mix of all positive teams for H1, which does not control for depth; and to
    the depth mix of the negative teams for H2, whose permutation test runs inside depth levels, so
    that both sides are compared at the same depth (E34). The second weighting replaced the plain
    comparison with the matched positives on 2026-11-16: when the outcome changed, some matched
    positives became negatives and further negatives joined the list without a match.
    Shares split by outcome are only those the plan names, and nothing about function classes:
    the share of technical or business founders among positive and negative teams would be a look
    at H1a before the freeze. Classes and kappa come from function_classes after the freeze.
    """
    rows = []

    def add(measure, group, result):
        rows.append({"measure": measure, "group": group, **result})

    info = population.set_index("sid")
    before = info["reached_machine"]
    teams = founders_checked[founders_checked["team"]].assign(
        positive=lambda d: positive(d["sid"], outcome),
        positive_before=lambda d: positive(d["sid"], before),
        depth=lambda d: d["sid"].map(info["depth"]),
        any_missed=lambda d: d["missed"] > 0,
        any_missed_in_rule=lambda d: d["missed_in_rule"] > 0,
        any_not_founder=lambda d: d["not_founders"] > 0,
        not_checkable=lambda d: ~d["checkable"],
    )

    def by_outcome(measure, frame, column, group="positive", suffix=""):
        pos, neg = frame[frame[group]], frame[~frame[group]]
        hit_pos, hit_neg = int(pos[column].sum()), int(neg[column].sum())
        if not suffix:  # the pooled share does not depend on the split
            add(measure, "all teams", share(hit_pos + hit_neg, len(frame)))
        add(measure, f"positive{suffix}", share(hit_pos, len(pos)))
        add(measure, f"negative{suffix}", share(hit_neg, len(neg)))
        result = gap(hit_pos, len(pos), hit_neg, len(neg))
        add(measure, f"gap, positive minus negative{suffix}", result)
        return result

    add("checked teams", "positive", share(int(teams["positive"].sum()), len(teams)))
    add("checked teams", "negative", share(int((~teams["positive"]).sum()), len(teams)))
    by_outcome("firm could not be checked", teams, "not_checkable")
    checked = teams[teams["checkable"]]
    by_outcome("missed co-founder under the founder rule", checked, "any_missed_in_rule")
    by_outcome(
        "missed co-founder under the founder rule",
        checked,
        "any_missed_in_rule",
        group="positive_before",
        suffix=" before the check",
    )

    def weighted_rule(measure, depth_target):
        result = weighted_gap(
            checked["any_missed_in_rule"],
            checked["depth"],
            checked["positive"],
            checked["positive_before"],
            depth_target,
        )
        add(
            measure,
            "positive",
            {"share": result["share_pos"], "n": result["positives represented"]},
        )
        add(measure, "gap, positive minus negative", {k: result[k] for k in ("gap", "low", "high")})
        return result

    weighted = weighted_rule(
        "missed co-founder under the founder rule, positives weighted to all",
        info.loc[info["team"] & info["reached_machine"], "depth"],
    )
    # The target is the negatives after the check, as section 10 defines negative; a negative
    # turned positive counts once among the positives instead (audit B4, 2026-11-16).
    after = info["reached_machine"].astype(bool).copy()
    known = outcome.index.intersection(after.index)
    after.loc[known] = outcome.loc[known].astype(bool)
    # H2: both sides at the depth mix of the checkable negatives (E52, T02). The earlier weighting
    # added the converted teams on top of positives already weighted to the negatives, so the
    # positive side stood for more teams than it should, with another depth mix (Astra, run 4).
    same_depth = standardised_gap(
        checked["any_missed_in_rule"],
        checked["depth"],
        checked["positive"],
        checked["positive_before"],
        info.loc[info["team"] & info["reached_machine"], "depth"],
    )
    label = "missed co-founder under the founder rule, standardised to the negatives' depth"
    add(
        label,
        "positive",
        {"share": same_depth["share_pos"], "n": same_depth["positives represented"]},
    )
    add(label, "negative", {"share": same_depth.get("share_neg"), "n": same_depth["n_neg"]})
    add(label, "gap, positive minus negative", {k: same_depth[k] for k in ("gap", "low", "high")})
    add(
        label,
        "target weight without a checked positive",
        {"share": same_depth["unsupported weight"]},
    )
    by_outcome("missed co-founder, any joining date", checked, "any_missed")
    by_outcome("listed person who is no founder", teams, "any_not_founder")
    solos = founders_checked[~founders_checked["team"] & founders_checked["checkable"]]
    add("solo case that is a team", "solo cases", share(int(solos["true_team"].sum()), len(solos)))

    known = pairs[pairs["hand"].notna()]
    add(
        "listed person without a machine function",
        "all teams",
        share(int(known["machine"].eq("unknown").sum()), len(known)),
    )
    compared = known[known["machine"] != "unknown"]
    compared = compared.assign(
        positive=positive(compared["sid"], outcome), correct=compared["hand"] == compared["machine"]
    )
    add("function agrees", "all teams", share(int(compared["correct"].sum()), len(compared)))
    for group, label in ((True, "positive"), (False, "negative")):
        part = compared[compared["positive"] == group]
        add("function agrees", label, share(int(part["correct"].sum()), len(part)))
    function = cluster_gap(compared["correct"], compared["sid"], compared["positive"])
    add("function agrees", "gap, positive minus negative", function)

    negatives = rounds_checked[rounds_checked["team"] & ~rounds_checked["reached_machine"]]
    positives = rounds_checked[rounds_checked["team"] & rounds_checked["reached_machine"]]
    for label, part in (
        ("negative before the check", negatives),
        ("positive before the check", positives),
    ):
        # A yes with a source and an eligible date. Among negatives each one is confirmed by a
        # person (the report stops otherwise); among positives nobody confirmed it (DR06).
        add(
            "yes that counts in the round sheet",
            label,
            share(int(part["verified"].sum()), len(part)),
        )
        add("yes without a source", label, share(int(part["yes_without_source"].sum()), len(part)))
        add("no priced round found", label, share(int(part["answer"].eq("no").sum()), len(part)))
        add("unclear", label, share(int(part["answer"].eq("unclear").sum()), len(part)))
        add("round after March 2026, not counted", label, share(int(part["late"].sum()), len(part)))
        add(
            "yes with an uncertain date or before the first financing, not counted",
            label,
            share(int(part["uncertain"].sum()), len(part)),
        )

    skip = ("exact", "share_pos", "share_neg", "positives represented", "unsupported weight")
    weighted_row = {k: v for k, v in weighted.items() if k not in skip}
    same_depth_row = {k: v for k, v in same_depth.items() if k not in skip}
    rules = pd.DataFrame(
        [
            {
                "rule": "missed co-founders, all positives",
                "applies to": "; ".join(RULES["missed co-founders, all positives"]),
                **weighted_row,
                "fires": fires(weighted),
            },
            {
                "rule": "missed co-founders, same depth",
                "applies to": "; ".join(RULES["missed co-founders, same depth"]),
                **same_depth_row,
                "fires": fires(same_depth),
            },
            {
                "rule": "function",
                "applies to": "; ".join(RULES["function"]),
                **function,
                "fires": fires(function),
            },
        ]
    ).set_index("rule")
    columns = ["measure", "group", "count", "n", "share", "low", "high", "gap"]
    return pd.DataFrame(rows).reindex(columns=columns), rules


def mix_flips(
    first: pd.DataFrame,
    key: pd.DataFrame,
    founders: pd.DataFrame,
    first_month: pd.Series,
    outcome: pd.Series,
) -> pd.DataFrame:
    """How often the H1a flag changes when the hand check corrects a team's founders (E48).

    Counted on checked teams after the freeze, pooled and by outcome. Listed people who are no
    founders leave; missed co-founders under the founder rule join, with a function read from their
    role at the startup by the same keyword rule as the job titles (a CTO is technical). This is an
    approximation: the machine reads a founder's career before the startup, the role is what the
    research found. A rise from no to yes among positives more often than among negatives means
    the scrape understates H1a; the reverse, that it overstates it. Decides nothing.
    """
    from teamcomp.features import job_function

    machine = founders.set_index(["sid", "founder_id"])["function"]
    by_team = founders.groupby("sid")["function"].agg(set)
    merged = first.merge(key[["check_id", "sid", "team"]], on="check_id", validate="one_to_one")
    rows = []
    for row in merged.itertuples():
        if not row.team or not checkable(row.real_founders):
            continue
        users = entries(row.profiles, ";")
        dropped = {number(p) for p in entries(row.not_founders_among_identified)}
        kept = [
            machine.get((row.sid, founder_id(user)), "")
            for position, user in enumerate(users, start=1)
            if position not in dropped
        ]
        roles, joins = entries(row.missed_founder_roles), entries(row.missed_founder_joined)
        missed = max(len(roles), len(joins))
        roles = roles + [""] * (missed - len(roles))
        months = [month(j)[0] for j in joins] + [None] * (missed - len(joins))
        limit = first_month[row.sid] + JOIN_TOLERANCE
        added = [
            job_function(role) if role else ""
            for role, joined in zip(roles, months, strict=True)
            if joined is None or joined <= limit
        ]
        mix = {"technical", "business"}
        rows.append(
            {
                "reached": bool(outcome[row.sid]),
                "before": mix <= by_team.get(row.sid, set()),
                "after": mix <= set(kept + added),
                "missed added": len(added),
                "missed without a function": sum(f not in mix for f in added),
            }
        )
    table = pd.DataFrame(rows)
    out = []
    for label, part in (
        ("all checked teams", table),
        ("positive", table[table["reached"]]),
        ("negative", table[~table["reached"]]),
    ):
        out.append(
            {
                "group": label,
                "teams": len(part),
                "no to yes": int((~part["before"] & part["after"]).sum()),
                "yes to no": int((part["before"] & ~part["after"]).sum()),
                "missed added": int(part["missed added"].sum()),
                "missed without a function": int(part["missed without a function"].sum()),
            }
        )
    return pd.DataFrame(out)


def function_classes(pairs: pd.DataFrame) -> pd.DataFrame:
    """Agreement per class, kappa and the technical-plus-business flag, pooled over all checked
    teams. These describe the measure and decide nothing, so they are written after the freeze:
    class counts among the checked teams, which include the negatives,
    set beside the counts over all
    teams, would let one back out the classes by outcome.
    """
    rows = []
    known = pairs[pairs["hand"].notna()]
    compared = known[known["machine"] != "unknown"]
    correct = compared["hand"] == compared["machine"]
    for side in ("hand", "machine"):
        for name, part in compared.groupby(side):
            right = int((part["hand"] == part["machine"]).sum())
            rows.append(
                {"measure": f"function agrees, by {side} {name}", **share(right, len(part))}
            )
    kappa = cohen_kappa_score(compared["hand"], compared["machine"]) if len(compared) else np.nan
    rows.append({"measure": "function kappa", "share": kappa, "n": len(compared)})
    rows.append({"measure": "function agrees", **share(int(correct.sum()), len(compared))})
    # The model's flag looks at every founder of the team; the hand flag at every class given.
    flags = pairs.groupby("sid").agg(
        hand=("hand", lambda f: {"technical", "business"} <= set(f.dropna())),
        machine=("machine", lambda f: {"technical", "business"} <= set(f)),
    )
    agree = int((flags["hand"] == flags["machine"]).sum())
    rows.append({"measure": "technical-plus-business flag agrees", **share(agree, len(flags))})
    return pd.DataFrame(rows).reindex(columns=["measure", "count", "n", "share", "low", "high"])
