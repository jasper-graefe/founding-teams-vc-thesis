"""Team features at the prediction point.

Everything here is built from the founders' jobs and degrees. Nothing reads the outcome, so the
feature table can be inspected before the plan is frozen. A founder's career ends at the first
financing or at that founder's own start at the startup, whichever comes first.
See ANALYSIS_PLAN.md, sections 4 and 5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from teamcomp.heuristic import prestige_score
from teamcomp.parsing import norm

# Roles beside a career: a board seat is no shared work and says little about what a person does.
SIDE_ROLE = re.compile(
    r"\b(?:board|advisors?|advisers?|advisory|investors?(?! relations)|mentors?|observer"
    r"|volunteer|chairman|chairwoman|chairperson|chair|ambassador|judge|trustee|non executive"
    r"|non-executive|accelerator company|member(?! of (?:the )?(?:technical|research)))\b",
    re.I,
)
# A role word next to one of these is a real job: "Chairman & CEO", "Board Design Engineer".
NOT_SIDE = re.compile(
    r"\b(?:ceo|cto|coo|cfo|chief|managing|executive chairman|engineer|staff|faculty"
    r"|financial advisor|policy advisor)\b",
    re.I,
)
# Learning positions: they can bring two people together, but they are no work.
TRAINEE = re.compile(
    r"\b(?:intern|internship|trainee|student(?! loan)|apprentice"
    r"|summer (?:analyst|associate|fellow)|research assistant|teaching assistant"
    r"|graduate assistant|undergraduate|graduate researcher"
    r"|(?:phd|doctoral) (?:student|candidate|researcher))\b",
    re.I,
)
# A job's function. Role nouns decide first, so that a data scientist in marketing stays technical
# and a managing director in technology stays in business. Domain words decide only without a role.
NOT_A_FUNCTION = re.compile(
    r"\b(professor|lecturer|instructor|teacher|physician|doctor|nurse|attorney|lawyer|counsel"
    r"|recruiter|guard|clerk|landscape)\b"
)
SELLING_ENGINEER = re.compile(r"\b(sales|solutions)\b.*\bengineer|\bengineer\b.*\b(sales)\b")
TECHNICAL_ROLE = re.compile(
    r"\b(engineer|engineering|developer|programmer|scientist|researcher|research associate"
    r"|architect|devops|software designer|hardware designer|biologist|chemist|physicist|cto|cio"
    r"|chief technology officer|chief information officer|chief scientific officer"
    r"|postdoctoral|r d|data analyst)\b"
)
BUSINESS_ROLE = re.compile(
    r"\b(ceo|coo|cfo|cmo|cro|chief executive officer|chief operating officer"
    r"|chief financial officer|chief marketing officer|chief revenue officer|president"
    r"|managing director|general manager|gm|consultant|strategist|analyst|partner|principal"
    r"|associate|banker|accountant|portfolio manager|product)\b"
)
COMMERCIAL_DOMAIN = re.compile(
    r"\b(sales|marketing|market|business development|bizdev|finance|financial|investment|banking"
    r"|account|accounting|commercial|growth|brand|customer|client|partnerships?|strategy|strategic"
    r"|operations|management|business|venture|consulting)\b"
)
TECHNICAL_DOMAIN = re.compile(
    r"\b(software|technical|technology|tech|research|data|systems?|it|web|mobile"
    r"|machine learning|security|hardware|firmware|robotics|electrical|mechanical|analytics)\b"
)
# Seniority of a job, checked in this order. Anything else is level 1.
SENIORITY = [
    (0, r"\b(assistant to|executive assistant|chief of staff to)\b"),
    (3, r"\b(vp|svp|evp|vice president|vice chairman|chief of staff|editor in chief)\b"),
    (2, r"\bassistant professor\b"),
    (3, r"\b(associate professor|professor)\b"),
    (
        4,
        r"\b(ceo|cto|coo|cfo|chief|founder|cofounder|co founder|president|managing partner"
        r"|managing director)\b",
    ),
    (4, r"^(owner|partner)\b(?! manager| engineer)"),
    (3, r"\b(director|head|principal|general manager|gm)\b"),
    (2, r"\b(senior|sr|lead|manager|staff)\b"),
    (0, r"\b(intern|trainee|student|assistant|junior|jr|apprentice)\b"),
]
DEGREE_LEVELS = [
    (0, r"\b(high school|secondary school|master class|masterclass)\b"),
    (3, r"\b(phd|ph d|dphil|d phil|scd|doctorate|doctoral|doctor|md|jd)\b"),
    (2, r"\b(master|masters|msc|ms|ma|mba|meng|m eng|mphil|m tech|mtech|llm|diplom|mestrado)\b"),
    (
        1,
        r"\b(bachelor|bachelors|bs|ba|bsc|bba|beng|b eng|btech|b tech|ab|bfa|be|sb|llb|honours"
        r"|honors|hons|licenciatura|laurea)\b",
    ),
]
# "Science" alone stays out, because a Bachelor of Science says nothing about the field.
STEM = re.compile(
    r"\b(computer|computing|cs|eecs|engineering|physics|math|mathematics|mathematical|statistics"
    r"|biostatistics|bioinformatics|chemistry|chemical|biology|biological|biomedical|biochemistry"
    r"|bioengineering|biotechnology|neuroscience|electrical|electronics|mechanical|materials"
    r"|robotics|data science|artificial intelligence|aeronautics|astronautics"
    r"|information technology|information systems|software|molecular)\b",
    re.I,
)
BUSINESS_FIELD = re.compile(
    r"\b(mba|business|(?<!public )(?<!health )administration|finance|economics|accounting"
    r"|marketing|management|commerce|entrepreneurship)\b",
    re.I,
)
GENERIC_EMPLOYERS = re.compile(
    r"^(self employed|self|freelance|freelancer|independent|stealth|confidential|undisclosed"
    r"|various|startup|early stage startup|none|unemployed|consultant|consulting|private|n a|na"
    r"|entrepreneur|family business|career break)\b"
)
# A cohort is no employer: two founders of one accelerator batch never worked together there.
COHORTS = re.compile(
    r"\b(y combinator|ycombinator|techstars|500 startups|500 global|antler|entrepreneur first"
    r"|plug and play|masschallenge|startx|seedcamp|founders factory|founder institute)\b"
)
LEGAL_SUFFIX = re.compile(
    r"\b(inc|llc|llp|lp|ltd|limited|gmbh|corp|corporation|co|company|plc|ag|sa)$"
)
MIN_SHARE = 1 / 3  # a function must fill this share of a career, or it says little


def job_function(title: object) -> str:
    """technical, business or other, from the words of a job title."""
    text = norm(title).replace("vice president", "").strip()
    if text == "partner" or NOT_A_FUNCTION.search(text):
        return "other"
    if SELLING_ENGINEER.search(text):
        return "business"
    if TECHNICAL_ROLE.search(text):
        return "technical"
    if BUSINESS_ROLE.search(text):
        return "business"
    if COMMERCIAL_DOMAIN.search(text):
        return "business"
    if TECHNICAL_DOMAIN.search(text):
        return "technical"
    return "other"


def seniority(title: object) -> int:
    text = norm(title)
    for level, pattern in SENIORITY:
        if re.search(pattern, text):
            return level
    return 1


def _degree_text(degree: object) -> str:
    """B.S. and M.B.A. keep their letters together."""
    return norm("" if pd.isna(degree) else str(degree).replace(".", ""))


def degree_level(degree: object) -> int:
    """3 doctorate, 2 master, 1 bachelor, 0 anything else."""
    text = _degree_text(degree)
    for level, pattern in DEGREE_LEVELS:
        if re.search(pattern, text):
            return level
    return 0


def is_stem(degree: object) -> bool:
    return bool(STEM.search(_degree_text(degree)))


def degree_function(degrees: pd.Series) -> str:
    """technical or business from the fields of study, empty if they say both or neither."""
    stem = any(is_stem(d) for d in degrees)
    business = any(BUSINESS_FIELD.search(_degree_text(d)) for d in degrees)
    return "technical" if stem and not business else "business" if business and not stem else ""


@dataclass(frozen=True)
class CareerRules:
    """Rules of career construction that a blind count switches one at a time (T28, T44).

    The defaults are the main run; each alternative changes one rule and nothing else.
    open_end_overlap: an open end runs to the cut and can make an overlap. False: an overlap needs
        recorded end dates; a spell without one credits no overlap (DR25).
    name_only_employers: a job without an employer id matches by its name, or by the id that other
        jobs with this name carry. False: only jobs that carry an id match.
    lookup_all_jobs: that name-to-id lookup learns from every job. False: only from jobs that began
        before their founder's cut, so no later job shapes an employer's identity.
    drop_predecessors: the startup under an old name leaves the careers. False: it stays.
    calendar_months: each calendar month counts once for each function whose job covers it, out of
        the months the career covers (main rule since 2026-11-26, E63, after the blind count of
        T44). False: the months of parallel jobs add up, as before.
    keep_inverted: a job that ends before it starts stays, with no length but with its title.
        False: it leaves.
    founder_side_roles: a side role with a founder title stays. False: every side role leaves.
    """

    open_end_overlap: bool = True
    name_only_employers: bool = True
    lookup_all_jobs: bool = True
    drop_predecessors: bool = True
    calendar_months: bool = True
    keep_inverted: bool = True
    founder_side_roles: bool = True


MAIN_RULES = CareerRules()


def employer_name(name: object) -> str:
    text = norm(name)
    while LEGAL_SUFFIX.search(text):
        text = LEGAL_SUFFIX.sub("", text).strip()
    return text


def clean_employers(
    jobs: pd.DataFrame, rules: CareerRules = MAIN_RULES, before_cut: pd.Series | None = None
) -> pd.Series:
    """One key per employer.

    A job carries a LinkedIn id or only a name. The same firm can appear both ways, so a name
    takes the id that other jobs with this name carry. Generic names such as "Self-employed" and
    accelerator cohorts get an empty key and never match. before_cut marks the jobs that began
    before their founder's cut; the lookup uses only these if rules.lookup_all_jobs is False.
    """
    names = jobs["company_name"].map(employer_name)
    has_id = jobs["employer"].map(lambda key: bool(re.fullmatch(r"\d+", str(key))))
    learn = has_id
    if not rules.lookup_all_jobs:
        if before_cut is None:
            raise ValueError("A lookup from jobs before the cut needs before_cut.")
        learn = has_id & before_cut.reindex(jobs.index, fill_value=False).astype(bool)
    known = pd.DataFrame({"name": names[learn], "key": jobs.loc[learn, "employer"].astype(str)})
    known = known[known["name"] != ""]
    lookup = known.groupby("name")["key"].agg(lambda k: k.value_counts().sort_index().idxmax())
    lookup = lookup.to_dict()
    keys = [
        str(key) if identified else lookup.get(name, name) if rules.name_only_employers else ""
        for key, identified, name in zip(jobs["employer"], has_id, names, strict=True)
    ]
    blank = names.map(lambda n: not n or bool(GENERIC_EMPLOYERS.match(n) or COHORTS.search(n)))
    return pd.Series(
        ["" if empty else key for key, empty in zip(keys, blank, strict=True)], index=jobs.index
    )


def prediction_cut(own_start: float, first_month: float) -> float:
    """Where a career ends: at the first financing, or earlier at the founder's own start."""
    return float(np.nanmin([own_start, first_month]))


def career_before(
    jobs: pd.DataFrame, cut: float, sid: str, rules: CareerRules = MAIN_RULES
) -> pd.DataFrame:
    """One founder's jobs elsewhere that began before the cut, with safe dates for overlap.

    A job's end stops at the cut, and a job still open at the scrape ends there too. Side roles
    leave; learning positions stay but carry a flag. A date given only as a year could lie anywhere
    in that year, so safe_start takes its last month and safe_end its first. Two overlaps that are
    certain then still count, and two entries of "2017" do not overlap by construction.
    """
    titles = jobs["title"].fillna("")
    side = titles.str.contains(SIDE_ROLE) & ~titles.str.contains(NOT_SIDE)
    if rules.founder_side_roles:
        side = side & ~jobs["is_founder_title"].astype(bool)
    keep = jobs["start"].notna() & (jobs["start"] < cut) & (jobs["sid_of_job"] != sid) & ~side
    if not rules.keep_inverted:
        keep &= ~(jobs["end"] < jobs["start"])
    career = jobs[keep].copy()
    career["cut_end"] = career["end"].fillna(cut).clip(upper=cut)
    career["cut_end"] = career[["cut_end", "start"]].max(axis=1)
    career["trainee"] = career["title"].fillna("").str.contains(TRAINEE)
    career["cut"] = cut
    career["safe_start"] = career["start"] + 11 * (career["start_precision"] == "year")
    year_end = career["end_precision"] == "year"
    career["safe_end"] = career["cut_end"].where(~year_end, (career["end"] - 11).clip(upper=cut))
    if not rules.open_end_overlap:  # a spell without a recorded end credits no overlap
        open_end = career["end"].isna()
        career.loc[open_end, "safe_end"] = career.loc[open_end, "safe_start"]
    return career


def _months_worked(work: pd.DataFrame) -> int:
    """Months covered by at least one job, so that parallel jobs count once."""
    months: set[int] = set()
    for start, end in zip(work["start"], work["cut_end"], strict=True):
        months.update(range(int(start), int(end)))
    return len(months)


def _function_of(work: pd.DataFrame, rules: CareerRules = MAIN_RULES) -> str:
    """The class with more months, if it fills a fair share of the career."""
    functions = work["title"].map(job_function)
    if rules.calendar_months:  # each calendar month once per function (E63)
        technical = _months_worked(work[functions == "technical"])
        business = _months_worked(work[functions == "business"])
        total = _months_worked(work)
    else:  # the months of parallel jobs add up
        durations = (work["cut_end"] - work["start"]).clip(lower=0)
        technical = durations[functions == "technical"].sum()
        business = durations[functions == "business"].sum()
        total = durations.sum()
    enough = max(technical, business) >= MIN_SHARE * total and total > 0
    if not enough or technical == business:
        return ""
    return "technical" if technical > business else "business"


def founder_features(career: pd.DataFrame, rules: CareerRules = MAIN_RULES) -> dict:
    work = career[~career["trainee"]].sort_values(["start", "title"], kind="stable")
    return {
        "experience": _months_worked(work) / 12 if len(work) else np.nan,
        "seniority": seniority(work["title"].iloc[-1]) if len(work) else np.nan,
        "prior_founder": bool(work["is_founder_title"].any()),
        "function_title": _function_of(work, rules),
        "function_recent": _function_of(work.tail(3), rules),
        "no_prior_job": work.empty,
    }


def overlap_months(a: pd.DataFrame, b: pd.DataFrame, safe: bool = True) -> int:
    """Longest time two careers ran side by side at one employer, within both careers."""
    best = 0
    start, end = ("safe_start", "safe_end") if safe else ("start", "cut_end")
    for one in a.to_dict("records"):
        if not one["employer_key"]:
            continue
        for two in b[b["employer_key"] == one["employer_key"]].to_dict("records"):
            best = max(best, int(min(one[end], two[end]) - max(one[start], two[start])))
    return best


def recent_overlap(a: pd.DataFrame, b: pd.DataFrame, within: int = 12) -> bool:
    """Did a shared stretch of work end shortly before the earlier of the two cuts?"""
    for one in a.to_dict("records"):
        if not one["employer_key"]:
            continue
        for two in b[b["employer_key"] == one["employer_key"]].to_dict("records"):
            end = min(one["safe_end"], two["safe_end"])
            if end - max(one["safe_start"], two["safe_start"]) >= 1:
                if end >= min(one["cut"], two["cut"]) - within:
                    return True
    return False


def same_employer(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Did two careers ever include the same employer, at any time?"""
    return bool((set(a["employer_key"]) & set(b["employer_key"])) - {""})


def drop_predecessors(careers: list[pd.DataFrame], within: int = 12) -> list[pd.DataFrame]:
    """Take out the startup under another name.

    If two founders hold a founder title at one employer until shortly before they start, this is
    most likely the startup itself under an old name or page, not an earlier venture.
    """
    drop: list[set] = [set() for _ in careers]
    for i, j in combinations(range(len(careers)), 2):
        a = careers[i][careers[i]["is_founder_title"].astype(bool)]
        b = careers[j][careers[j]["is_founder_title"].astype(bool)]
        for key in (set(a["employer_key"]) & set(b["employer_key"])) - {""}:
            one, two = a[a["employer_key"] == key], b[b["employer_key"] == key]
            limit = min(one["cut"].iloc[0], two["cut"].iloc[0]) - within
            if one["cut_end"].max() >= limit and two["cut_end"].max() >= limit:
                drop[i].update(one.index)
                drop[j].update(two.index)
    return [c.drop(index=list(d)) for c, d in zip(careers, drop, strict=True)]


def team_careers(
    team: pd.DataFrame,
    sid: str,
    first_month: float,
    by_founder: dict,
    no_jobs: pd.DataFrame,
    rules: CareerRules = MAIN_RULES,
) -> list[pd.DataFrame]:
    """The careers of one team, in the order of its rows. M1, M3 and M4 all start from here."""
    careers = []
    for row in team.itertuples():
        cut = prediction_cut(row.start, first_month)
        careers.append(career_before(by_founder.get(row.founder_id, no_jobs), cut, sid, rules))
    return drop_predecessors(careers) if rules.drop_predecessors else careers


def jobs_before_cut(jobs: pd.DataFrame, members: pd.DataFrame, startups: pd.DataFrame) -> pd.Series:
    """True for jobs that began before their founder's cut, for the lookup of CareerRules."""
    first = startups.set_index("sid")["first_month"]
    cuts = {
        row.founder_id: prediction_cut(row.start, first.get(row.sid, np.nan))
        for row in members.itertuples()
    }
    return jobs["start"] < jobs["founder_id"].map(cuts)


def fold_groups(members: pd.DataFrame) -> pd.Series:
    """A group id per startup: startups that share a founder stay together."""
    parent = {sid: sid for sid in members["sid"].unique()}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    for sids in members.groupby("founder_id")["sid"].unique():
        for other in sids[1:]:
            parent[find(other)] = find(sids[0])
    return pd.Series({sid: find(sid) for sid in parent}, name="group")


FEATURE_SETS = {
    "M0": [
        "year",
        "region_americas",
        "sector_it",
        "sector_health",
        "round_seed",
        "round_accel",
        "log_first_size",
        "first_size_missing",
    ],
    "M1": ["experience", "seniority", "prior_founder", "degree", "stem", "thin_profile"],
    "M2": ["three_plus"],
    "M3": ["tech_plus_business", "concurrent"],
    "M4": ["similarity"],
}
SEED_ROUNDS = {"Seed Round", "Angel (individual)"}


def context_features(startups: pd.DataFrame) -> pd.DataFrame:
    """M0: what an investor knows about the deal, and the team's size."""
    out = pd.DataFrame(index=startups.index)
    out["sid"] = startups["sid"]
    out["year"] = startups["first_year"].astype(float)
    out["region_americas"] = (startups["region"] == "Americas").astype(int)
    out["sector_it"] = (startups["sector"] == "Information Technology").astype(int)
    out["sector_health"] = (startups["sector"] == "Healthcare").astype(int)
    out["round_seed"] = startups["first_type"].isin(SEED_ROUNDS).astype(int)
    out["round_accel"] = (startups["first_type"] == "Accelerator/Incubator").astype(int)
    out["log_first_size"] = np.log1p(startups["first_size"].astype(float).fillna(0))
    out["first_size_missing"] = startups["first_size"].isna().astype(int)
    out["three_plus"] = (startups["n_founders"] >= 3).astype(int)
    return out


def _best(careers: list[pd.DataFrame], measure, default=0):
    return max((measure(a, b) for a, b in combinations(careers, 2)), default=default)


def _blau(functions: pd.Series) -> float:
    """Blau index over the founders' functions: 0 if all alike, higher the more evenly mixed."""
    shares = functions.replace("", "unknown").value_counts(normalize=True)
    return float(1 - (shares**2).sum())


def pure_kinds(founders: pd.DataFrame) -> pd.Series:
    """Mixed teams against fully classified pure teams, for the comparison of E46 and E59 (T14).

    "mixed": a technical and a business founder are observed, even if a further founder's function
    is unknown. "technical only" and "business only": every founder has that one function. Every
    other team, a pure kind with an unknown founder or no known function, is "excluded", because an
    unknown founder could make it mixed.
    """

    def kind(functions: list) -> str:
        known = set(functions)
        if {"technical", "business"} <= known:
            return "mixed"
        if known == {"technical"}:
            return "technical only"
        if known == {"business"}:
            return "business only"
        return "excluded"

    return founders.groupby("sid")["function"].agg(lambda f: kind(list(f))).rename("pure_kind")


def similarity_thirds(values: pd.Series) -> pd.Series | None:
    """Low, middle and high thirds of career similarity, with equal values in the same third (T46).

    The cut points are the 1/3 and 2/3 quantiles (pandas' qcut), and a team goes to the third its
    value falls in, so equal values never split by row order, which could invent a contrast. If two
    cut points coincide or a third stays empty, three groups cannot be formed: the function returns
    None, and the caller reports the rows on thirds as unavailable.
    """
    try:
        thirds = pd.qcut(values, 3, labels=["low", "middle", "high"])
    except ValueError:  # two cut points coincide
        return None
    if thirds.value_counts().reindex(["low", "middle", "high"], fill_value=0).min() == 0:
        return None
    return thirds


def degrees_by_financing(
    degrees: pd.DataFrame, first_month: float, first_year: float, same_year: bool = True
) -> pd.DataFrame:
    """The degrees that count at the first financing; one rule for every use of degrees (E54, T09).

    An undated degree stays in. A degree whose profile gives the month counts if it ended by the
    financing month, that month included. A degree with a year only counts if it ended in an
    earlier year; one that ended in the financing year itself stays in as a stated assumption
    (same_year=True), which a sensitivity drops.
    """
    year = degrees["end_year"]
    month = degrees["end_month"] if "end_month" in degrees else pd.Series(np.nan, degrees.index)
    month = pd.to_numeric(month, errors="coerce")
    known = month.notna()
    keep = year.isna() | (known & (month <= first_month)) | (~known & (year < first_year))
    if same_year:
        keep |= ~known & (year == first_year)
    return degrees[keep]


def team_features(
    startups: pd.DataFrame,
    members: pd.DataFrame,
    jobs: pd.DataFrame,
    education: pd.DataFrame,
    same_year_degrees: bool = True,
    rules: CareerRules = MAIN_RULES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per team and one per founder. Takes no outcome, and adds none."""
    before = None if rules.lookup_all_jobs else jobs_before_cut(jobs, members, startups)
    jobs = jobs.assign(employer_key=clean_employers(jobs, rules, before))
    education = education.assign(
        level=education["degree"].map(degree_level), stem=education["degree"].map(is_stem)
    )
    info = startups.set_index("sid")
    by_founder = dict(tuple(jobs.groupby("founder_id")))
    by_degree = dict(tuple(education.groupby("founder_id")))
    no_jobs, no_degrees = jobs.iloc[0:0], education.iloc[0:0]
    founder_rows, team_rows = [], []
    for sid, team in members[members["sid"].isin(startups["sid"])].groupby("sid"):
        careers = team_careers(team, sid, info.loc[sid, "first_month"], by_founder, no_jobs, rules)
        works = [c[~c["trainee"]] for c in careers]
        scores = []
        for founder, career in zip(team["founder_id"], careers, strict=True):
            degrees = degrees_by_financing(
                by_degree.get(founder, no_degrees),
                info.loc[sid, "first_month"],
                info.loc[sid, "first_year"],
                same_year_degrees,
            )
            scores.append(prestige_score(career[~career["trainee"]], degrees))
            founder_rows.append(
                {
                    "sid": sid,
                    "founder_id": founder,
                    **founder_features(career, rules),
                    "degree": degrees["level"].max() if len(degrees) else 0,
                    "stem": bool(degrees["stem"].any()),
                    "function_degree": degree_function(degrees["degree"]),
                    "has_education": len(degrees) > 0,
                }
            )
        no_founder_jobs = [w[~w["is_founder_title"].astype(bool)] for w in works]
        team_rows.append(
            {
                "sid": sid,
                "overlap": _best(works, overlap_months),
                "overlap_loose": _best(works, lambda a, b: overlap_months(a, b, safe=False)),
                "overlap_with_trainees": _best(careers, overlap_months),
                "overlap_no_founder_jobs": _best(no_founder_jobs, overlap_months),
                "recent_overlap": bool(_best(works, recent_overlap, default=False)),
                "ever_same_employer": bool(_best(works, same_employer, default=False)),
                "prestige": max(scores),
            }
        )
    founders = pd.DataFrame(founder_rows)
    # Titles decide; where they say nothing, the field of study fills in.
    founders["function"] = founders["function_title"].where(
        founders["function_title"] != "", founders["function_degree"]
    )
    grouped = founders.groupby("sid")
    means = grouped[["experience", "seniority", "prior_founder", "degree", "stem"]].mean()
    means[["experience", "seniority"]] = means[["experience", "seniority"]].fillna(0)
    means["thin_profile"] = grouped["no_prior_job"].any().astype(int)
    means["function_unknown"] = grouped["function"].agg(lambda f: int("" in set(f)))
    for suffix, source in (
        ("title", "function_title"),
        ("degree", "function_degree"),
        ("recent", "function_recent"),
    ):
        means[f"function_unknown_{suffix}"] = grouped[source].agg(lambda f: int("" in set(f)))
    for column, source in (
        ("tech_plus_business", "function"),
        ("tech_plus_business_title", "function_title"),
        ("tech_plus_business_degree", "function_degree"),
        ("tech_plus_business_recent", "function_recent"),
    ):
        means[column] = grouped[source].agg(lambda f: int({"technical", "business"} <= set(f)))
    means["function_variety"] = grouped["function"].agg(_blau)
    teams = (
        context_features(startups)
        .merge(means.reset_index(), on="sid")
        .merge(pd.DataFrame(team_rows), on="sid")
    )
    teams["concurrent"] = (teams["overlap"] >= 1).astype(int)
    teams["concurrent_12_months"] = (teams["overlap"] >= 12).astype(int)
    teams["concurrent_with_trainees"] = (teams["overlap_with_trainees"] >= 1).astype(int)
    teams["concurrent_no_founder_jobs"] = (teams["overlap_no_founder_jobs"] >= 1).astype(int)
    teams["concurrent_loose"] = (teams["overlap_loose"] >= 1).astype(int)
    teams["group"] = teams["sid"].map(fold_groups(members))
    return teams, founders
