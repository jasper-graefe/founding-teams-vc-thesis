"""Build the analysis sample: founders per startup, link to PitchBook, filters, outcome."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from teamcomp import pseudonym
from teamcomp.config import data_dir, interim_dir
from teamcomp.parsing import (
    CB_SERIES_A_PLUS,
    EARLY,
    LATER,
    MONEY_THRESHOLD,
    OPAQUE_LAST_DEALS,
    PRE_A,
    domain,
    employer_key,
    is_founder_title,
    iso_month,
    li_key,
    month_index,
    norm,
    year,
)

PITCHBOOK_COLUMNS = [
    "CompanyID",
    "FirstFinancingDealID",
    "LastFinancingDealID",
    "CompanyName",
    "HQCountry",
    "HQGlobalRegion",
    "PrimaryIndustrySector",
    "linkedin_company_slug",
    "website_domain",
    "YearFounded",
    "FirstFinancingDate",
    "FirstFinancingDealType",
    "FirstFinancingSize",
    "LastFinancingDate",
    "LastFinancingDealType",
    "OwnershipStatus",
    "BusinessStatus",
    "TotalRaised",
]
LAST_COHORT = 2020  # every startup has at least five years of follow-up to March 2026
TEMPORAL_SPLIT = 2017  # last year of the training data in the later-cohort check
JOIN_TOLERANCE = 12  # months after the first financing, see cut_at_financing
EARLIEST_START = 1970 * 12  # a founder job dated earlier is a typing error
DEPTH_LEVELS = ["none", "1-2", "3-4", "5+"]
C_LEVEL = re.compile(r"\b(ceo|cto|coo|cfo|chief \w+ officer|president|managing director)\b", re.I)
NOT_C_LEVEL = re.compile(r"\b(vice president|vp|assistant|intern|advisor|board)\b", re.I)


def _load_json(name: str):
    with open(data_dir() / "qiwei" / name, encoding="utf-8-sig") as f:
        return json.load(f)


def load_startups() -> tuple[dict, dict, dict]:
    """LinkedIn company pages, plus lookups from URL key and from name to a startup id."""
    startups, by_key, by_name = {}, {}, {}
    for i, page in enumerate(_load_json("combined_company.json")):
        sid = f"s{i}"
        slug = str(page.get("universalName") or "").lower()
        numeric = str(page.get("entityUrn", "")).rsplit(":", 1)[-1]
        if slug and slug in by_key:  # a repeated page: the first one stands for the company
            continue
        startups[sid] = {
            "slug": slug,
            "domain": domain((page.get("callToAction") or {}).get("url")),
            "founded_li": (page.get("foundedOn") or {}).get("year"),
            "staff": page.get("staffCount"),
            "name": norm(page.get("name")),
            "cb_last_round": ((page.get("fundingData") or {}).get("lastFundingRound") or {}).get(
                "fundingType"
            ),
        }
        for key in (slug, numeric):
            if key:
                by_key[key] = sid
        if norm(page.get("name")):  # a name of symbols only would match every empty job name
            by_name.setdefault(norm(page.get("name")), sid)
    return startups, by_key, by_name


def load_profiles() -> dict[str, dict]:
    """All scraped profiles, deduplicated by LinkedIn username."""
    profiles: dict[str, dict] = {}
    for name in ("combined_company_10000.json", "combined_profiles.json"):
        for p in _load_json(name):
            profiles.setdefault(p.get("username"), p)
    for name in ("employee_profiles.json", "founders.json"):
        for plist in _load_json(name).values():
            for p in plist:
                profiles.setdefault(p.get("username"), p)
    return profiles


def startup_of(job: dict, by_key: dict, by_name: dict) -> str | None:
    """The startup a job belongs to.

    A job with a LinkedIn company id is decided by that id: if it matches no page, the job is at
    another company, even if the name happens to be the same. Only jobs without an id fall back
    on the name.
    """
    key = li_key(job.get("company_linked_url"))
    return by_key.get(key) if key else by_name.get(norm(job.get("company_name")))


def name_links(profiles: dict, startups: dict, by_name: dict, teams: dict) -> dict[str, int]:
    """How founders of the given teams are tied to their startup by name alone (T33).

    teams maps a startup id to its founders. A founder job without a LinkedIn company id falls back
    on the company name, and a name that several company pages share takes the first of them.
    """
    pages_per_name = Counter(info["name"] for info in startups.values() if info["name"])
    jobs, ambiguous = 0, set()
    for sid, users in teams.items():
        for user in users:
            for job in profiles[user].get("experience") or []:
                name = norm(job.get("company_name"))
                if li_key(job.get("company_linked_url")) or by_name.get(name) != sid:
                    continue
                if is_founder_title(job.get("title")):
                    jobs += 1
                    if pages_per_name[name] > 1:
                        ambiguous.add(sid)
    return {"founder jobs tied by name alone": jobs, "teams with an ambiguous name": len(ambiguous)}


def verify_hand_check_identity(
    filled: pd.DataFrame, listing: pd.DataFrame, key_used: pd.DataFrame, key_new: pd.DataFrame
) -> None:
    """Each check_id names the same firm in the filled sheet and in the list drawn anew, and the
    key drawn anew equals the key the labels were applied with (T33). Stops on any difference."""
    columns = ["company", "website"]
    merged = filled[["check_id", *columns]].merge(
        listing[["check_id", *columns]], on="check_id", suffixes=("_filled", "_list")
    )
    if len(merged) != len(filled):
        raise ValueError("Check ids of the filled sheet are missing from the list drawn anew.")
    for column in columns:
        a = merged[f"{column}_filled"].fillna("").astype(str).str.strip()
        b = merged[f"{column}_list"].fillna("").astype(str).str.strip()
        if (a != b).any():
            raise ValueError(f"{int((a != b).sum())} check ids name another {column} than drawn.")
    used = key_used[["check_id", "sid"]].sort_values("check_id").reset_index(drop=True)
    new = key_new[["check_id", "sid"]].sort_values("check_id").reset_index(drop=True)
    if not used.equals(new):
        raise ValueError("The key drawn anew differs from the key the labels were applied with.")


def founders_by_startup(
    profiles: dict, by_key: dict, by_name: dict, word_only: bool = False
) -> dict[str, set[str]]:
    founders: dict[str, set[str]] = defaultdict(set)
    for user, p in profiles.items():
        for job in p.get("experience") or []:
            sid = startup_of(job, by_key, by_name)
            if sid and is_founder_title(job.get("title"), word_only=word_only):
                founders[sid].add(user)
    return founders


def founder_starts(
    profiles: dict, by_key: dict, by_name: dict, word_only: bool = False
) -> dict[tuple[str, str], int | None]:
    """When each founder joined each startup, in months. None if undated.

    The earliest job at the startup counts, whatever its title: someone who was CEO from 2014 and
    calls the job Founder from 2018 was there in 2014.
    """
    starts: dict[tuple[str, str], int | None] = {}
    for user, p in profiles.items():
        here: dict[str, list] = defaultdict(list)
        for job in p.get("experience") or []:
            sid = startup_of(job, by_key, by_name)
            if sid:
                month = month_index(job.get("start_date"))[0]
                month = month if month is None or month >= EARLIEST_START else None
                here[sid].append((month, is_founder_title(job.get("title"), word_only=word_only)))
        for sid, entries in here.items():
            if any(founder for _, founder in entries):
                months = [month for month, _ in entries if month is not None]
                starts[(sid, user)] = min(months) if months else None
    return starts


def founder_ends(profiles: dict, by_key: dict, by_name: dict) -> dict[tuple[str, str], int]:
    """When a person's last job at a startup ended. A job still open leaves the person out."""
    ends: dict[tuple[str, str], list] = defaultdict(list)
    for user, p in profiles.items():
        for job in p.get("experience") or []:
            sid = startup_of(job, by_key, by_name)
            if sid:
                ends[(sid, user)].append(month_index(job.get("end_date"), end=True)[0])
    return {key: max(months) for key, months in ends.items() if None not in months}


def cut_at_financing(
    sample: pd.DataFrame,
    starts: dict,
    tolerance: int | None = JOIN_TOLERANCE,
    ends: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Keep the founders in place at the first financing, the prediction point.

    A founder counts if the founder job began no later than tolerance months after the first
    financing. The tolerance exists because co-founders often enter the date they went full time,
    and many go full time once the seed money arrives. An undated job stays in. Someone who had
    already left by the first financing is out. Startups without a founder left drop out, and team
    status is set anew. tolerance=None keeps everyone.
    """
    first = dict(zip(sample["sid"], sample["first_month"], strict=True))
    ends = ends or {}
    kept: dict[str, set[str]] = defaultdict(set)
    for (sid, user), month in starts.items():
        if sid not in first or ends.get((sid, user), first[sid]) < first[sid]:
            continue
        if tolerance is None or month is None or month <= first[sid] + tolerance:
            kept[sid].add(user)
    out = sample[sample["sid"].isin(kept)].copy()
    out["n_founders"] = out["sid"].map(lambda sid: len(kept[sid]))
    out["team"] = out["n_founders"] >= 2
    return out, dict(kept)


def profiles_per_startup(profiles: dict, by_key: dict, by_name: dict) -> dict[str, int]:
    """How many scraped people ever worked at each startup.

    This depends on the firm's size at the scrape, long after the first financing. It is a
    diagnostic for how founders enter the data and must never become a model feature.
    """
    counts: dict[str, int] = defaultdict(int)
    for p in profiles.values():
        seen = {startup_of(job, by_key, by_name) for job in p.get("experience") or []}
        for sid in seen - {None}:
            counts[sid] += 1
    return dict(counts)


def add_depth(sample: pd.DataFrame, profiles: dict, by_key: dict, by_name: dict) -> pd.DataFrame:
    """Scrape depth and its levels. A diagnostic, never a model feature (register E18)."""
    counts = sample["sid"].map(profiles_per_startup(profiles, by_key, by_name)).fillna(0)
    out = sample.assign(scrape_depth=counts - sample["n_founders"])
    out["depth"] = pd.cut(out["scrape_depth"], [-1, 0, 2, 4, 10_000], labels=DEPTH_LEVELS)
    return out


def add_staff(sample: pd.DataFrame, startups: dict) -> pd.DataFrame:
    """Firm size on LinkedIn at the scrape. A result of funding, so never a model feature."""
    out = sample.assign(staff=sample["sid"].map(lambda sid: startups[sid]["staff"]).astype(float))
    bands = [-1, 10, 50, 200, np.inf]
    out["size"] = pd.cut(out["staff"], bands, labels=["up to 10", "11-50", "51-200", "over 200"])
    return out


def c_level_people(
    sample: pd.DataFrame, profiles: dict, founders: dict, by_key: dict, by_name: dict
) -> dict[tuple[str, str], int]:
    """People in a C-level role at a startup by the first financing, who are not titled founder.

    A variant: a co-founder who lists only "CTO" stays invisible to the title rule.
    """
    first = dict(zip(sample["sid"], sample["first_month"], strict=True))
    found: dict[tuple[str, str], int] = {}
    for user, p in profiles.items():
        for job in p.get("experience") or []:
            sid = startup_of(job, by_key, by_name)
            if sid not in first or user in founders.get(sid, ()):
                continue
            title = job.get("title") or ""
            month = month_index(job.get("start_date"))[0]
            ended = month_index(job.get("end_date"), end=True)[0]
            is_lead = C_LEVEL.search(title) and not NOT_C_LEVEL.search(title)
            still_there = (
                ended is None or ended >= first[sid]
            )  # the role, not only the person (T09)
            if is_lead and still_there and month is not None and month <= first[sid]:
                found[(sid, user)] = min(month, found.get((sid, user), month))
    return found


def known_month(text: object) -> int | None:
    """A date's month index if the profile states the month, else None; a year alone gives None."""
    index, precision = month_index(text, end=True)
    return index if precision == "month" else None


def working_tables(
    sample: pd.DataFrame,
    in_place: dict,
    starts: dict,
    profiles: dict,
    by_key: dict,
    by_name: dict,
    word_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Members, jobs and degrees of the founders in the sample, with pseudonymous ids."""
    first_month = dict(zip(sample["sid"], sample["first_month"], strict=True))
    members, jobs, degrees = [], [], []
    for sid in sample["sid"]:
        for user in sorted(in_place[sid]):
            fid = pseudonym.founder_id(user)
            start = starts[(sid, user)]
            start = first_month[sid] if start is None else start
            members.append({"sid": sid, "founder_id": fid, "start": start})
            for entry in profiles[user].get("education") or []:
                degrees.append(
                    {
                        "founder_id": fid,
                        "degree": entry.get("degree"),
                        "institution": entry.get("institution"),
                        "end_year": year(entry.get("end_date")),
                        # the month only where the profile gives one (E54, T09)
                        "end_month": known_month(entry.get("end_date")),
                    }
                )
            for job in profiles[user].get("experience") or []:
                begin, begin_precision = month_index(job.get("start_date"))
                end, end_precision = month_index(job.get("end_date"), end=True)
                jobs.append(
                    {
                        "founder_id": fid,
                        "title": job.get("title"),
                        "employer": employer_key(job),
                        "company_name": job.get("company_name"),
                        "is_founder_title": is_founder_title(job.get("title"), word_only=word_only),
                        "sid_of_job": startup_of(job, by_key, by_name),
                        "start": begin,
                        "start_precision": begin_precision,
                        "end": end,
                        "end_precision": end_precision,
                    }
                )
    return (
        pd.DataFrame(members),
        pd.DataFrame(jobs).drop_duplicates(),
        pd.DataFrame(degrees).drop_duplicates(),
    )


def latest_job_start(profiles: dict) -> pd.Series:
    """Newest job start per profile, in months: the scrape cannot be older than the maximum."""
    latest = []
    for p in profiles.values():
        months = [month_index(job.get("start_date"))[0] for job in p.get("experience") or []]
        months = [m for m in months if m is not None]
        if months:
            latest.append(max(months))
    return pd.Series(latest, dtype="int64")


def load_pitchbook() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The full table, and two lookups by slug and domain. Firms without a key are in neither."""
    pb = pd.read_csv(
        data_dir() / "pitchbook" / "pb_company_master.csv.gz",
        usecols=PITCHBOOK_COLUMNS,
        low_memory=False,
    )
    pb["li"] = pb["linkedin_company_slug"].map(
        lambda u: (li_key(u) or str(u).strip("/").split("/")[-1].lower()) if pd.notna(u) else None
    )
    pb["dom"] = pb["website_domain"].str.lower().str.replace(r"^www\.", "", regex=True)
    by_slug = pb[pb["li"].notna()].drop_duplicates("li").set_index("li")
    by_domain = pb[pb["dom"].notna()].drop_duplicates("dom").set_index("dom")
    return pb, by_slug, by_domain


def link_to_pitchbook(founders, startups, by_slug, by_domain) -> pd.DataFrame:
    """One row per startup with founders that has a PitchBook match, by slug first, then domain."""
    rows = []
    for sid, users in founders.items():
        s = startups[sid]
        if s["slug"] in by_slug.index:
            hit, method = by_slug.loc[s["slug"]], "slug"
        elif s["domain"] and s["domain"] in by_domain.index:
            hit, method = by_domain.loc[s["domain"]], "domain"
        else:
            continue
        first, last = hit["FirstFinancingDealType"], hit["LastFinancingDealType"]
        own, business = str(hit["OwnershipStatus"]), str(hit["BusinessStatus"])
        public = "Publicly Held" in own or last == "IPO"
        rows.append(
            {
                "sid": sid,
                "pb_id": hit["CompanyID"],
                "link_method": method,
                "n_founders": len(users),
                "name_similarity": SequenceMatcher(
                    None, s["name"], norm(hit["CompanyName"])
                ).ratio(),
                "country": hit["HQCountry"],
                "region": hit["HQGlobalRegion"],
                "sector": hit["PrimaryIndustrySector"],
                "founded_li": s["founded_li"],
                "founded_pb": hit["YearFounded"] if pd.notna(hit["YearFounded"]) else None,
                "first_type": first,
                "first_year": year(hit["FirstFinancingDate"]),
                "first_month": iso_month(hit["FirstFinancingDate"]),
                "first_size": hit["FirstFinancingSize"],
                "last_type": last,
                "total_raised": hit["TotalRaised"],
                "pre_a_start": first in PRE_A,
                "cb_last_round": s["cb_last_round"],
                "reached_pitchbook": first in EARLY | LATER or last in EARLY | LATER or public,
                "reached_crunchbase": s["cb_last_round"] in CB_SERIES_A_PLUS,
                "reached_money": pd.notna(hit["TotalRaised"])
                and hit["TotalRaised"] >= MONEY_THRESHOLD,
                "reached_later": first in LATER or last in LATER or public,
                "exit": public or own.startswith("Acquired"),
                "failed": "Out of Business" in own
                or business.startswith(("Out of Business", "Bankruptcy")),
                "last_is_ma": last in {"Merger/Acquisition", "Buyout/LBO"},
            }
        )
    linked = pd.DataFrame(rows)
    # Outcome (E1, since 2026-11-16): PitchBook or Crunchbase shows the stage. PitchBook's table
    # holds only the first and the last deal, so rounds in between are invisible when the last deal
    # is, say, a secondary or a loan; the check of the negatives covers that. Capital raised is a
    # variant, because USD 10 million does not mean a firm reached Early Stage VC.
    linked["reached_early"] = linked["reached_pitchbook"] | linked["reached_crunchbase"]
    linked["reached_listed"] = linked["reached_early"] | linked["reached_money"]
    return linked


def build_sample(
    linked: pd.DataFrame, n_with_founders: int, last_cohort: int = LAST_COHORT
) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply the sample filters and return the sample with the funnel."""
    dated = linked[linked["first_year"].notna()]
    pre_a = dated[dated["pre_a_start"]]
    sample = pre_a[pre_a["first_year"] <= last_cohort].copy()
    sample["team"] = sample["n_founders"] >= 2
    funnel = [
        ("Startups with at least one identified founder", n_with_founders),
        ("... linked to PitchBook", len(linked)),
        ("... with a dated first financing", len(dated)),
        ("... whose first financing precedes Series A", len(pre_a)),
        (f"... and took place by {last_cohort}", len(sample)),
        ("... of which teams of two or more founders", int(sample["team"].sum())),
    ]
    return sample, funnel


def hand_check_list(
    sample: pd.DataFrame,
    startups: dict,
    founders: dict,
    solo_per_outcome: int = 10,
    seed: int = 2026,
    drawn_on: str = "reached_listed",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two sheets for the check by hand, and the key that says where each row comes from.

    The negative teams limit the analysis, so all of them are on the list, each with one positive
    team from the same scrape depth band and period, plus a few solo cases by outcome. The first
    sheet asks only about founders and function, and hides outcome and depth. The second asks about
    priced rounds and comes after the first is done, because looking up a firm's funding would
    colour the first. The sheets hold personal data and stay in the local data folder. Expects the
    columns depth, first_year, reached_machine and the column named by drawn_on.

    The list was drawn on 2026-11-08 under the outcome of that day, which also counted USD 10
    million raised (drawn_on). When the outcome became PitchBook or Crunchbase alone, the list kept
    its rows and gained, at the end, the negative teams not yet on it, so the research already done
    stays valid. Rows that changed sides keep their check_id. The key holds the current outcome.
    """
    rng = np.random.default_rng(seed)
    frame = sample.assign(late=sample["first_year"] > TEMPORAL_SPLIT)
    negatives = frame[frame["team"] & ~frame[drawn_on]]
    pool = frame[frame["team"] & frame[drawn_on]].copy()
    picked = []
    for row in negatives.itertuples():
        if pool.empty:
            break
        same_band = pool[pool["depth"] == row.depth]
        same_cell = same_band[same_band["late"] == row.late]
        candidates = next(c for c in (same_cell, same_band, pool) if len(c))
        choice = candidates.index[rng.integers(len(candidates))]
        picked.append(choice)
        pool = pool.drop(choice)
    solos = frame[~frame["team"]].groupby(drawn_on, group_keys=False)
    drawn = pd.concat(
        [negatives, frame.loc[picked], solos.sample(solo_per_outcome, random_state=seed)]
    )
    drawn = drawn.sample(frac=1, random_state=seed)
    added = frame[frame["team"] & ~frame["reached_machine"] & ~frame.index.isin(drawn.index)]
    drawn = pd.concat([drawn, added.sample(frac=1, random_state=seed)]).reset_index(drop=True)
    drawn["check_id"] = range(1, len(drawn) + 1)
    founder_rows, round_rows = [], []
    for row in drawn.itertuples():
        info = startups[row.sid]
        linkedin = f"https://www.linkedin.com/company/{info['slug']}/"
        founder_rows.append(
            {
                "check_id": row.check_id,
                "company": info["name"],
                "linkedin": linkedin,
                "website": info["domain"],
                "identified_founders": row.n_founders,
                "profiles": "; ".join(sorted(founders[row.sid])),
                "real_founders": "",
                "not_founders_among_identified": "",
                "function_of_each_founder": "",
                "missed_founder_roles": "",
                "missed_founder_joined": "",
                "notes": "",
            }
        )
        round_rows.append(
            {
                "check_id": row.check_id,
                "company": info["name"],
                "website": info["domain"],
                "priced_round_series_a_or_later": "",
                "round_date": "",
                "source": "",
                "notes": "",
            }
        )
    key = drawn[["check_id", "sid", "reached_machine", "team", "depth", "late"]]
    return pd.DataFrame(founder_rows), pd.DataFrame(round_rows), key


def apply_hand_check(sample: pd.DataFrame, rounds: pd.DataFrame, key: pd.DataFrame) -> pd.Series:
    """The outcome after the check: a negative with a priced round that counts is reached.

    A yes counts by the one rule that the audit uses too (handcheck.round_eligibility, T07): a
    source and a date after the first financing and by March 2026, the end of the follow-up,
    because the positives had no later rounds counted either (E31). Only negatives change; the
    positive part of the list shows the error on the other side.
    """
    from teamcomp.handcheck import round_eligibility  # the sheet format lives there

    table = rounds.merge(key[["check_id", "sid"]], on="check_id", validate="one_to_one")
    first = table["sid"].map(dict(zip(sample["sid"], sample["first_month"], strict=True)))
    found = set(table.loc[round_eligibility(table, first).eq("counts"), "sid"])
    return sample["reached_machine"] | sample["sid"].isin(found)


def outcome_after_check(sample: pd.DataFrame) -> pd.Series:
    """The outcome with the checked negatives (E31), or the machine outcome while the round sheet
    is not filled. Notebook 01 and every founder rule in notebook 05 use it, so that a variant
    differs from the main run only in what it varies (audit A1, 2026-11-16). The check is about
    firms, so it applies by startup under any founder rule.
    """
    from teamcomp.handcheck import read_sheet  # the sheet format lives there

    done = interim_dir() / "hand_check_rounds_done.csv"
    if not done.exists():
        return sample["reached_machine"].copy()
    key = pd.read_parquet(interim_dir() / "hand_check_key.parquet")
    return apply_hand_check(sample, read_sheet(done), key)


def unresolved_zeros(sample: pd.DataFrame) -> pd.Series:
    """Zeros without evidence either way: negative after the check, with no documented absence of
    a round (a "no" in the round sheet). Notebook 01 saves it with the outcome block, so the
    rehearsal shuffles it with the outcome and notebook 04 never joins the audit back by firm
    (E57, DR30). Without a filled sheet every zero is unresolved."""
    from teamcomp.handcheck import read_sheet  # the sheet format lives there

    zero = ~sample["reached_early"].astype(bool)
    done = interim_dir() / "hand_check_rounds_done.csv"
    if not done.exists():
        return zero.copy()
    key = pd.read_parquet(interim_dir() / "hand_check_key.parquet")
    rounds = read_sheet(done).merge(key[["check_id", "sid"]], on="check_id", validate="one_to_one")
    answer = rounds["priced_round_series_a_or_later"].astype(str).str.strip().str.lower()
    absent = set(rounds.loc[answer.eq("no"), "sid"])
    return zero & ~sample["sid"].isin(absent)


def outcome_variants(sample: pd.DataFrame) -> dict[str, pd.Series]:
    """The main outcome and every pre-specified alternative, by name."""
    pb, cb = sample["reached_pitchbook"], sample["reached_crunchbase"]
    raised = sample["total_raised"]
    # Without a known first-round size, the money raised after it is unknown (T07).
    later_money = raised.fillna(0) - sample["first_size"]
    main = sample["reached_early"]
    return {
        "main": main,
        "without the hand check": pb | cb,
        "PitchBook only": pb,
        "plus money threshold 10": main | (raised >= MONEY_THRESHOLD),
        "plus money threshold 5": main | (raised >= 5),
        "plus money threshold 20": main | (raised >= 20),
        "plus money after first round": main | (later_money >= MONEY_THRESHOLD),
        "Later Stage VC": sample["reached_later"],
    }


def firm_negatives(sample: pd.DataFrame) -> pd.Series:
    """False for startups whose zero is doubtful, so that a variant can set them aside.

    A last deal of these types cannot show a stage, so a round before it stays hidden. A startup
    without a Crunchbase field and without a total had no chance to show a signal.
    """
    hidden = sample["last_type"].isin(OPAQUE_LAST_DEALS)
    no_evidence = sample["cb_last_round"].isna() & sample["total_raised"].isna()
    return sample["reached_early"] | ~(hidden | no_evidence)


def money_threshold_check(all_firms: pd.DataFrame) -> dict[str, float]:
    """How well a total of MONEY_THRESHOLD separates firms that visibly passed the stage.

    Compares firms with a pre-Series-A first deal by LAST_COHORT: those whose last deal is also
    before Series A against those whose last deal is Early Stage VC or later. The first share is
    an upper bound on false positives, because some of these firms hide a round.
    """
    first_year = all_firms["FirstFinancingDate"].map(year)
    base = all_firms[
        all_firms["FirstFinancingDealType"].isin(PRE_A)
        & first_year.le(LAST_COHORT)
        & all_firms["TotalRaised"].notna()
    ]
    stayed = base[base["LastFinancingDealType"].isin(PRE_A)]["TotalRaised"] >= MONEY_THRESHOLD
    passed = base[base["LastFinancingDealType"].isin(EARLY | LATER)]["TotalRaised"]
    return {
        "firms that stayed": len(stayed),
        "share above, stayed": float(stayed.mean()),
        "firms that passed": len(passed),
        "share above, passed": float((passed >= MONEY_THRESHOLD).mean()),
    }


def total_raised_contents(pb: pd.DataFrame, min_firms: int = 50) -> pd.DataFrame:
    """Which deal types count toward TotalRaised.

    For a firm with a single deal, TotalRaised either equals that deal's size or stays empty, so
    these firms reveal the rule. Expects FirstFinancingDealID, LastFinancingDealID,
    FirstFinancingDealType, FirstFinancingSize and TotalRaised.
    """
    single = pb[
        pb["FirstFinancingDealID"].notna()
        & (pb["FirstFinancingDealID"] == pb["LastFinancingDealID"])
        & pb["FirstFinancingSize"].notna()
    ].copy()
    gap = (single["TotalRaised"] - single["FirstFinancingSize"]).abs()
    single["counted"] = gap <= 0.01 * single["FirstFinancingSize"].clip(lower=0.01)
    table = single.groupby("FirstFinancingDealType")["counted"].agg(firms="size", counted="mean")
    return table[table["firms"] >= min_firms].sort_values("firms", ascending=False)


def register_rates(all_firms: pd.DataFrame) -> pd.DataFrame:
    """All PitchBook firms with a dated pre-Series-A first deal by LAST_COHORT, with the outcome.

    PitchBook serves as a register here: it shows how often comparable firms reach Early Stage VC
    whether or not they are in the founder data. has_page marks firms with a LinkedIn company
    address, the closer comparison group, because every startup in the sample has one.
    """
    pb = all_firms.copy()
    pb["has_page"] = pb["li"].notna()
    pb["first_year"] = pb["FirstFinancingDate"].map(year)
    pb = pb[pb["FirstFinancingDealType"].isin(PRE_A) & pb["first_year"].le(LAST_COHORT)].copy()
    public = pb["OwnershipStatus"].astype(str).str.contains("Publicly Held") | (
        pb["LastFinancingDealType"] == "IPO"
    )
    pb["reached_early"] = pb["LastFinancingDealType"].isin(EARLY | LATER) | public
    pb["failed"] = pb["OwnershipStatus"].astype(str).str.contains("Out of Business") | pb[
        "BusinessStatus"
    ].astype(str).str.startswith(("Out of Business", "Bankruptcy"))
    columns = ["first_year", "has_page", "HQGlobalRegion", "PrimaryIndustrySector"]
    return pb[columns + ["reached_early", "failed"]]
