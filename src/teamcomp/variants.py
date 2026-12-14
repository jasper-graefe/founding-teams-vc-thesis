"""The alternative samples and founder rules of ANALYSIS_PLAN.md, section 9.

Each founder rule changes who is on a team, so it rebuilds the whole chain from the raw inputs:
sample, working tables, features, embeddings. Every step is the same code as in the main analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from teamcomp import sample as s
from teamcomp.config import interim_dir
from teamcomp.embeddings import embedding_features, item_table, load_centres, reference_centres
from teamcomp.evaluation import guarded_gain
from teamcomp.features import MAIN_RULES, CareerRules, team_features
from teamcomp.models import columns_up_to, logit

MIN_NEGATIVES = 15  # below this, five stratified folds leave almost nothing to test on

# Every founder rule of section 9, by its label in notebook 05. The main rule has no options.
FOUNDER_RULES: dict[str, dict] = {
    "by the first financing": {"tolerance": 0},
    "within 24 months": {"tolerance": 24},
    "no date limit": {"tolerance": None},
    "founder or founding": {"word_only": False},
    "C-level people count": {"c_level": True},
    "first financings to 2022, shorter follow-up": {"last_cohort": 2022},
}
OUTCOME_COLUMNS = [
    "sid",
    "first_year",
    "first_month",
    "reached_early",
    "reached_pitchbook",
    "reached_crunchbase",
    "reached_money",
    "reached_listed",
    "reached_later",
    "total_raised",
    "first_size",
    "last_type",
    "cb_last_round",
    "reached_machine",
    "link_method",
    "name_similarity",
    "depth",
    "scrape_depth",
    "unresolved_zero",  # a zero without evidence either way; shuffled with the block (DR30)
]


@dataclass
class Raw:
    """The raw inputs, loaded once."""

    startups: dict
    by_key: dict
    by_name: dict
    profiles: dict
    all_firms: pd.DataFrame
    by_slug: pd.DataFrame
    by_domain: pd.DataFrame


def load_raw() -> Raw:
    startups, by_key, by_name = s.load_startups()
    profiles = s.load_profiles()
    all_firms, by_slug, by_domain = s.load_pitchbook()
    return Raw(startups, by_key, by_name, profiles, all_firms, by_slug, by_domain)


def build_rule(
    raw: Raw,
    word_only: bool = True,
    tolerance: int | None = s.JOIN_TOLERANCE,
    c_level: bool = False,
    last_cohort: int = s.LAST_COHORT,
    same_year_degrees: bool = True,
    rules: CareerRules = MAIN_RULES,
) -> pd.DataFrame:
    """One row per team under a founder rule, with features, similarity and outcome.

    A degree or career rule that differs from the main run changes the reference founders' items as
    well, so the fixed centre is rebuilt from them under the same rule (E63). Founder rules keep
    the frozen centre, because the reference founders lie outside every team under any of them.
    """
    founders = s.founders_by_startup(raw.profiles, raw.by_key, raw.by_name, word_only=word_only)
    starts = s.founder_starts(raw.profiles, raw.by_key, raw.by_name, word_only=word_only)
    linked = s.link_to_pitchbook(founders, raw.startups, raw.by_slug, raw.by_domain)
    cohort, _ = s.build_sample(linked, len(founders), last_cohort=last_cohort)
    if c_level:
        leads = s.c_level_people(cohort, raw.profiles, founders, raw.by_key, raw.by_name)
        starts = {**starts, **leads}
    ends = s.founder_ends(raw.profiles, raw.by_key, raw.by_name)
    sample, in_place = s.cut_at_financing(cohort, starts, tolerance, ends=ends)
    sample = s.add_depth(sample, raw.profiles, raw.by_key, raw.by_name)
    sample["reached_machine"] = sample["reached_early"]
    sample["reached_early"] = s.outcome_after_check(sample)
    sample["unresolved_zero"] = s.unresolved_zeros(sample)
    members, jobs, education = s.working_tables(
        sample, in_place, starts, raw.profiles, raw.by_key, raw.by_name, word_only=word_only
    )
    teams_in = sample[sample["team"]]
    features, _ = team_features(teams_in, members, jobs, education, same_year_degrees, rules)
    centres, main = load_centres()  # the frozen external centre of notebook 03 (E53)
    if rules != MAIN_RULES or not same_year_degrees:
        reference = set(pd.read_parquet(interim_dir() / "reference_founders.parquet")["founder_id"])
        ref_members = members[members["founder_id"].isin(reference)]
        ref_startups = sample[sample["sid"].isin(ref_members["sid"])]
        ref_items = item_table(ref_startups, ref_members, jobs, education, same_year_degrees, rules)
        centres = reference_centres(ref_items[ref_items["main"].str.len() > 0])
    embedded = embedding_features(
        item_table(teams_in, members, jobs, education, same_year_degrees, rules),
        centres=centres,
        main=main,
    )
    return features.merge(embedded, on="sid").merge(sample[OUTCOME_COLUMNS], on="sid")


def teams_under_rules(raw: Raw) -> tuple[set, set]:
    """Startups that are teams, and the founders in them, under the main rule or any founder rule.

    The reference founders of the embedding centre must be outside all of them, by firm and by
    person, so that no analysed team under any rule shapes the centre (E53, T03).
    """
    sids, people = set(), set()
    for options in ({}, *FOUNDER_RULES.values()):
        word_only = options.get("word_only", True)
        founders = s.founders_by_startup(raw.profiles, raw.by_key, raw.by_name, word_only=word_only)
        starts = s.founder_starts(raw.profiles, raw.by_key, raw.by_name, word_only=word_only)
        linked = s.link_to_pitchbook(founders, raw.startups, raw.by_slug, raw.by_domain)
        cohort, _ = s.build_sample(
            linked, len(founders), last_cohort=options.get("last_cohort", s.LAST_COHORT)
        )
        if options.get("c_level"):
            leads = s.c_level_people(cohort, raw.profiles, founders, raw.by_key, raw.by_name)
            starts = {**starts, **leads}
        ends = s.founder_ends(raw.profiles, raw.by_key, raw.by_name)
        sample, in_place = s.cut_at_financing(
            cohort, starts, options.get("tolerance", s.JOIN_TOLERANCE), ends=ends
        )
        teams = set(sample.loc[sample["n_founders"] >= 2, "sid"])
        sids |= teams
        people |= {user for sid in teams for user in in_place.get(sid, [])}
    return sids, people


def headline(
    frame: pd.DataFrame,
    target: str | np.ndarray = "reached_early",
    repeats: int = 10,
    model=logit,
    steps: tuple = (("H2a", "M2", "M3"), ("H2b", "M3", "M4")),
    extra: tuple[str, ...] = (),
) -> dict[str, dict]:
    """The comparison each variant reports: gain in AUC with the corrected interval, and a status
    that says why a row has none: too few teams, a fold with one class, or a failed fit (DR19)."""
    y = frame[target].astype(int).to_numpy() if isinstance(target, str) else target
    negatives, positives = int((y == 0).sum()), int((y == 1).sum())
    groups = pd.factorize(frame["group"])[0]
    rows = {}
    for name, before, after in steps:
        row = dict(teams=len(frame), negatives=negatives, gain=np.nan, low=np.nan, high=np.nan)
        row["status"] = "too few teams"
        if min(negatives, positives) >= MIN_NEGATIVES:
            base = frame[columns_up_to(before) + list(extra)].to_numpy(float)
            full = frame[columns_up_to(after) + list(extra)].to_numpy(float)
            row |= guarded_gain(base, full, y, model, groups=groups, repeats=repeats)
        rows[name] = row
    return rows


def depth_strata(frame: pd.DataFrame) -> np.ndarray:
    """Strata of the permutation test: depth levels by team size.

    The open top level would hold a large share of the teams, and depth inside a level stays free,
    so the top splits in two.
    """
    levels = pd.cut(frame["scrape_depth"], [-1, 0, 2, 4, 7, 10_000], labels=False)
    return pd.factorize(levels.astype(str) + "_" + frame["three_plus"].astype(str))[0]


def sample_filters(data: pd.DataFrame) -> dict[str, pd.Series]:
    """Variants that keep the founder rule and only drop teams."""
    return {
        "first financing by 2019": data["first_year"] <= 2019,
        "seed or angel first rounds": data["round_seed"] == 1,
        "without domain links": data["link_method"] == "slug",
        "strict links": data["name_similarity"] >= 0.5,
        "Americas only": data["region_americas"] == 1,
        "without thin profiles": data["thin_profile"] == 0,
    }
