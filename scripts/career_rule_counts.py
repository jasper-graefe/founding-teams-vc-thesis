"""Blind counts for the career rules of T28 and T44: what changes when one rule is switched.

Each alternative of teamcomp.features.CareerRules is switched on its own, and the script counts the
teams whose inputs change, level by level: roster, founder classes, M1 columns and flags, the M3
flags (with H1b flips in both directions), and M4 (career items, then the similarity score with the
fixed centre rebuilt under the same rule). Discrete fields are compared exactly, M1 numbers with a
tolerance of 1e-9 and similarity scores with 1e-6, because the language model's vectors vary in the
last digits with the composition of a batch. It reads no outcome and prints counts only. Run once
before the freeze; the consequences are fixed in ANALYSIS_PLAN.md, section 9 (E63).

Usage: uv run python scripts/career_rule_counts.py
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
from teamcomp import embeddings as emb
from teamcomp import lock, numbers
from teamcomp.config import interim_dir
from teamcomp.features import MAIN_RULES, team_features

lock.refuse_after_freeze("scripts/career_rule_counts.py")  # it rewrites a frozen output (DR11)
TOLERANCE = 1e-9
MODEL_TOLERANCE = 1e-6  # vectors of one text differ in the last digits between batches
ALTERNATIVES = {  # label: the one rule that changes (T28 for H1b, T44 for careers)
    "overlap needs recorded end dates": {"open_end_overlap": False},
    "employer match needs an id": {"name_only_employers": False},
    "name-to-id lookup from jobs before the cut": {"lookup_all_jobs": False},
    "predecessor jobs retained": {"drop_predecessors": False},
    "months of parallel jobs added up (the rule before E63)": {"calendar_months": False},
    "jobs ending before they start left out": {"keep_inverted": False},
    "founder-titled side roles left out": {"founder_side_roles": False},
}
M1 = ["experience", "seniority", "prior_founder", "degree", "stem", "thin_profile"]
FLAGS = ["tech_plus_business", "concurrent", "function_unknown"]

out = interim_dir()
columns = ["sid", "team", "first_year", "first_month", "region", "sector", "first_type"]
columns += ["first_size", "n_founders"]
startups = pd.read_parquet(out / "startups.parquet", columns=columns)  # the outcome stays closed
members = pd.read_parquet(out / "team_members.parquet")
jobs = pd.read_parquet(out / "jobs.parquet")
education = pd.read_parquet(out / "education.parquet")
teams_in = startups[startups["team"]]
saved = pd.read_parquet(out / "features.parquet").set_index("sid").sort_index()
saved_similarity = (
    pd.read_parquet(out / "embedding_features.parquet").set_index("sid")["similarity"].sort_index()
)
reference = set(pd.read_parquet(out / "reference_founders.parquet")["founder_id"])
ref_members = members[members["founder_id"].isin(reference)]
ref_startups = startups[startups["sid"].isin(ref_members["sid"])]
_, choice = emb.load_centres()

_cache: dict[str, np.ndarray] = {}
_embed = emb.embed


def cached(texts, model_name=None):
    """Each distinct text is embedded once; the vectors are those of teamcomp.embeddings.embed."""
    new = [t for t in dict.fromkeys(texts) if t not in _cache]
    if new:
        for text, vector in zip(new, _embed(new, model_name), strict=True):
            _cache[text] = vector
    return np.array([_cache[t] for t in texts])


emb.embed = cached


def build(rules):
    teams, founders = team_features(teams_in, members, jobs, education, rules=rules)
    items = emb.item_table(teams_in, members, jobs, education, rules=rules)
    ref_items = emb.item_table(ref_startups, ref_members, jobs, education, rules=rules)
    return teams.set_index("sid").sort_index(), founders, items, ref_items


def similarity(items, ref_items):
    usable = ref_items[ref_items["main"].str.len() > 0]
    centres = emb.reference_centres(usable)
    scores = emb.embedding_features(items, centres=centres, main=choice)
    return scores.set_index("sid")["similarity"].sort_index()


def joined(left, right, key, what):
    """Two builds of one table, key by key. The career rules leave every team and member in
    place, so a key in one build only is no changed class but a fault, and the count stops
    (DR29): an inner join would have dropped it, and with it the change that triggers M4."""
    merged = left.merge(
        right, on=key, how="outer", suffixes=("", " main"), indicator=True, validate="one_to_one"
    )
    one_sided = int((merged["_merge"] != "both").sum())
    if one_sided:
        raise SystemExit(f"{what}: {one_sided} keys in one build only; membership changed.")
    return merged.drop(columns="_merge")


def changed(a, b, tolerance=TOLERANCE):
    """Teams whose value differs: exact for flags, within the tolerance for numbers."""
    a, b = a.align(b)
    missing = a.isna() != b.isna()
    both = a.notna() & b.notna()
    differ = (a[both].astype(float) - b[both].astype(float)).abs() > tolerance
    return set(a.index[missing]) | set(differ[differ].index)


main_teams, main_founders, main_items, main_ref = build(MAIN_RULES)
check = {c: len(changed(main_teams[c], saved[c])) for c in M1 + FLAGS}
assert not any(check.values()), f"The default rules do not reproduce features.parquet: {check}"
main_similarity = similarity(main_items, main_ref)
# The default rules must give back the saved score: the same teams, the same missing values, and
# every finite score within 1e-6 (DR29). The drift was only printed before.
assert main_similarity.index.equals(saved_similarity.index), "the default rules give other teams"
assert main_similarity.isna().equals(saved_similarity.isna()), "other teams lack a similarity"
finite = main_similarity.notna()
difference = (main_similarity[finite] - saved_similarity[finite]).abs()
drift = float(difference.max()) if finite.any() else 0.0
assert drift <= MODEL_TOLERANCE, f"the default rules move the saved similarity by {drift}"
print({"default rules reproduce features.parquet and the similarity": True, "drift": drift})

key = ["sid", "founder_id"]
results = {}
for label, change in ALTERNATIVES.items():
    teams, founders, items, ref_items = build(replace(MAIN_RULES, **change))
    row = {"roster": len(set(teams.index) ^ set(main_teams.index))}
    merged = joined(founders, main_founders, key, "founder classes")
    moved = merged[merged["function"] != merged["function main"]]
    row["founder classes"] = len(moved)
    row["teams with a founder class changed"] = moved["sid"].nunique()
    m1 = set().union(*(changed(teams[c], main_teams[c]) for c in M1))
    row["teams with an M1 column changed"] = len(m1)
    for flag in FLAGS:
        before, after = main_teams[flag], teams[flag]
        row[f"{flag} 0 to 1"] = int(((before == 0) & (after == 1)).sum())
        row[f"{flag} 1 to 0"] = int(((before == 1) & (after == 0)).sum())
    m3 = set().union(*(changed(teams[c], main_teams[c]) for c in FLAGS))
    row["teams with an M3 flag or flag changed"] = len(m3)
    item_pairs = joined(items, main_items, key, "team career items")
    moved_items = item_pairs[item_pairs["main"].map(tuple) != item_pairs["main main"].map(tuple)]
    row["teams with career items changed"] = moved_items["sid"].nunique()
    ref_pairs = joined(ref_items, main_ref, key, "reference founders' items")
    ref_moved = ref_pairs["main"].map(tuple) != ref_pairs["main main"].map(tuple)
    row["reference founders with items changed"] = int(ref_moved.sum())
    m4: set = set()
    if row["teams with career items changed"] or row["reference founders with items changed"]:
        score = similarity(items, ref_items)
        m4 = changed(score, main_similarity, MODEL_TOLERANCE)
        both = score.notna() & main_similarity.notna()
        row["largest M4 change"] = round(float((score - main_similarity)[both].abs().max()), 4)
        row["M4 correlation with main"] = round(float(score[both].corr(main_similarity[both])), 4)
    row["teams with M4 changed"] = len(m4)
    inputs = m1 | m3 | set(moved["sid"]) | m4
    row["teams with any model input changed"] = len(inputs)
    results[label] = row
    print(label, json.dumps(row), flush=True)

table = pd.DataFrame(results).T
table.index.name = "alternative"
table.to_csv(numbers.folder() / "career_rule_counts.csv")
print("written to", numbers.folder() / "career_rule_counts.csv")
