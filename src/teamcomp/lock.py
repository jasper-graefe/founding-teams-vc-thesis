"""The lock on real outcomes. ANALYSIS_PLAN.md, section 11.

No composition feature may meet the outcome before the plan is frozen, because every look at the
result is a chance to adjust the plan. Freezing writes the file FROZEN with a hash of the plan, the
code, the notebooks and the working files. Nothing can change unseen after that: on real data a
notebook opens only inside an attempt of scripts/final_run.py, which checked the tag and recorded
every input (teamcomp.provenance), and only if no input changed since that attempt began (DR12,
DR13, DR33). Every opening goes into the run log. Producers of the numbers quoted before the run
stop before their first write once FROZEN exists (DR11). On invented data the lock stays open, so
that the code can be tested.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from teamcomp.config import OUTPUTS, ROOT, data_dir, interim_dir, is_synthetic, setting

FROZEN = ROOT / "FROZEN"
TAG = "analysis-plan-v1"  # the first tag; an amendment takes its own (plan, section 11, DR35)
STORE = OUTPUTS / "numbers.json"  # the macros of the text, written by the notebooks and scripts
RUN_LOG = OUTPUTS / "run_log.md"
WORKING_FILES = [
    "startups.parquet",
    "team_members.parquet",
    "jobs.parquet",
    "education.parquet",
    "features.parquet",
    "features_strict.parquet",
    "features_degrees_strict.parquet",
    "features_side_roles.parquet",
    "reference_founders.parquet",
    "embedding_centres.npz",
    "founder_features.parquet",
    "embedding_features.parquet",
]
# The hand check decides the outcome of checked negatives and whether H1 stands as description only
# (plan, section 10), so its sheets, its script and its results are frozen with the rest.
HAND_CHECK_FILES = [
    "hand_check.csv",  # the listings the report checks the sheets against (go/no-go, 29 Nov)
    "hand_check_rounds.csv",
    "hand_check_done.csv",
    "hand_check_rounds_done.csv",
    "hand_check_key.parquet",
    "hand_check_round_adjudications.csv",  # a person's decision on each yes among negatives (T07)
    "ai_research/manual_check.csv",  # the human check of 20 startups, input of its evaluator (T23)
    "ai_research/manual_check_jasper_2026-11-17.xlsx",
]
HAND_CHECK_RESULTS = [
    "hand_check_summary.csv",
    "hand_check_rules.csv",
    "hand_check_rules_first_100.csv",
]
HAND_CHECK_RECEIPT = "hand_check_receipt.json"  # what the report read and wrote (DR14)
NUMBERS_RECEIPT = "numbers_receipt.json"  # the store rebuilt from empty (DR15)
# The raw inputs the pipeline reads (sample.load_startups, load_profiles, load_pitchbook), so that
# a result can be traced to the exact files it came from (T22).
RAW_INPUTS = [
    "qiwei/combined_company.json",
    "qiwei/combined_company_10000.json",
    "qiwei/combined_profiles.json",
    "qiwei/employee_profiles.json",
    "qiwei/founders.json",
    "pitchbook/pb_company_master.csv.gz",
]
NOTEBOOKS = [
    "01_linkage_and_sample",
    "02_team_features",
    "03_embeddings",
    "04_models",
    "05_robustness",
]
# Scripts whose results the text quotes before the run, and the scripts of the run itself.
SCRIPTS = [
    "hand_check_report.py",
    "results_tables.py",
    "final_run.py",
    "power_h1.py",
    "power_simulation.py",
    "career_rule_counts.py",
    "second_coding.py",  # writes SecondCoding, which chapter 3 quotes (DR15)
    "rebuild_numbers.py",
]
SNAPSHOT = "numbers_frozen.json"  # the macros approved before the freeze, the base of publication
# What freeze() writes; both go into the tagged commit, or the first attempt finds the tree
# changed (go/no-go, 29 Nov).
FROZEN_COMMIT = ("FROZEN", f"outputs/{SNAPSHOT}")
FROZEN_OUTPUTS = [
    *HAND_CHECK_RESULTS,
    HAND_CHECK_RECEIPT,
    "power_h1.csv",
    "power_simulation.csv",
    "career_rule_counts.csv",
    "table_outcomes.tex",  # notebook 01; the appendix reads it (DR11)
    NUMBERS_RECEIPT,
    SNAPSHOT,
]
HAND_CHECK_SHEETS = ["hand_check_done.csv", "hand_check_rounds_done.csv"]
MISSING = "missing"
TEST_EMBEDDER = "hash"  # the stand-in model for invented data (embeddings.embed)


def _digest(path: Path) -> str:
    """Hash of a file. A notebook is hashed by its cells' types and sources only: the commit filter
    strips outputs and renumbers cell ids, so the bytes on disk differ from the tagged commit even
    when no line of code changed (audit A2, 2026-11-16)."""
    if not path.exists():
        return MISSING
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text())["cells"]
        content = [(c["cell_type"], "".join(c["source"])) for c in cells]
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()
    digest = hashlib.sha256()
    with open(path, "rb") as file:  # in pieces: the raw inputs run to gigabytes
        for piece in iter(lambda: file.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def embedder() -> str:
    from teamcomp.embeddings import DEFAULT_MODEL

    return setting("TEAMCOMP_EMBED_MODEL", DEFAULT_MODEL)


def research_inventory() -> dict[str, str]:
    """The comparator of the evaluator of the human check (T23, DR16): every research file that
    the converter reads, for both steps and both sources, the name pairs Jasper confirmed, the
    verify files, and the fetched pages as one digest over their names and contents. Files derived
    later and placed beside them do not enter."""
    from teamcomp.airesearch import SOURCES, STEPS, research_files

    folder = interim_dir() / "ai_research"
    paths = [
        p for step in STEPS for source in SOURCES for p in research_files(folder, step, source)
    ]
    paths += [folder / f"verify_{step}.json" for step in STEPS] + [folder / "name_matches.csv"]
    hashes = {f"ai_research/{p.relative_to(folder).as_posix()}": _digest(p) for p in paths}
    pages = sorted((folder / "pages").glob("*.json"))
    combined = hashlib.sha256()
    for page in pages:
        combined.update(f"{page.name}:{_digest(page)}\n".encode())
    hashes["ai_research/pages"] = combined.hexdigest() if pages else MISSING
    return hashes


def fingerprint() -> dict[str, str]:
    """Hashes of everything a result depends on: plan, code, all five notebooks, the scripts of the
    run and of the numbers quoted before it, their saved results, the working files, the hand-check
    sheets, the research the human check is compared with, and the raw inputs (T22, DR16).
    results_tables.py chooses the sentence for each case, so it is frozen too (audit B10)."""
    paths = [ROOT / "ANALYSIS_PLAN.md", ROOT / "uv.lock"]
    paths += sorted((ROOT / "src").rglob("*.py"))
    paths += [ROOT / "notebooks" / f"{n}.ipynb" for n in NOTEBOOKS]
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += [OUTPUTS / name for name in FROZEN_OUTPUTS]
    hashes = {str(p.relative_to(ROOT)): _digest(p) for p in paths}
    hashes |= {name: _digest(interim_dir() / name) for name in WORKING_FILES + HAND_CHECK_FILES}
    hashes |= research_inventory()
    hashes |= {f"raw/{name}": _digest(data_dir() / name) for name in RAW_INPUTS}
    return hashes


def refuse_after_freeze(producer: str) -> None:
    """A producer of the numbers quoted before the run writes files the freeze hashes, so on real
    data it stops before its first write once FROZEN exists (DR11)."""
    if FROZEN.exists() and not is_synthetic():
        raise RuntimeError(f"FROZEN exists: {producer} would rewrite files the freeze hashed.")


def receipt_problems() -> list[str]:
    """What the freeze finds out of date on real data: the store against the receipt of its
    rebuild from empty (DR15), and the hand-check report against the inputs it read and the files
    and macros it wrote (DR14)."""
    found = []
    rebuild = OUTPUTS / NUMBERS_RECEIPT
    if not rebuild.exists():
        found.append(f"no {NUMBERS_RECEIPT}: rebuild the store with scripts/rebuild_numbers.py")
    elif json.loads(rebuild.read_text())["store"] != _digest(STORE):
        found.append("numbers.json differs from its rebuild")
    report = OUTPUTS / HAND_CHECK_RECEIPT
    if not report.exists():
        found.append(f"no {HAND_CHECK_RECEIPT}: run scripts/hand_check_report.py")
        return found
    record = json.loads(report.read_text())
    for name, value in record["inputs"].items():
        if _digest(interim_dir() / name) != value:
            found.append(f"{name} changed after the hand-check report")
    for name, value in record["outputs"].items():
        if _digest(OUTPUTS / name) != value:
            found.append(f"{name} changed after the hand-check report")
    store = json.loads(STORE.read_text()) if STORE.exists() else {}
    stale = sorted(k for k, v in record["macros"].items() if store.get(k) != v)
    if stale:
        found.append(f"the store holds other values than the report wrote: {stale}")
    return found


def out_of_order() -> list[str]:
    """Files written before the sheets they depend on: a sheet corrected after notebook 01 or after
    the hand-check report leaves the outcome or the rules behind (audit B10)."""
    folder = interim_dir()
    sheets = [folder / name for name in HAND_CHECK_SHEETS if (folder / name).exists()]
    if not sheets:
        return []
    newest = max(p.stat().st_mtime for p in sheets)
    after = [folder / "startups.parquet", folder / "hand_check_key.parquet"]
    after += [OUTPUTS / name for name in HAND_CHECK_RESULTS]
    return [p.name for p in after if p.exists() and p.stat().st_mtime < newest]


def freeze(tag: str = TAG) -> None:
    """Write FROZEN and the snapshot of the store, outputs/numbers_frozen.json, once; both are
    committed together and tagged. On real data, the store must be the rebuilt one and the
    hand-check report current (receipt_problems), every file must exist, the files that depend on
    the sheets must be newer than the sheets, and model, centres and pseudonyms must agree
    (identity_problems). An amendment keeps the earlier record under its tag's name and freezes
    again under a new tag (DR35)."""
    if FROZEN.exists():
        raise RuntimeError(
            "FROZEN exists. A second freeze would hide the first; for an amendment keep it as "
            "FROZEN.<tag> and freeze under the new tag (plan, section 11)."
        )
    if not is_synthetic():
        problems = receipt_problems()
        if problems:
            raise RuntimeError(f"Not frozen: {problems}.")
    if STORE.exists():  # the approved macros, from which every publication starts (T22)
        shutil.copyfile(STORE, STORE.with_name(SNAPSHOT))
    if not is_synthetic():
        missing = sorted(k for k, v in fingerprint().items() if v == MISSING)
        if missing:
            raise RuntimeError(f"Missing, so not frozen: {missing}. The hand check comes first.")
        stale = out_of_order()
        if stale:
            raise RuntimeError(f"Older than the hand-check sheets, rerun them first: {stale}.")
        if embedder() == TEST_EMBEDDER:
            raise RuntimeError("TEAMCOMP_EMBED_MODEL is the test stand-in. Unset it.")
        identity = identity_problems()
        if identity:
            raise RuntimeError(f"Not frozen: {identity}.")
    record = {"tag": tag, "embedder": embedder(), "hashes": fingerprint()}
    FROZEN.write_text(json.dumps(record, indent=2, sort_keys=True))


def identity_problems() -> list[str]:
    """What must hold before the freeze and before every attempt on real data (go/no-go, 29 Nov):
    the configured embedding model is the plan's pinned model, the frozen centres were computed
    with it, and the private salt still gives the pseudonyms of the frozen working files. Counts
    only; no id and no salt is printed."""
    import numpy as np
    import pandas as pd

    from teamcomp import pseudonym, sample
    from teamcomp.embeddings import CENTRES_FILE, DEFAULT_MODEL

    found = []
    if embedder() != DEFAULT_MODEL:
        found.append(f"TEAMCOMP_EMBED_MODEL is {embedder()}, the plan's model is {DEFAULT_MODEL}")
    centres = interim_dir() / CENTRES_FILE
    if not centres.exists():
        found.append(f"no {CENTRES_FILE}")
    else:
        with np.load(centres) as stored:
            if str(stored["model"]) != embedder():
                found.append(f"the centres were computed with {stored['model']}, not {embedder()}")
    known = {pseudonym.founder_id(user) for user in sample.load_profiles() if user}
    for name in ("team_members.parquet", "reference_founders.parquet"):
        path = interim_dir() / name
        if not path.exists():
            found.append(f"no {name}")
            continue
        ids = set(pd.read_parquet(path, columns=["founder_id"])["founder_id"])
        lost = len(ids - known)
        if lost:
            found.append(f"{lost} of {len(ids)} ids in {name} do not follow from the salt")
    return found


def changed_files(stored: dict[str, str], current: dict[str, str]) -> list[str]:
    return sorted(k for k in stored.keys() | current.keys() if stored.get(k) != current.get(k))


def require_freeze(stage: str = "") -> None:
    """Open on invented data. On real data, open only inside the active attempt of
    scripts/final_run.py, which checked the tag and a stated reason for any deviation, and only if
    no input changed since that attempt began (DR12, DR13, DR33). A notebook started by hand, or
    between the freeze and the tag, finds no attempt and stops before it reads a label."""
    if is_synthetic():
        return
    if not FROZEN.exists():
        raise RuntimeError("The analysis plan is not frozen. No model may run on the real outcome.")
    from teamcomp import provenance

    manifest = provenance.active_manifest()
    changed = changed_files(manifest["fingerprint"], fingerprint())
    model = provenance.embedder_problem(manifest)  # the kernel keeps the recorded model (FC3)
    if changed or model:
        raise RuntimeError(f"Changed within attempt {manifest['run id']}: {changed or model}.")
    stamp = datetime.now().isoformat(timespec="minutes")
    where = f"Lock opened, attempt {manifest['run id']}" + (f", {stage}" if stage else "")
    folder = f"outputs/runs/{manifest['run id']}"
    with RUN_LOG.open("a") as log:
        log.write(f"| {stamp} | {where} | real | {folder} | {manifest['type']} |\n")
