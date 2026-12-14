"""Career embeddings for M4. Everything runs on this machine, no text leaves it.

Each job title before the founder's own start or the first financing, whichever is earlier, and
each degree under the date rule of the team features becomes a vector. The mean item vector of
the reference founders (E53) is subtracted from each, a founder is the mean of these centred
vectors, and a team gets the mean cosine similarity of its founders, which for a duo is simply
their cosine. The model is downloaded once; the data never go anywhere.

Why centred (E44, checked without the outcome on 2026-11-25): all item vectors share a large common
direction, the language of a CV, so even two random founders sit at a high cosine. A mean of many
items drifts towards that direction, so the raw score can rise with the length of the shorter
career. Notebook 03 compares the raw and the centred score and selects the main score by the
criteria stated there. The uncentred score stays as a variant.
"""

from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from teamcomp.config import interim_dir, setting
from teamcomp.features import (
    MAIN_RULES,
    CareerRules,
    clean_employers,
    degrees_by_financing,
    jobs_before_cut,
    team_careers,
)

_models: dict = {}
DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"  # fixed before any outcome was seen
SMALL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # compared in notebook 03, never the main
SMALL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # the cached snapshot, pinned (T30)
REVISIONS = {DEFAULT_MODEL: MODEL_REVISION, SMALL_MODEL: SMALL_REVISION}
ITEM_COLUMNS = ("main", "generic", "employers", "no_rank", "degrees_only")
CENTRES_FILE = "embedding_centres.npz"


RANK_WORDS = re.compile(
    r"\b(senior|sr|junior|jr|lead|principal|staff|chief|head|intern|associate|assistant)\b", re.I
)


# Titles that name a rank or a role, not a kind of work. They look alike without saying anything.
GENERIC_TITLE = re.compile(
    r"^(co[ -]?founder|founder|ceo|director|manager|owner|president|vice president|partner"
    r"|consultant|principal|ceo.*founder|(co[ -]?)?founder.*ceo)$",
    re.I,
)


def _clean(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def founder_items(
    career: pd.DataFrame,
    degrees: pd.Series,
    titles: bool = True,
    employers: bool = False,
    drop_rank: bool = False,
    drop_generic: bool = True,
) -> list[str]:
    """A founder's career as short strings, one per job and degree.

    A sentence model is built for short text, so each item goes in alone and a founder is the mean
    of the item vectors. Employer names stay out of the main measure: a shared employer is what
    H1b tests, and the same string in both careers would count it a second time. Titles that name
    no kind of work leave too, which raises the reliability of the score (notebook 03).
    """
    items = []
    for job in career.sort_values("start").itertuples():
        title = _clean(job.title) if titles else ""
        title = "" if drop_generic and GENERIC_TITLE.match(title) else title
        title = " ".join(RANK_WORDS.sub(" ", title).split()) if drop_rank else title
        company = _clean(job.company_name) if employers else ""
        items.append(f"{title} at {company}" if title and company else title or company)
    items.extend(_clean(d) for d in degrees)
    return [item for item in items if item]


def item_table(
    startups: pd.DataFrame,
    members: pd.DataFrame,
    jobs: pd.DataFrame,
    education: pd.DataFrame,
    same_year_degrees: bool = True,
    rules: CareerRules = MAIN_RULES,
) -> pd.DataFrame:
    """One row per founder of a team, with the career items of the main measure and each variant.

    The careers come from the same function as M1 and M3, so a job is the same thing everywhere.
    Expects sid, first_year and first_month in startups.
    """
    info = startups.set_index("sid")
    before = None if rules.lookup_all_jobs else jobs_before_cut(jobs, members, startups)
    jobs = jobs.assign(employer_key=clean_employers(jobs, rules, before))
    by_founder = dict(tuple(jobs.groupby("founder_id")))
    by_degree = dict(tuple(education.groupby("founder_id")))
    rows = []
    for sid, team in members[members["sid"].isin(info.index)].groupby("sid"):
        careers = team_careers(
            team, sid, info.loc[sid, "first_month"], by_founder, jobs.iloc[0:0], rules
        )
        for founder, career in zip(team["founder_id"], careers, strict=True):
            work = career[~career["trainee"]]
            degrees = degrees_by_financing(  # the rule of the team features (E54)
                by_degree.get(founder, education.iloc[0:0]),
                info.loc[sid, "first_month"],
                info.loc[sid, "first_year"],
                same_year_degrees,
            )["degree"]
            rows.append(
                {
                    "sid": sid,
                    "founder_id": founder,
                    "main": founder_items(work, degrees),
                    "generic": founder_items(work, degrees, drop_generic=False),
                    "employers": founder_items(work, degrees, employers=True),
                    "no_rank": founder_items(work, degrees, drop_rank=True),
                    "degrees_only": founder_items(work, degrees, titles=False),
                }
            )
    return pd.DataFrame(rows)


def embed(texts: list[str], model_name: str | None = None) -> np.ndarray:
    """Unit vectors for texts. The name "hash" gives a cheap stand-in for tests on invented data."""
    name = model_name or setting("TEAMCOMP_EMBED_MODEL", DEFAULT_MODEL)
    from teamcomp import provenance

    provenance.check_embedder(name)  # inside a real attempt, only the recorded model (FC3)
    if name == "hash":
        return HashingVectorizer(n_features=256).transform(texts).toarray()
    from sentence_transformers import SentenceTransformer

    if name not in _models:
        _models[name] = SentenceTransformer(name, revision=REVISIONS.get(name))
    model = _models[name]
    return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def item_centre(items: pd.Series, model_name: str | None = None) -> np.ndarray:
    """The mean item vector, each occurrence counted once. It holds no outcome and no depth."""
    unique = sorted({item for row in items for item in row})
    if not unique:  # an empty corpus has no centre (T46)
        raise ValueError("No career items to centre on.")
    lookup = dict(zip(unique, embed(unique, model_name), strict=True))
    return np.mean([lookup[item] for row in items for item in row], axis=0)


def founder_vectors(
    items: pd.Series, model_name: str | None = None, centre: bool | np.ndarray = True
) -> np.ndarray:
    """One unit vector per founder, the mean of the centred item vectors. No items, a zero vector.

    centre True subtracts the mean item vector of these items, an array subtracts that vector (the
    split-half check keeps the centre of the full careers), and False leaves the vectors raw.
    """
    unique = sorted({item for row in items for item in row})
    if not unique:  # no founder has an item: every vector is empty (T46)
        return np.zeros((len(items), 0))
    encoded = embed(unique, model_name)
    size = encoded.shape[1]
    lookup = dict(zip(unique, encoded, strict=True))
    if centre is True:
        shift = np.mean([lookup[item] for row in items for item in row], axis=0)
    elif centre is False:
        shift = np.zeros(size)
    else:
        shift = np.asarray(centre, dtype=float)
    vectors = np.zeros((len(items), size))
    for i, row in enumerate(items):
        if row:
            mean = np.mean([lookup[item] - shift for item in row], axis=0)
            norm = np.linalg.norm(mean)
            vectors[i] = mean / norm if norm > 0 else mean
    return vectors


def mean_similarity(vectors: list[np.ndarray]) -> float:
    """Mean pairwise cosine similarity of unit vectors. Empty vectors are left out."""
    known = [v for v in vectors if np.linalg.norm(v) > 0]
    pairs = list(combinations(known, 2))
    return float(np.mean([a @ b for a, b in pairs])) if pairs else np.nan


def largest_distance(vectors: list[np.ndarray]) -> float:
    """One minus the smallest pairwise similarity. A variant for teams of three or more."""
    known = [v for v in vectors if np.linalg.norm(v) > 0]
    pairs = list(combinations(known, 2))
    return float(1 - min(a @ b for a, b in pairs)) if pairs else np.nan


def team_scores(
    items: pd.DataFrame,
    column: str,
    model_name: str | None = None,
    centre: bool | np.ndarray = True,
) -> pd.DataFrame:
    """Similarity and largest distance per team, from one column of the item table."""
    vectors = founder_vectors(items[column], model_name, centre)
    groups = items.groupby("sid").indices
    return pd.DataFrame(
        {
            "similarity": {s: mean_similarity(list(vectors[i])) for s, i in groups.items()},
            "distance": {s: largest_distance(list(vectors[i])) for s, i in groups.items()},
        }
    ).rename_axis("sid")


def embedding_features(
    items: pd.DataFrame,
    model_name: str | None = None,
    centres: dict | None = None,
    main: str = "centred",
) -> pd.DataFrame:
    """The main score, its variants, and the length of the shorter career in each team.

    centres maps each item column to its fixed centre, estimated once from founders outside every
    analysed team (E53); without them each column is centred on its own items, which only tests
    use. Every variant is centred like the main score, so that each differs from it in one choice;
    the uncentred main score is a variant of its own. main "raw" is the fallback that notebook 03
    applies if the centred score fails its rule (E44).
    """

    def centre_of(column):
        return True if centres is None else centres[column]

    result = team_scores(items, "main", model_name, centre_of("main"))
    for column in ITEM_COLUMNS[1:]:
        scores = team_scores(items, column, model_name, centre_of(column))
        result[f"similarity_{column}"] = scores["similarity"]
    result["similarity_raw"] = team_scores(items, "main", model_name, centre=False)["similarity"]
    if main == "raw":
        result["similarity"] = result["similarity_raw"]
    shorter = items.assign(n=items["main"].str.len()).groupby("sid")["n"].min()
    return result.assign(items_short=shorter).reset_index()


def reference_centres(reference_items: pd.DataFrame, model_name: str | None = None) -> dict:
    """One centre per item column, from the career items of the reference founders."""
    return {column: item_centre(reference_items[column], model_name) for column in ITEM_COLUMNS}


def save_centres(centres: dict, main: str, model_name: str, folder=None) -> None:
    folder = interim_dir() if folder is None else folder
    stored = {f"centre_{column}": centres[column] for column in ITEM_COLUMNS}
    np.savez(folder / CENTRES_FILE, choice=np.array(main), model=np.array(model_name), **stored)


def load_centres(folder=None) -> tuple[dict, str]:
    """The frozen centres and the choice of notebook 03 (centred or raw)."""
    folder = interim_dir() if folder is None else folder
    with np.load(folder / CENTRES_FILE) as stored:
        return {c: stored[f"centre_{c}"] for c in ITEM_COLUMNS}, str(stored["choice"])
