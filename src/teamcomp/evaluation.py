"""Paired model comparison: repeated cross-validation and the corrected resampled t-test.

Two models are compared on the same folds. Folds share training data, so the fold differences are
correlated and the plain t-test is too narrow. Nadeau and Bengio (2003) correct its variance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def _two_classes(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


def fold_indices(
    y: np.ndarray, groups: np.ndarray, splits: int = 5, repeats: int = 10, seed: int = 0
):
    """Stratified folds that keep each group (a serial founder's startups) on one side."""
    for repeat in range(repeats):
        folds = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed + repeat)
        yield from folds.split(np.zeros(len(y)), y, groups)


def paired_differences(
    base: np.ndarray,
    full: np.ndarray,
    y: np.ndarray,
    make_model: Callable,
    groups: np.ndarray | None = None,
    splits: int = 5,
    repeats: int = 10,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """AUC and PR-AUC of the base and the full model on every fold. Each fold fits fresh models."""
    groups = np.arange(len(y)) if groups is None else groups
    rows = []
    for train, test in fold_indices(y, groups, splits, repeats, seed):
        if not (_two_classes(y[train]) and _two_classes(y[test])):
            rows.append([np.nan] * 4)  # no AUC on one class: the comparison is not estimable
            continue
        p_base = make_model().fit(base[train], y[train]).predict_proba(base[test])[:, 1]
        p_full = make_model().fit(full[train], y[train]).predict_proba(full[test])[:, 1]
        rows.append(
            [
                roc_auc_score(y[test], p_base),
                roc_auc_score(y[test], p_full),
                average_precision_score(y[test], p_base),
                average_precision_score(y[test], p_full),
            ]
        )
    table = np.array(rows)
    return {
        "auc_base": table[:, 0],
        "auc_full": table[:, 1],
        "pr_base": table[:, 2],
        "pr_full": table[:, 3],
    }


def out_of_fold(
    x: np.ndarray,
    y: np.ndarray,
    make_model: Callable,
    groups: np.ndarray | None = None,
    splits: int = 5,
    repeats: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Each team's predicted probability from models that did not see it, over all repeats."""
    groups = np.arange(len(y)) if groups is None else groups
    total, count = np.zeros(len(y)), np.zeros(len(y))
    for train, test in fold_indices(y, groups, splits, repeats, seed):
        total[test] += make_model().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        count[test] += 1
    return total / count


def within_strata_auc(y: np.ndarray, scores: np.ndarray, strata: np.ndarray) -> float:
    """AUC over pairs of teams inside one stratum, so gaps between strata cannot help."""
    aucs, weights = [], []
    for stratum in np.unique(strata):
        inside = strata == stratum
        positives, negatives = int(y[inside].sum()), int((1 - y[inside]).sum())
        if positives and negatives:
            aucs.append(roc_auc_score(y[inside], scores[inside]))
            weights.append(positives * negatives)
    if not aucs:
        return np.nan  # no stratum holds both classes: the diagnostic is not estimable
    return float(np.average(aucs, weights=weights))


def corrected_interval(
    differences: np.ndarray, test_share: float = 0.2, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean difference with the interval of the corrected resampled t-test.

    test_share is the share of the data in each test fold, 1/5 for five folds. With correlated
    folds, more repeats do not shrink the term test_share / (1 - test_share).
    """
    differences = np.asarray(differences, dtype=float)
    folds = len(differences)
    mean = float(differences.mean())
    variance = (1 / folds + test_share / (1 - test_share)) * differences.var(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, folds - 1) * np.sqrt(variance)
    return mean, float(mean - half), float(mean + half)


def holdout_gain(
    base: np.ndarray,
    full: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    make_model: Callable,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Fit on one part, score on the other, with a paired bootstrap of the test teams."""
    p_base = make_model().fit(base[train], y[train]).predict_proba(base[test])[:, 1]
    p_full = make_model().fit(full[train], y[train]).predict_proba(full[test])[:, 1]
    return paired_bootstrap(y[test], p_base, p_full, draws, seed)


def paired_bootstrap(
    y: np.ndarray, p_base: np.ndarray, p_full: np.ndarray, draws: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Difference in AUC on fixed predictions. Draws with only one class are skipped."""
    if y.min() == y.max():
        raise ValueError("A test set with one class has no AUC.")
    rng = np.random.default_rng(seed)
    gains = []
    while len(gains) < draws:
        pick = rng.integers(len(y), size=len(y))
        if y[pick].min() != y[pick].max():
            gains.append(
                roc_auc_score(y[pick], p_full[pick]) - roc_auc_score(y[pick], p_base[pick])
            )
    auc_base, auc_full = roc_auc_score(y, p_base), roc_auc_score(y, p_full)
    low, high = np.percentile(gains, [2.5, 97.5])
    return {
        "auc_base": float(auc_base),
        "auc_full": float(auc_full),
        "gain": float(auc_full - auc_base),
        "low": float(low),
        "high": float(high),
    }


def expanding_window(
    base: np.ndarray,
    full: np.ndarray,
    y: np.ndarray,
    years: np.ndarray,
    first_test_year: int,
    make_model: Callable,
    draws: int = 2000,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, float]:
    """Each test year is predicted from all earlier years, then the predictions are pooled.

    A serial founder's earlier startups leave the training data of the year the founder is tested.
    """
    index, p_base, p_full = [], [], []
    for year in sorted(set(years[years >= first_test_year])):
        train, test = years < year, years == year
        if groups is not None:
            train = train & ~np.isin(groups, groups[test])
        p_base.append(make_model().fit(base[train], y[train]).predict_proba(base[test])[:, 1])
        p_full.append(make_model().fit(full[train], y[train]).predict_proba(full[test])[:, 1])
        index.append(np.flatnonzero(test))
    order = np.concatenate(index)
    return paired_bootstrap(y[order], np.concatenate(p_base), np.concatenate(p_full), draws, seed)


def shuffle_within(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of the row numbers that moves rows only inside their stratum."""
    order = np.arange(len(strata))
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        order[members] = rng.permutation(members)
    return order


def _fold_auc(x: np.ndarray, y: np.ndarray, train, test, make_model) -> float:
    model = make_model().fit(x[train], y[train])
    return roc_auc_score(y[test], model.predict_proba(x[test])[:, 1])


def _gain_on_folds(new: np.ndarray, base: np.ndarray, y, folds, base_scores, make_model) -> float:
    full = np.c_[base, new]
    scores = [_fold_auc(full, y, train, test, make_model) for train, test in folds]
    return float(np.mean(scores) - np.mean(base_scores))


def permutation_test(
    base: np.ndarray,
    new: np.ndarray,
    y: np.ndarray,
    strata: np.ndarray,
    make_model: Callable,
    shuffles: int = 2000,
    repeats: int = 2,
    seed: int = 0,
    jobs: int = 4,
    groups: np.ndarray | None = None,
) -> dict[str, float]:
    """Is the gain larger than new columns shuffled among comparable teams would give?

    The new columns move as one block inside each stratum, so they keep their link to each other
    and to the stratum, and lose only their link to the team. The reduced number of repeats and
    the fixed penalty keep the many refits affordable.
    """
    groups = np.arange(len(y)) if groups is None else groups
    folds = list(fold_indices(y, groups, repeats=repeats, seed=seed))
    one_class = [
        i for i, (tr, te) in enumerate(folds) if not (_two_classes(y[tr]) and _two_classes(y[te]))
    ]
    if one_class:
        return _not_estimable(f"{len(one_class)} folds with one class")
    base_scores = [_fold_auc(base, y, train, test, make_model) for train, test in folds]
    observed = _gain_on_folds(new, base, y, folds, base_scores, make_model)
    orders = [shuffle_within(strata, np.random.default_rng(seed + 1 + i)) for i in range(shuffles)]
    null = np.array(
        Parallel(n_jobs=jobs)(
            delayed(_gain_on_folds)(new[order], base, y, folds, base_scores, make_model)
            for order in orders
        )
    )
    if not (np.isfinite(observed) and np.all(np.isfinite(null))):
        return _not_estimable("an observed or shuffled gain is not finite")
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "p_value": float((1 + (null >= observed).sum()) / (1 + shuffles)),
        "status": "ok",
    }


def _not_estimable(reason: str) -> dict:
    """A test that never yielded a statistic gets no p-value, not the smallest one (E51, T12)."""
    nan = float("nan")
    return {
        "observed": nan,
        "null_mean": nan,
        "null_p95": nan,
        "p_value": nan,
        "status": f"not estimable: {reason}",
    }


def guarded_gain(base, full, y, model, **options) -> dict:
    """The gain in AUC with its corrected interval, or the reason there is none (DR19).

    A variant can leave a fold with one class, or a fit that fails; then the row reads "not
    estimable" with that reason instead of stopping the notebook or printing "too few". Any other
    error stays visible.
    """
    empty = {"gain": np.nan, "low": np.nan, "high": np.nan}
    try:
        scores = paired_differences(base, full, y, model, **options)
    except np.linalg.LinAlgError:
        return empty | {"status": "not estimable: fit failed"}
    differences = scores["auc_full"] - scores["auc_base"]
    if np.isnan(differences).any():  # paired_differences leaves a fold with one class empty
        return empty | {"status": "not estimable: a fold with one class"}
    gain, low, high = corrected_interval(differences)
    finite = bool(np.isfinite([gain, low, high]).all())
    return {"gain": gain, "low": low, "high": high, "status": "ok" if finite else "not estimable"}


def h2_verdict(gain, low, high, fixed_gain, p_value, level: float = 0.05) -> str:
    """The one H2 rule of evaluation, simulation and publication (E51; T11, T12, T18).

    Shown needs a positive tuned gain, a positive fixed-penalty gain (the statistic of the
    permutation test) and p of at most level. Harmful needs a tuned interval entirely below zero.
    A missing or infinite statistic, either end of the interval included, makes the comparison
    not estimable (DR17); everything else is not shown.
    """
    values = (gain, low, high, fixed_gain, p_value)
    if any(v is None or not np.isfinite(float(v)) for v in values):
        return "not estimable"
    if gain > 0 and fixed_gain > 0 and p_value <= level:
        return "shown"
    if high < 0:
        return "harmful"
    return "not shown"


def failed_criteria(gain, fixed_gain, p_value, level: float = 0.05) -> str:
    """Which of the three conditions for shown failed, for the text."""
    failed = []
    if not gain > 0:
        failed.append("tuned gain not positive")
    if not fixed_gain > 0:
        failed.append("fixed-penalty gain not positive")
    if not p_value <= level:
        failed.append(f"p above {level}")
    return "; ".join(failed)


def reading(
    gain: float,
    low: float,
    high: float,
    fixed_gain: float,
    p_value: float,
    temporal_gain: float,
    temporal_high: float,
    smallest_gain: float = 0.03,
    level: float = 0.05,
) -> dict[str, object]:
    """The rule of ANALYSIS_PLAN.md, section 7, applied to one comparison.

    The verdict comes from h2_verdict. The rest describes: where the smallest gain of interest
    lies against the interval, and what the later-cohort check shows. That check decides nothing;
    it reports an interval below zero, and opposite point estimates only after a positive main
    estimate and with that interval below zero (T08, DR20).
    """
    verdict = h2_verdict(gain, low, high, fixed_gain, p_value, level)
    finite = verdict != "not estimable"
    below = bool(np.isfinite(temporal_high) and temporal_high < 0)
    return {
        "verdict": verdict,
        "failed criteria": failed_criteria(gain, fixed_gain, p_value, level)
        if verdict in ("not shown", "harmful")
        else "",
        "interval ends below the smallest gain of interest": bool(finite and high < smallest_gain),
        "later-cohort interval below zero": below,
        "point estimates of opposite signs": bool(
            finite and gain > 0 and below and np.isfinite(temporal_gain) and temporal_gain < 0
        ),
    }


def rule_on_folds(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, repeats: int = 10, seed: int = 0
) -> np.ndarray:
    """AUC of a fixed score on the folds of paired_differences. A rule needs no fit."""
    return np.array(
        [
            roc_auc_score(y[test], score[test])
            for _, test in fold_indices(y, groups, repeats=repeats, seed=seed)
        ]
    )
