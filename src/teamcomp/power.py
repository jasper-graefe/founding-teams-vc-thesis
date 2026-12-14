"""What can the design detect? A simulation on invented data, before any model sees real labels.

Each simulated team has columns with normal noise and a shift for the positive class. The shift
sets the true AUC, so the true gain from the new columns is known in advance. The evaluation then
runs as planned: same sample size, same folds, same test. Two things the real data will have can
be switched on: a new column whose noise is correlated with a baseline column, and positive firms
that were coded as negative. The penalty stays fixed, because a search over it costs much time and
hardly changes the result. Written up in ANALYSIS_PLAN.md, run by scripts/power_simulation.py.

Every rate describes its simulated scenario: 15 baseline columns and 2 new ones, the shape of H2a.
No scenario has the shape of H2b, so no rate is H2b's power (D5, T25). The true gain is the
population gain of the best linear rule in the simulated data. The fitted learner at this training
size reaches less on average, which the mean estimate shows; the interval targets the learner's
gain, so a false exclusion of 0.03 at a true gain of 0.03 (T25) includes that shortfall.
"""

from __future__ import annotations

import warnings

import numpy as np
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from teamcomp.evaluation import corrected_interval, h2_verdict, paired_differences, permutation_test
from teamcomp.firth import firth_logit

SMALLEST_GAIN = 0.03  # the smallest gain of interest (plan, section 7)


def shift_for(auc: float) -> float:
    """Distance between class means, in standard deviations, that gives this true AUC."""
    return float(np.sqrt(2) * stats.norm.ppf(auc))


def added_shift(base_auc: float, gain: float, correlation: float = 0.0) -> float:
    """Shift of one new column that lifts the true AUC by gain.

    The noise of the new column may correlate with the noise of the informative baseline column.
    The solution holds the true gain fixed: a correlated column needs a different shift to add the
    same information.
    """
    base = shift_for(base_auc)
    total = shift_for(base_auc + gain)
    return float(correlation * base + np.sqrt((1 - correlation**2) * (total**2 - base**2)))


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))


def _one_run(
    seed: int,
    positives: int,
    negatives: int,
    base_auc: float,
    gain: float,
    base_columns: int,
    new_columns: int,
    correlation: float,
    mislabelled: int,
    shuffles: int,
) -> tuple[float, float, float, str]:
    rng = np.random.default_rng(seed)
    truth = np.r_[np.ones(positives + mislabelled, int), np.zeros(negatives - mislabelled, int)]
    observed = truth.copy()
    observed[:mislabelled] = 0
    base = rng.normal(size=(len(truth), base_columns))
    new = rng.normal(size=(len(truth), new_columns))
    new[:, 0] = correlation * base[:, 0] + np.sqrt(1 - correlation**2) * new[:, 0]
    new[:, 0] += added_shift(base_auc, gain, correlation) * truth
    base[:, 0] += shift_for(base_auc) * truth
    scores = paired_differences(base, np.c_[base, new], observed, _model, seed=seed)
    mean, low, high = corrected_interval(scores["auc_full"] - scores["auc_base"])
    strata = rng.integers(0, 5, len(truth))  # no link to anything, as for an unrelated depth level
    test = permutation_test(
        base, new, observed, strata, _model, shuffles=shuffles, repeats=1, seed=seed, jobs=1
    )
    verdict = h2_verdict(mean, low, high, test["observed"], test["p_value"])  # E51
    return mean, low, high, verdict


def detection_rate(
    positives: int,
    negatives: int,
    gain: float,
    base_auc: float = 0.65,
    base_columns: int = 15,
    new_columns: int = 2,
    correlation: float = 0.0,
    mislabelled: int = 0,
    runs: int = 300,
    jobs: int = 6,
    shuffles: int = 99,
) -> dict[str, float]:
    """How often one study finds the gain, how far a single estimate can fall from it, and where
    its interval ends (T25): how often it ends below 0.03 is a false exclusion when the true gain
    is 0.03 or more."""
    results = Parallel(n_jobs=jobs)(
        delayed(_one_run)(
            seed,
            positives,
            negatives,
            base_auc,
            gain,
            base_columns,
            new_columns,
            correlation,
            mislabelled,
            shuffles,
        )
        for seed in range(runs)
    )
    means, lows, highs, verdicts = map(np.array, zip(*results, strict=True))
    return {
        "true gain": gain,
        "shown": float((verdicts == "shown").mean()),
        "interval above zero": float((lows > 0).mean()),
        "interval below zero": float((highs < 0).mean()),
        "interval ends below 0.03": float((highs < SMALLEST_GAIN).mean()),
        "estimate at or below zero": float((means <= 0).mean()),
        "not estimable": float((verdicts == "not estimable").mean()),  # from the verdict (DR22)
        "mean estimate": float(np.nanmean(means)),
        "sd of estimate": float(np.nanstd(means, ddof=1)),
        "mean lower end": float(np.nanmean(lows)),
        "mean upper end": float(np.nanmean(highs)),
    }


def odds_ratio_detection(
    teams: int,
    negatives: int,
    odds_ratio: float,
    share: float,
    runs: int = 1000,
    seed: int = 0,
    estimator: str = "firth",
) -> dict[str, float]:
    """Share of runs in which the H1 regression puts the interval above one, and of failed fits.

    One binary column with the given share and true odds ratio, next to controls of the size the
    H1 regressions have: two continuous, six binary. The intercept hits the number of negatives.
    estimator "firth" is the main H1 fit with its profile interval (E43), "ml" the ordinary fit
    with a Wald interval. Only the lower end is profiled, because detection needs only it. A fit
    that fails (no convergence, a failed lower end, separation for the ordinary fit, which is also
    checked for convergence, DR22) counts as not detected, and its share is reported (T25).
    """
    rng = np.random.default_rng(seed)
    grid = np.linspace(-4, 6, 201)
    found = failed = 0
    for _ in range(runs):
        flags = [rng.random(teams) < p for p in (0.8, 0.5, 0.2, 0.25, 0.16, 0.16)]
        controls = np.column_stack([rng.normal(size=(teams, 2)), *flags]).astype(float)
        column = (rng.random(teams) < share).astype(float)
        signal = np.log(odds_ratio) * column + controls[:, :2].sum(axis=1) / 5 - controls[:, 6] / 2
        rates = [(1 / (1 + np.exp(-(a + signal)))).mean() for a in grid]
        intercept = grid[np.argmin(np.abs(np.array(rates) - (1 - negatives / teams)))]
        y = (rng.random(teams) < 1 / (1 + np.exp(-(intercept + signal)))).astype(int)
        x = np.column_stack([column, controls])
        try:
            if estimator == "firth":
                result = firth_logit(x, y, 0, sides=(-1,))  # the shared path of the H1 fits
                if result["status"] != "ok" or result["status_low"] == "failed":
                    failed += 1  # counted as not detected, and reported (T25)
                    continue
                low = result["low"]
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
                if not fit.mle_retvals["converged"]:  # an unconverged fit is no estimate (DR22)
                    failed += 1
                    continue
                low = fit.conf_int()[1, 0]
        except (np.linalg.LinAlgError, sm.tools.sm_exceptions.PerfectSeparationError):
            failed += 1
            continue
        found += low > 0
    return {"detected": found / runs, "failed fits": failed / runs}
