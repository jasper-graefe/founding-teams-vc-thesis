"""Firth's penalised logistic regression for the H1 regressions (ANALYSIS_PLAN.md, section 7; E43).

With few negative teams and about ten coefficients, ordinary maximum likelihood is biased away from
zero, and a thin flag can separate the outcome in a subsample, where the estimate runs off to
infinity. Firth's penalty (Jeffreys prior, half the log determinant of the information) removes
the first-order bias and always gives a finite estimate. The interval comes from the profile of the
penalised likelihood, not from the standard error, because the likelihood is skewed in small
samples (Heinze and Schemper 2002).

The fit is Newton's method with the modified score, the gradient of the penalised likelihood, and
step halving. The tests check it against a general optimiser and against the closed form for a
single binary column, where the estimate is the log odds ratio with half a team added to each cell.

Numerics (E49, after the review by Astra, T13). `firth_logit` prepares the columns before fitting:
a nuisance column without variation, or one that is a linear combination of the others, leaves the
fit and is reported; a focal column that the others determine makes the contrast not estimable.
The remaining columns are standardised, because a raw calendar year next to an intercept stalls
Newton's method. Firth's estimate and its profile interval are equivariant under such affine
changes, so the focal coefficient is transformed back exactly. A fit counts as converged only if
the modified score is close to zero. Each end of the interval carries a status: "ok", "open" (the
profile does not fall far enough by the search limit, which is itself evaluated), "failed" (a
constrained fit near that end did not converge) or "not computed".
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats

MAX_STEP = 5.0  # largest change of a coefficient in one Newton step, as in R's logistf
SEARCH_LIMIT = 15.0  # standardised scale: an end beyond 15 log odds per SD counts as open
SCORE_TOL = 1e-6  # largest modified score accepted as converged


class NotEstimable(np.linalg.LinAlgError):
    """The focal coefficient is not identified in this design; callers report it as no fit."""


def _with_intercept(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.ones(len(x)), x.reshape(len(x), -1)])


def penalised_loglik(design: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    """Log likelihood plus half the log determinant of the Fisher information."""
    eta = design @ beta
    loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    p = special.expit(eta)
    info = design.T @ (design * (p * (1 - p))[:, None])
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0:
        raise np.linalg.LinAlgError("information matrix is singular")
    return loglik + 0.5 * logdet


def _score_and_info(design: np.ndarray, y: np.ndarray, beta: np.ndarray):
    p = special.expit(design @ beta)
    w = p * (1 - p)
    info = design.T @ (design * w[:, None])
    hat = w * np.einsum("ij,jk,ik->i", design, np.linalg.inv(info), design)
    return design.T @ (y - p + hat * (0.5 - p)), info


def _fit(
    design: np.ndarray,
    y: np.ndarray,
    fixed: tuple[int, float] | None = None,
    start: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, bool]:
    """Maximise the penalised likelihood, optionally with one coefficient held at a value.

    Returns the coefficients, the penalised log likelihood and whether the modified score of the
    free coefficients is close to zero at the end.
    """
    k = design.shape[1]
    beta = np.zeros(k) if start is None else np.array(start, dtype=float)
    free = np.ones(k, bool)
    if fixed is not None:
        beta[fixed[0]] = fixed[1]
        free[fixed[0]] = False
    current = penalised_loglik(design, y, beta)
    for _ in range(max_iter):
        score, info = _score_and_info(design, y, beta)
        if np.abs(score[free]).max() < SCORE_TOL:
            return beta, current, True
        step = np.linalg.solve(info[np.ix_(free, free)], score[free])
        largest = np.abs(step).max()
        if largest > MAX_STEP:
            step *= MAX_STEP / largest
        for _ in range(60):
            candidate = beta.copy()
            candidate[free] += step
            value = penalised_loglik(design, y, candidate)
            if value >= current - 1e-12:
                break
            step /= 2
        else:  # no step improves the likelihood: stuck, converged only if the score says so
            return beta, current, bool(np.abs(score[free]).max() < SCORE_TOL)
        beta, current = candidate, value
        if np.abs(step).max() < tol:
            score, _ = _score_and_info(design, y, beta)
            return beta, current, bool(np.abs(score[free]).max() < SCORE_TOL)
    return beta, current, False


def firth_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """The raw fit without preparation: coefficients (intercept first), penalised log likelihood
    and whether it converged. `firth_logit` is the path the analysis uses."""
    design = _with_intercept(x)
    beta, value, converged = _fit(design, np.asarray(y, float))
    return {"params": beta, "penalised_loglik": value, "converged": converged}


def _prepare(x: np.ndarray, column: int) -> tuple[np.ndarray, float, list[int]]:
    """Standardised design, focal column first; its scale; the nuisance columns left out.

    A nuisance column without variation, or one in the span of the intercept and the nuisance
    columns kept before it, leaves. If the kept columns determine the focal column, its coefficient
    is not identified.
    """
    x = np.asarray(x, dtype=float)
    x = x.reshape(len(x), -1)
    mean, sd = x.mean(axis=0), x.std(axis=0)
    if not sd[column] > 0:
        raise NotEstimable("the focal column has no variation")
    z = (x - mean) / np.where(sd > 0, sd, 1.0)
    basis, kept, dropped = np.ones((len(x), 1)), [], []
    for j in range(x.shape[1]):
        if j == column:
            continue
        if not sd[j] > 0:
            dropped.append(j)
            continue
        trial = np.column_stack([basis, z[:, j]])
        if np.linalg.matrix_rank(trial) > basis.shape[1]:
            basis, kept = trial, [*kept, j]
        else:
            dropped.append(j)
    if np.linalg.matrix_rank(np.column_stack([basis, z[:, column]])) <= basis.shape[1]:
        raise NotEstimable("the other columns determine the focal column")
    return z[:, [column, *kept]], float(sd[column]), sorted(dropped)


def _profile_end(
    design: np.ndarray, y: np.ndarray, fit: dict, side: int, level: float
) -> tuple[float, str]:
    """One end of the profile interval of coefficient 1 (the focal column) and its status."""
    centre = fit["params"][1]
    target = fit["penalised_loglik"] - stats.chi2.ppf(level, 1) / 2
    failures: list[bool] = []

    def drop(value: float) -> float:
        _, profile, ok = _fit(design, y, fixed=(1, value), start=fit["params"])
        failures.append(not ok)
        return profile - target

    _, info = _score_and_info(design, y, fit["params"])
    # The distance from the centre is kept as a capped number and tested as such. Tested as outer
    # minus centre, rounding could leave it at 14.999999999999998, so the same trial repeated
    # forever (DR01). Each step doubles the distance until the cap, so no trial repeats.
    distance = min(max(float(np.sqrt(np.linalg.inv(info)[1, 1])), 0.05), SEARCH_LIMIT)
    inner, outer = centre, centre + side * distance
    while True:
        failures.clear()
        above = drop(outer) > 0
        outer_failed = failures[-1]
        if not above:
            break
        if distance >= SEARCH_LIMIT:
            return side * np.inf, "failed" if outer_failed else "open"
        distance = min(2 * distance, SEARCH_LIMIT)
        inner, outer = outer, centre + side * distance
    failures.clear()
    value = float(optimize.brentq(drop, min(inner, outer), max(inner, outer), xtol=1e-10))
    drop(value)
    return value, "failed" if (outer_failed or any(failures)) else "ok"


def firth_logit(
    x: np.ndarray, y: np.ndarray, column: int = 0, level: float = 0.95, sides=(-1, 1)
) -> dict:
    """Estimate and profile interval of one coefficient, on the log odds scale of column.

    x holds the columns without an intercept; column indexes x. Returns the estimate, both ends,
    a status for the estimate and for each end, and the nuisance columns left out. Raises
    NotEstimable (a LinAlgError) if the focal coefficient is not identified.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):  # a NaN used to drop a control (DR02)
        raise ValueError("non-finite entries in the design or the outcome")
    z, scale, dropped = _prepare(x, column)
    design = _with_intercept(z)
    beta, value, converged = _fit(design, y)
    result = {
        "coef": float(beta[1] / scale),
        "low": np.nan,
        "high": np.nan,
        "converged": converged,
        "status": "ok" if converged else "not converged",
        "status_low": "not computed",
        "status_high": "not computed",
        "dropped": dropped,
    }
    if not converged:
        return result
    fit = {"params": beta, "penalised_loglik": value}
    for side, key in ((-1, "low"), (1, "high")):
        if side in sides:
            try:
                end, status = _profile_end(design, y, fit, side, level)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                end, status = np.nan, "failed"  # this end only; estimate and other end stay (DR02)
            result[key], result[f"status_{key}"] = end / scale, status
    return result
