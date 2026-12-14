"""How sensitive the crude H1 contrast is to zeros without evidence (ANALYSIS_PLAN.md, section 9).

The hand check could not settle whether the remaining negative teams had a round, so their zeros
have no evidence either way.
A pre-specified, descriptive tipping point asks how many of those zeros would
have to be hidden positives before the crude difference in rates between exposed and unexposed
teams vanishes (E57, T06; definition agreed with Astra in round 2). It concerns the crude rate
difference only: it neither estimates how many rounds were missed nor says when the adjusted
Firth interval would reach one.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd


def _mask(name: str, values) -> np.ndarray:
    """One mask over all teams: one-dimensional, true or false, nothing missing (DR30). A cast to
    booleans would read a missing value as true, and broadcasting would stretch a short one."""
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if values.dtype != bool:
        if pd.isna(values).any():
            raise ValueError(f"{name} has missing values.")
        if not set(np.unique(values).tolist()) <= {0, 1}:
            raise ValueError(f"{name} must hold 0 and 1 only.")
    return values.astype(bool)


def tipping_point(exposed: np.ndarray, positive: np.ndarray, unresolved: np.ndarray) -> dict:
    """The smallest number of unresolved zeros, turned positive, that erases the crude contrast.

    exposed, positive and unresolved are boolean arrays over all teams; unresolved marks negative
    teams whose zero lacks evidence. For k = 0, 1, ..., the two extreme allocations move zeros of
    the unexposed teams first (x_min = max(0, k - u0) go to exposed teams) or of the exposed teams
    first (x_max = min(k, u1)). For each, the first k at which (a + x)/n1 - (b + k - x)/n0 reaches
    zero or changes sign against k = 0 is reported, from exact fractions. An initial tie gives
    k = 0. If only turning every unresolved zero positive equalises the rates, the result says so.
    """
    exposed, positive, unresolved = (
        _mask(name, values)
        for name, values in (
            ("exposed", exposed),
            ("positive", positive),
            ("unresolved", unresolved),
        )
    )
    if not len(exposed) == len(positive) == len(unresolved):
        raise ValueError("The three masks must cover the same teams.")  # no broadcasting (DR30)
    if (unresolved & positive).any():
        raise ValueError("An unresolved zero cannot be positive.")
    n1, n0 = int(exposed.sum()), int((~exposed).sum())
    a, b = int((positive & exposed).sum()), int((positive & ~exposed).sum())
    u1, u0 = int((unresolved & exposed).sum()), int((unresolved & ~exposed).sum())
    if not (n1 and n0):
        raise ValueError("Both groups need teams.")
    start = Fraction(a, n1) - Fraction(b, n0)
    result = {"difference at k = 0": float(start), "unresolved zeros": u1 + u0}
    for label, allocate in (
        ("unexposed first", lambda k: max(0, k - u0)),
        ("exposed first", lambda k: min(k, u1)),
    ):
        found, note = None, ""
        for k in range(u1 + u0 + 1):
            x = allocate(k)
            diff = Fraction(a + x, n1) - Fraction(b + k - x, n0)
            if diff == 0 or (start != 0 and (diff > 0) != (start > 0)):
                found = k
                break
        if found is None:
            note = "never, even with every unresolved zero positive"
        elif found == u1 + u0:
            everyone = a + u1 == n1 and b + u0 == n0
            note = (
                "only when every team is positive"
                if everyone
                else "only with every unresolved zero positive"
            )
        result[f"k, {label}"] = found
        result[f"note, {label}"] = note
    return result
