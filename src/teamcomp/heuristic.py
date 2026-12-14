"""The rule of thumb the models are compared with: did a founder go to a top university or work at
a top employer? Register E13. The lists are short and fixed before any result, on purpose.
"""

from __future__ import annotations

import re

import pandas as pd

from teamcomp.parsing import norm

TOP_UNIVERSITIES = re.compile(
    r"\b(harvard|stanford|massachusetts institute of technology|mit|yale|princeton"
    r"|columbia university|university of pennsylvania|wharton|cornell|dartmouth|brown university"
    r"|university of california berkeley|uc berkeley|california institute of technology|caltech"
    r"|university of chicago|university of oxford|oxford university|university of cambridge"
    r"|cambridge university|eth zurich|insead|london school of economics|imperial college)\b"
)
TOP_EMPLOYERS = re.compile(
    r"\b(mckinsey|bain|boston consulting group|bcg|goldman sachs|morgan stanley|jp morgan"
    r"|jpmorgan|google|apple|microsoft|amazon|facebook|meta platforms)\b"
)


def is_top_university(name: object) -> bool:
    return bool(TOP_UNIVERSITIES.search(norm(name)))


def is_top_employer(name: object) -> bool:
    return bool(TOP_EMPLOYERS.search(norm(name)))


def prestige_score(careers: pd.DataFrame, degrees: pd.DataFrame) -> int:
    """0, 1 or 2 for one founder: a top employer before the start, a top university."""
    employer = bool(careers["company_name"].map(is_top_employer).any())
    university = bool(degrees["institution"].map(is_top_university).any())
    return int(employer) + int(university)
