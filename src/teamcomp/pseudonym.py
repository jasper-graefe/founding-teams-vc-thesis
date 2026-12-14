"""Pseudonymous ids. Personal data never leave the input folder; working files use these ids."""

from __future__ import annotations

import hashlib

from teamcomp.config import setting


def founder_id(username: str) -> str:
    return hashlib.sha256((setting("TEAMCOMP_SALT") + username).encode()).hexdigest()[:12]
