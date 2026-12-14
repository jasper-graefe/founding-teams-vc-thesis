"""Scan files that may leave this machine for personal data from the inputs.

Usage: uv run python -m teamcomp.privacy [folder]

Checks every text file and notebook against the usernames and names in the scraped profiles, and
against patterns for profile links and mail addresses. It prints file names and counts, never a
match, and exits with an error if it finds anything.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from teamcomp.config import ROOT

PATTERNS = {
    "profile link": re.compile(r"linkedin\.com/in/[\w%-]+", re.I),
    "mail address": re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I),
}
SUFFIXES = {".py", ".md", ".ipynb", ".tex", ".json", ".csv", ".txt", ".toml"}
SKIP = {".venv", "__pycache__", ".ruff_cache", ".pytest_cache", "synthetic_data"}
SKIP |= {"test_privacy.py"}  # its examples are invented


def known_people(profiles: dict) -> set[str]:
    """Usernames and full names, lower case. Short strings stay out, they match by chance."""
    names = set()
    for user, profile in profiles.items():
        for value in (user, profile.get("profile_name")):
            text = str(value or "").strip().lower()
            if len(text) >= 6:
                names.add(text)
    return names


def find_tokens(text: str) -> set[str]:
    """Lower-case phrases of one to three words, the forms a name can take in a file."""
    tokens = re.findall(r"[\w.-]+", text.lower())
    phrases = set(tokens)
    for size in (2, 3):
        phrases.update(" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))
    return phrases


def scan_text(text: str, people: set[str]) -> dict[str, int]:
    counts = {name: len(p.findall(text)) for name, p in PATTERNS.items()}
    counts["known person"] = len(find_tokens(text) & people)
    return {k: v for k, v in counts.items() if v}


def scan_folder(folder: Path, people: set[str]) -> dict[str, dict[str, int]]:
    hits = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix not in SUFFIXES or SKIP & set(path.parts):
            continue
        found = scan_text(path.read_text(errors="ignore"), people)
        if found:
            hits[str(path.relative_to(folder))] = found
    return hits


def main() -> int:
    from teamcomp.sample import load_profiles

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    hits = scan_folder(folder, known_people(load_profiles()))
    for name, found in hits.items():
        print(name, found)
    print("clean" if not hits else f"{len(hits)} files need a look")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
