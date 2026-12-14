"""Writes invented data in the format of the real inputs, so that every notebook runs.

Nothing here comes from real people or firms. Outcomes are random, so results on these data mean
nothing. Usage: uv run python scripts/make_synthetic_data.py [folder]
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
JOBS = [
    "Software Engineer", "Senior Software Engineer", "Data Scientist", "Research Scientist",
    "Product Manager", "Sales Manager", "Marketing Manager", "Consultant", "Senior Consultant",
    "Business Development Manager", "Investment Analyst", "Director of Engineering",
    "VP of Sales", "Graphic Designer", "Project Manager", "Director", "Summer Intern",
    "Co-Founder",  # so that some founders have founded before
]
# A few prestigious names, so that the prestige score varies (no real person behind them)
EMPLOYER_NAMES = {3: "Google", 11: "McKinsey & Company"}
SCHOOLS = ["University of Nowhere"] * 5 + ["Stanford University"]
SIDE_JOBS = ["Board Member", "Advisor", "Angel Investor"]
DEGREES = [
    "BS, Computer Science", "Bachelor of Engineering", "MBA", "Master of Science, Physics",
    "BA, History", "PhD, Biology", "BA, Economics", "",
]
STARTS = ["Seed Round", "Angel (individual)", "Accelerator/Incubator", "Grant",
          "University Spin-Out", "Early Stage VC", "Equity Crowdfunding"]
LASTS = ["Seed Round", "Early Stage VC", "Later Stage VC", "Merger/Acquisition", "Grant",
         "Secondary Transaction - Private", "Debt - General", "Accelerator/Incubator"]
ROUNDS = ["SEED", "SERIES_A", "SERIES_B", "SERIES_UNKNOWN", "GRANT", "DEBT_FINANCING", None]


def date(month: int) -> str:
    return f"{MONTHS[month % 12]} {month // 12}"


def job(rng, month, length, employer, title=None):
    return {
        "title": title or str(rng.choice(JOBS)),
        "company_name": EMPLOYER_NAMES.get(employer % 40, f"Employer {employer}"),
        "location": "",
        "start_date": date(month),
        "end_date": date(month + length),
        "company_linked_url": f"https://www.linkedin.com/company/{900000 + employer}/",
    }


def person(rng, user, jobs):
    year = int(rng.integers(1995, 2016))
    degree = str(rng.choice(DEGREES))
    return {
        "username": user, "profile_name": f"Invented Person {user}", "about": "", "followers": 0,
        "Location_Name": "", "posts": [], "comments": [], "reactions": [], "experience": jobs,
        "education": [{"degree": degree, "institution": str(rng.choice(SCHOOLS)), "uni_url": "",
                       "start_date": str(year), "end_date": str(year + 4)}],
    }


def make(folder: Path, startups: int = 1500, other_firms: int = 4000, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    pages, profiles, firms, owners = [], [], [], {}
    for i in range(startups):
        slug, numeric = f"startup-{i}", 100000 + i
        first_year = int(rng.integers(2011, 2023))
        first_month = first_year * 12 + int(rng.integers(12))
        pages.append({
            "universalName": slug, "entityUrn": f"urn:li:fs_normalized_company:{numeric}",
            "name": f"Startup {i}", "callToAction": {"url": f"https://www.startup{i}.example/"},
            "staffCount": int(rng.lognormal(3, 1.3)),
            "foundedOn": {"year": first_year - int(rng.integers(0, 3))},
            "fundingData": {"lastFundingRound": {"fundingType": rng.choice(ROUNDS)}},
        })
        url = f"https://www.linkedin.com/company/{numeric}/"
        team = int(rng.choice([1, 2, 3, 4], p=[0.6, 0.28, 0.1, 0.02]))
        shared = int(rng.integers(300))
        shared_start = first_month - int(rng.integers(40, 90))
        for f in range(team):
            start = first_month + int(rng.integers(-36, 20))
            lead = str(rng.choice(["Co-Founder", "Founding Engineer"], p=[0.92, 0.08]))
            jobs = [{"title": lead, "company_name": f"Startup {i}", "location": "",
                     "start_date": date(start), "end_date": "Present", "company_linked_url": url}]
            month = start - int(rng.integers(30, 120))
            for _ in range(int(rng.integers(1, 5))):
                length = int(rng.integers(6, 40))
                jobs.append(job(rng, month, length, int(rng.integers(300))))
                month += length
            if team > 1 and rng.random() < 0.3:
                jobs.append(job(rng, shared_start + int(rng.integers(6)), 30, shared))
            if rng.random() < 0.2:
                side = str(rng.choice(SIDE_JOBS))
                jobs.append(job(rng, start - 12, 6, int(rng.integers(300)), side))
            profiles.append(person(rng, f"f{i}x{f}", jobs))
        for e in range(int(rng.choice([0, 1, 2, 3, 5, 8]))):
            month = first_month + int(rng.integers(0, 40))
            title = str(rng.choice([*JOBS, "CTO", "COO"]))
            month = month if title not in ("CTO", "COO") else first_month - 6
            staff = {"title": title, "company_name": f"Startup {i}", "location": "",
                     "start_date": date(month), "end_date": "Present", "company_linked_url": url}
            profiles.append(person(rng, f"e{i}x{e}", [staff]))
        owners.setdefault(slug, []).append(profiles[-1])
        total = float(np.round(rng.lognormal(0.5, 1.8), 2))
        listed = slug if rng.random() > 0.1 else None  # a few firms link through the domain only
        domain = f"www.startup{i}.example"
        firms.append(firm(rng, i, listed, domain, first_year, first_month, total))
    for i in range(startups, startups + other_firms):
        year = int(rng.integers(2005, 2024))
        total = float(np.round(rng.lognormal(0.5, 1.8), 2))
        slug = f"other-{i}" if rng.random() < 0.6 else None
        firms.append(firm(rng, i, slug, None, year, year * 12, total))
    qiwei, pitchbook = folder / "qiwei", folder / "pitchbook"
    qiwei.mkdir(parents=True, exist_ok=True)
    pitchbook.mkdir(parents=True, exist_ok=True)
    (folder / "SYNTHETIC").write_text("Invented data, see scripts/make_synthetic_data.py\n")
    (qiwei / "combined_company.json").write_text(json.dumps(pages, default=str))
    (qiwei / "combined_company_10000.json").write_text(json.dumps(profiles))
    (qiwei / "combined_profiles.json").write_text(json.dumps([]))
    (qiwei / "employee_profiles.json").write_text(json.dumps(owners))
    (qiwei / "founders.json").write_text(json.dumps({}))
    with gzip.open(pitchbook / "pb_company_master.csv.gz", "wt") as f:
        pd.DataFrame(firms).to_csv(f, index=False)


def firm(rng, i, slug, domain, year, month, total) -> dict:
    single = rng.random() < 0.3
    first_type = str(rng.choice(STARTS, p=[0.35, 0.1, 0.2, 0.1, 0.05, 0.15, 0.05]))
    last_type = first_type if single else str(rng.choice(LASTS))
    first_size = float(np.round(rng.lognormal(-0.5, 1.2), 2)) if rng.random() < 0.75 else None
    return {
        "CompanyID": f"C{i}", "FirstFinancingDealID": f"D{i}",
        "LastFinancingDealID": f"D{i}" if single else f"L{i}",
        "CompanyName": f"Startup {i}" if rng.random() > 0.1 else f"Firm {i * 7}",
        "HQCountry": str(rng.choice(["United States", "Germany", "Portugal"], p=[0.8, 0.1, 0.1])),
        "HQGlobalRegion": str(rng.choice(["Americas", "Europe"], p=[0.8, 0.2])),
        "PrimaryIndustrySector": str(rng.choice(
            ["Information Technology", "Healthcare", "Consumer Products and Services (B2C)"]
        )),
        "linkedin_company_slug": slug, "website_domain": domain, "YearFounded": year - 1,
        "FirstFinancingDate": f"{month // 12}-{month % 12 + 1:02d}-15",
        "FirstFinancingDealType": first_type, "FirstFinancingSize": first_size,
        "LastFinancingDate": f"{year + 3}-06-01", "LastFinancingDealType": last_type,
        "OwnershipStatus": str(rng.choice(["Privately Held (backing)", "Acquired/Merged"])),
        "BusinessStatus": str(rng.choice(["Generating Revenue", "Out of Business"], p=[0.9, 0.1])),
        "TotalRaised": first_size if single else total,
    }


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_data"))
