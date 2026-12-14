"""Writes power_simulation.csv beside the numbers. Invented data only; takes about half an hour.

Every rate describes a scenario with 15 baseline and 2 new columns, the shape of H2a; none is
H2b's power (D5, T25). Reads and writes the folder of the current data, so a run on invented data
never touches the real numbers (T46).
"""

import json

import pandas as pd
from teamcomp import lock, numbers
from teamcomp.power import detection_rate

lock.refuse_after_freeze("scripts/power_simulation.py")  # it rewrites a frozen output (DR11)

folder = numbers.folder()
sample = json.loads((folder / "numbers.json").read_text())  # notebook 01
NEGATIVES = sample["NegativesTeams"]
POSITIVES = sample["Teams"] - NEGATIVES
# The noisy case draws as many hidden positives as there are doubtful negative teams (whose last
# deal cannot show a stage, or with no evidence either way) and records them as negatives.
DOUBTFUL = sample["DoubtfulNegatives"]
NOISY = f"{DOUBTFUL} positives coded negative"
SCENARIOS = {
    "clean": {},
    NOISY: {"mislabelled": DOUBTFUL},
}

rows = []
for name, options in SCENARIOS.items():
    for gain in (0, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10):  # 0.03: the boundary (T25)
        rows.append({"scenario": name} | detection_rate(POSITIVES, NEGATIVES, gain, **options))
        print(rows[-1], flush=True)
# A new column that is a noisy copy of the informative baseline column and adds nothing. The
# shuffle breaks its link with the baseline, so does it raise false alarms? (review of 2026-11-23)
REDUNDANT = {f"redundant copy, correlation {r}": {"correlation": r} for r in (0.5, 0.8)}
for name, options in REDUNDANT.items():
    rows.append({"scenario": name} | detection_rate(POSITIVES, NEGATIVES, 0, **options))
    print(rows[-1], flush=True)
table = pd.DataFrame(rows).round(3)
table.insert(1, "columns", "15 baseline, 2 new (the shape of H2a)")
table.to_csv(folder / "power_simulation.csv", index=False)
found = table.set_index(["scenario", "true gain"])["shown"]
excluded = table.set_index(["scenario", "true gain"])["interval ends below 0.03"]
numbers.update(
    DetectThreeClean=round(100 * found["clean", 0.03]),
    DetectThreeNoisy=round(100 * found[NOISY, 0.03]),
    ExcludeThreeClean=round(100 * excluded["clean", 0.03]),
    ExcludeThreeNoisy=round(100 * excluded[NOISY, 0.03]),
    DetectFourClean=round(100 * found["clean", 0.04]),
    DetectFourNoisy=round(100 * found[NOISY, 0.04]),
    DetectTenClean=round(100 * found["clean", 0.1]),
    DetectTenNoisy=round(100 * found[NOISY, 0.1]),
    PowerMislabelled=DOUBTFUL,
    FalseAlarm=round(100 * found["clean", 0]),
    FalseAlarmRedundantMid=round(100 * found["redundant copy, correlation 0.5", 0]),
    FalseAlarmRedundantHigh=round(100 * found["redundant copy, correlation 0.8", 0]),
)
