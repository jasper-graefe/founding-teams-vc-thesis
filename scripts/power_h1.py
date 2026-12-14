"""Writes power_h1.csv beside the numbers: the odds ratios the H1 regressions can find. Invented
data only.

The main columns use Firth's fit with its profile interval, as the H1 regressions do (E43); the
ordinary fit stands beside it for comparison. A failed fit counts as not detected, and the share
of failed fits stands beside each rate (T25). Reads and writes the folder of the current data, so a
run on invented data never touches the real numbers (T46).
"""

import json

import pandas as pd
from teamcomp import lock, numbers
from teamcomp.power import odds_ratio_detection

lock.refuse_after_freeze("scripts/power_h1.py")  # it rewrites a frozen output (DR11)

folder = numbers.folder()
sample = json.loads((folder / "numbers.json").read_text())  # notebooks 01 and 02
TEAMS, NEGATIVES = sample["Teams"], sample["NegativesTeams"]
SHARES = {"H1a": sample["TechBusinessShare"] / 100, "H1b": sample["ConcurrentShare"] / 100}

rows = []
for ratio in (1, 2, 3, 4, 5, 6):
    row = {"odds ratio": ratio}
    for name, share in SHARES.items():
        for label, estimator in (("", "firth"), (", ordinary fit", "ml")):
            result = odds_ratio_detection(TEAMS, NEGATIVES, ratio, share, estimator=estimator)
            row[f"{name}{label}"] = result["detected"]
            row[f"{name}{label}, failed fits"] = result["failed fits"]
    rows.append(row)
table = pd.DataFrame(rows).round(3)
table.to_csv(folder / "power_h1.csv", index=False)
found = table.set_index("odds ratio")[list(SHARES)]
numbers.update(
    PowerTwoLow=round(100 * found.loc[2].min()),
    PowerTwoHigh=round(100 * found.loc[2].max()),
    PowerFourLow=round(100 * found.loc[4].min()),
    PowerFourHigh=round(100 * found.loc[4].max()),
)
print(table)
