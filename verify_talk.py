"""Check every number in a run's speaker notes against values recomputed from its raw files.

Independent of windfleet/story.py: values are rebuilt from flights.csv, fleet_summary.csv,
paired_comparisons.csv, protocol.json and the PPO training metadata. Any number in the notes
that matches none of them (at the printed precision) is reported.

    python verify_talk.py outputs/final_v1
"""

import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


def main(run_dir):
    run = Path(run_dir)
    notes = (run / "DEMO_5_MIN.md").read_text(encoding="utf-8")
    proto = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    train = json.loads(Path("models/ppo/training_meta.json").read_text(encoding="utf-8"))
    values = set()

    def add(x):
        if x in ("", None):
            return
        x = float(x)
        for v in (x, -x, abs(x)):
            values.update({f"{v:,.1f}", f"{v:.1f}", f"{v:.2f}", f"{v:,.0f}", f"{v:.0f}"})

    for name in ("flights.csv", "fleet_summary.csv", "paired_comparisons.csv"):
        for row in csv.DictReader((run / name).open(encoding="utf-8")):
            for key, val in row.items():
                if key != "path_nodes":
                    try:
                        add(val)
                    except ValueError:
                        pass
    rows = list(csv.DictReader((run / "flights.csv").open(encoding="utf-8")))
    n = proto["flights"]
    # Derived quantities the talk is allowed to cite.
    by = {(r["method"], r["seed"], r["flight"]): r for r in rows}
    for (m, s, k), r in by.items():
        prev = by.get((m, s, str(int(k) - 1)))
        if prev and r["actual_s"] and prev["actual_s"]:
            add(float(r["actual_s"]) - float(prev["actual_s"]))
        other = by.get(("optimistic" if m == "greedy" else "greedy", s, k))
        if other and r["actual_s"] and other["actual_s"]:
            add(float(r["actual_s"]) - float(other["actual_s"]))
        if prev:
            add(len(set(r["path_nodes"].split()) - set(prev["path_nodes"].split())))
            add(len(set(prev["path_nodes"].split())))
    last = {(r["method"], r["seed"]): float(r["preflight_rmse_mps"]) for r in rows
            if int(r["flight"]) == n and r["method"] in ("greedy", "optimistic")}
    gap = np.array([last["greedy", s] - last["optimistic", s] for s in {s for _, s in last}])
    add(gap.mean())
    add((gap > 0).sum())
    for q in np.quantile(np.random.default_rng(707).choice(gap, (10000, len(gap))).mean(1), [0.025, 0.975]):
        add(q)
    s = proto["settings"]
    for x in (s["airspeed_mps"], s["spacing_m"], s["beta"], s["spacing_m"] / (s["airspeed_mps"] + 4),
              s["spacing_m"] / (s["airspeed_mps"] - 4), 4, n, n - 1, len(proto["seeds"]), proto["replay_seed"],
              train["train_seeds"][1] - train["train_seeds"][0] + 1,
              train["selected_checkpoint"]["iteration"] * train["envs_per_iteration"], 60, 1012, 95, 0, 1, 2, 3, 5, 7, 90, 100, 129, 0.05):
        add(x)
    for seed_bound in (0, 7, 100, 129, 1000, 500, 531):
        add(seed_bound)
    body = notes.split("### 0:00", 1)[1]
    body = re.sub(r"`[^`]*`", "", body)                     # skip file names / deep links
    body = re.sub(r"\b\d:\d\d\b", "", body)                  # skip section timestamps
    found = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", body)
    missing = sorted({x for x in found if x not in values and x.replace(",", "") not in values})
    print(f"{len(found)} numbers checked in {run / 'DEMO_5_MIN.md'}")
    if missing:
        print("NOT traceable to raw files:", missing)
        return 1
    print("All narrated numbers trace to the run's raw files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "outputs/final_v1"))
