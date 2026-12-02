"""Select the exploration weight beta on development fields only (pre-declared rule).

Rule: among BETAS, choose the lowest mean uncertainty-aware fleet time over development
seeds 0-7; ties (within 1e-9 s) go to the smaller beta. beta = 0 must reproduce greedy.
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from windfleet.experiment import run_field, summarize
from windfleet.model import Grid, Settings

BETAS = (0.0, 0.5, 1.0, 2.0)
DEV_SEEDS = tuple(range(8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/beta_selection"))
    parser.add_argument("--flights", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with threadpool_limits(limits=1):
        grid = Grid(Settings())
        for beta in BETAS:
            settings = replace(Settings(), beta=beta)
            rows = []
            for seed in DEV_SEEDS:
                rows += run_field(grid, settings, seed, args.flights, methods=("greedy", "optimistic"))[0]
            summary, comps = summarize(rows, list(DEV_SEEDS), args.flights)
            by = {r["method"]: r for r in summary}
            comp = [c for c in comps if (c["baseline"], c["contender"]) == ("greedy", "optimistic")][0]
            same = all(a["path_nodes"] == b["path_nodes"] for a, b in zip(
                [r for r in rows if r["method"] == "greedy"], [r for r in rows if r["method"] == "optimistic"]))
            if beta == 0 and not same:
                raise AssertionError("beta = 0 must reproduce greedy routes exactly.")
            records.append({"beta": beta, "optimistic_mean_fleet_s": by["optimistic"]["mean_fleet_s"],
                            "greedy_mean_fleet_s": by["greedy"]["mean_fleet_s"],
                            "saved_vs_greedy_s": comp["mean_seconds_saved_per_fleet"],
                            "ci95_low_s": comp["ci95_low_s"], "ci95_high_s": comp["ci95_high_s"],
                            "optimistic_last_rmse_mps": by["optimistic"]["mean_last_preflight_rmse_mps"],
                            "routes_identical_to_greedy": same})
    best = min(records, key=lambda r: (round(r["optimistic_mean_fleet_s"], 9), r["beta"]))
    with (args.out / "beta_selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.out / "beta_selection.json").write_text(json.dumps({
        "rule": __doc__.strip().splitlines()[2], "dev_seeds": list(DEV_SEEDS), "betas": list(BETAS),
        "selected_beta": best["beta"], "records": records}, indent=2) + "\n", encoding="utf-8")
    for r in records:
        print(f"beta {r['beta']:<4} optimistic {r['optimistic_mean_fleet_s']:9.2f} s   saved vs greedy "
              f"{r['saved_vs_greedy_s']:7.2f} s  [{r['ci95_low_s']:.1f}, {r['ci95_high_s']:.1f}]")
    print("selected beta", best["beta"])


if __name__ == "__main__":
    main()
