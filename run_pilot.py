"""Reproduce the classroom pilot (development seeds) and its self-contained HTML replay.

The held-out evaluation uses the same ``run_study`` through ``run_final.py``.
"""

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from windfleet.display import write_display
from windfleet.experiment import LABELS, run_field, summarize
from windfleet.model import Grid, Settings

ROOT = Path(__file__).resolve().parent
CODE_FILES = ("windfleet/model.py", "windfleet/experiment.py", "windfleet/ppo.py", "windfleet/display.py",
              "windfleet/replay_template.html", "run_pilot.py", "run_final.py", "train_ppo.py", "select_beta.py")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: sha256(ROOT / name) for name in CODE_FILES if (ROOT / name).exists()}


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def versions():
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        pass
    return out


def run_study(out, seeds, flights, settings, label, policy=None, metrics_only=False, extra=None, notes=None):
    out.mkdir(parents=True, exist_ok=True)
    all_rows, draws, replay = [], {}, None
    with threadpool_limits(limits=1):
        grid = Grid(settings)
        for seed in seeds:
            rows, captured, tries = run_field(grid, settings, seed, flights, seed == seeds[0], policy=policy)
            all_rows.extend(rows)
            draws[seed] = tries
            if captured is not None:
                replay = captured
        summaries, comparisons = summarize(all_rows, seeds, flights)
    methods = list(dict.fromkeys(r["method"] for r in all_rows))
    save_csv(out / "flights.csv", all_rows)
    save_csv(out / "fleet_summary.csv", summaries)
    save_csv(out / "paired_comparisons.csv", comparisons)
    save_json(out / "replay_data.json", replay)
    save_json(out / "protocol.json", {
        "label": label, "settings": asdict(settings), "seeds": list(seeds), "flights": flights,
        "field_draw_attempts": draws, "replay_seed": seeds[0], "methods_run": methods,
        "baseline_pending": [] if "ppo" in methods else ["PPO"], "graph_nodes": len(grid.xy),
        "directed_edges": len(grid.src), "stations": grid.stations.tolist(), "start": grid.start,
        "goal": grid.goal,
        "bootstrap": {"unit": "wind field", "paired": True, "draws": 10000, "rng_seed": 707,
                      "type": "percentile; paired-t interval also reported"},
        "failure_rule": "fleet totals use every field; a failed flight is charged flown time + true time-to-go + 100 s",
        "versions": versions(), "code_sha256": code_hashes(), **(extra or {}),
    })
    if not metrics_only:
        write_display(out, replay, settings, seeds, flights, all_rows, summaries, comparisons, label, notes)
    print(f"{len(all_rows)} flight records in {out.resolve()}")
    for row in summaries:
        print(f"{LABELS[row['method']]:27s} {row['mean_fleet_s']:10.1f} s per fleet   "
              f"complete {row['complete_fields']}/{row['total_fields']}")
    return all_rows, summaries, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--flights", type=int, default=8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/pilot"))
    parser.add_argument("--label", default="Development pilot")
    parser.add_argument("--ppo", type=Path, help="Optional trained PPO checkpoint to include as a baseline.")
    parser.add_argument("--metrics-only", action="store_true", help="Write CSV and metadata without rendering a replay.")
    args = parser.parse_args()
    if args.flights < 1 or not np.isfinite(args.beta) or args.beta < 0:
        parser.error("Choose a positive fleet size and a finite, nonnegative beta.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds; the first is the replay field.")
    if set(args.seeds) & set(range(100, 130)):
        parser.error("Seeds 100-129 are the held-out test set; use run_final.py with the frozen protocol.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.metrics_only and (args.out / "demo.html").exists():
        parser.error("Choose a separate --out for metrics-only runs so the replay and data stay in sync.")
    policy = None
    if args.ppo:
        from windfleet.ppo import PPOPolicy
        policy = PPOPolicy.load(args.ppo)
    run_study(args.out, args.seeds, args.flights, replace(Settings(), beta=args.beta), args.label,
              policy, args.metrics_only)


if __name__ == "__main__":
    main()
