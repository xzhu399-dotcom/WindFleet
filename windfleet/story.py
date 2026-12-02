"""Every number narrated in class, computed from the saved raw logs of one run.

Selection rules are fixed in code (not chosen after looking at outcomes):
- Replay field: the run's first seed (declared in the protocol).
- "Learning" frames: greedy sharing, flights 1, 2, 3 and the last flight.
- Exploration example: the first flight >= 2 at which the uncertainty-aware route differs
  from the greedy route on the replay field (falls back to flight 2 if they never differ).
- Route-change example: the first greedy flight >= 2 whose route differs from the previous
  greedy route on the replay field.
- PPO frame: the last flight on the replay field.
Each fact records the CSV row it came from so the talk can be audited against raw logs.
"""

import csv
import json
from pathlib import Path


def _num(v):
    return None if v in ("", None) else float(v)


def load(run_dir):
    run_dir = Path(run_dir)
    flights = list(csv.DictReader((run_dir / "flights.csv").open(encoding="utf-8")))
    summary = {r["method"]: r for r in csv.DictReader((run_dir / "fleet_summary.csv").open(encoding="utf-8"))}
    comps = list(csv.DictReader((run_dir / "paired_comparisons.csv").open(encoding="utf-8")))
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    return flights, summary, comps, protocol


def build_story(run_dir):
    flights, summary, comps, protocol = load(run_dir)
    seed = protocol["replay_seed"]
    n = protocol["flights"]
    sources = []

    def flight(method, k):
        for i, r in enumerate(flights):
            if r["method"] == method and int(r["seed"]) == seed and int(r["flight"]) == k:
                sources.append({"fact": f"{method} flight {k}", "file": "flights.csv", "data_row": i + 1})
                return {"method": method, "flight": k, "status": r["status"], "prior_readings": int(r["prior_readings"]),
                        "prior_sites": int(r["prior_sites"]), "predicted_s": _num(r["predicted_s"]),
                        "actual_s": _num(r["actual_s"]), "oracle_s": _num(r["oracle_s"]), "excess_s": _num(r["excess_s"]),
                        "charged_s": _num(r["charged_s"]), "rmse": _num(r["preflight_rmse_mps"]),
                        "path": [int(x) for x in r["path_nodes"].split()], "edges": int(r["edges"])}
        raise KeyError((method, seed, k))

    greedy = [flight("greedy", k) for k in range(1, n + 1)]
    optimistic = [flight("optimistic", k) for k in range(1, n + 1)]
    explore_k = next((k for k in range(2, n + 1) if greedy[k - 1]["path"] != optimistic[k - 1]["path"]), 2)
    change_k = next((k for k in range(2, n + 1) if greedy[k - 1]["path"] != greedy[k - 2]["path"]), None)
    ppo_last = flight("ppo", n) if "ppo" in summary else None

    def fleet(method):
        r = summary[method]
        return {"mean_fleet_s": _num(r["mean_fleet_s"]), "mean_fleet_excess_s": _num(r["mean_fleet_excess_s"]),
                "complete_fields": int(r["complete_fields"]), "total_fields": int(r["total_fields"]),
                "failures": int(r["failures"]), "timeouts": int(r["timeouts"]),
                "flights_with_loops": int(r["flights_with_loops"]),
                "mean_flight_s": _num(r["mean_flight_s"]), "rmse": _num(r["mean_last_preflight_rmse_mps"])}

    def comparison(a, b):
        for i, c in enumerate(comps):
            if c["baseline"] == a and c["contender"] == b:
                sources.append({"fact": f"{a} -> {b}", "file": "paired_comparisons.csv", "data_row": i + 1})
                return {k: (_num(v) if k not in ("baseline", "contender", "role") else v) for k, v in c.items()}
        return None

    def new_sites(k):
        """Distinct nodes first measured by greedy flight k-1 (revealed before flight k)."""
        before = set().union(*[set(f["path"]) for f in greedy[:k - 2]]) if k > 2 else set()
        return len(set(greedy[k - 2]["path"]) - before)

    story = {
        "label": protocol["label"], "seed": seed, "flights": n, "fields": len(protocol["seeds"]),
        "beta": protocol["settings"]["beta"], "airspeed": protocol["settings"]["airspeed_mps"],
        "spacing": protocol["settings"]["spacing_m"],
        "greedy": greedy, "optimistic": optimistic, "explore_k": explore_k, "change_k": change_k,
        "change_new_sites": new_sites(change_k) if change_k else None,
        "ppo_last": ppo_last, "greedy_last": greedy[-1], "optimistic_last": optimistic[-1],
        "fleet": {m: fleet(m) for m in summary},
        "cmp": {f"{a}->{b}": comparison(a, b) for a, b in (
            ("independent", "greedy"), ("greedy", "optimistic"), ("ppo", "greedy"), ("idw", "greedy"),
            ("ground", "greedy"), ("ppo", "optimistic"))},
        "sources": sources,
    }
    # Paired last-flight preflight RMSE gap (greedy minus uncertainty-aware) across all fields.
    import numpy as np
    last = {(r["method"], r["seed"]): _num(r["preflight_rmse_mps"]) for r in flights
            if int(r["flight"]) == n and r["method"] in ("greedy", "optimistic")}
    seeds = sorted({s for _, s in last})
    gap = np.array([last["greedy", s] - last["optimistic", s] for s in seeds])
    boot = np.random.default_rng(707).choice(gap, size=(10000, len(gap)), replace=True).mean(axis=1)
    story["rmse_gap"] = {"mean_mps": float(gap.mean()), "optimistic_lower_fields": int((gap > 0).sum()),
                         "fields": len(gap), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                         "source": "flights.csv, preflight_rmse_mps at the last flight, greedy minus optimistic"}
    # How representative is the pre-declared replay field? Rank its sharing gain among all fields.
    fleet_tot = {}
    for r in flights:
        if r["method"] in ("independent", "greedy"):
            key = (r["method"], int(r["seed"]))
            fleet_tot[key] = fleet_tot.get(key, 0.0) + _num(r["charged_s"])
    gains = {s: fleet_tot["independent", s] - fleet_tot["greedy", s] for s in sorted({s for _, s in fleet_tot})}
    order = sorted(gains, key=gains.get, reverse=True)
    story["replay_sharing_gain"] = {"seconds": gains[seed], "rank": order.index(seed) + 1, "fields": len(order)}
    story["distinct_sites_last"] = {
        "greedy": len(set().union(*[set(f["path"]) for f in greedy[:-1]])),
        "optimistic": len(set().union(*[set(f["path"]) for f in optimistic[:-1]])),
    }
    return story
