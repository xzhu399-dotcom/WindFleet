"""Run isolated, sequential fleets on matched synthetic wind fields."""

import numpy as np
from scipy import stats

from .model import (
    Observations, bellman_values, edge_times, gp_predict, idw_predict, planning_cost, shortest_path,
)


LABELS = {
    "independent": "Independent",
    "greedy": "Greedy sharing",
    "optimistic": "Uncertainty-aware sharing",
    "agnostic": "Wind-agnostic",
    "ground": "Ground sensors",
    "idw": "IDW sharing",
    "ppo": "PPO (model-free RL)",
    "oracle": "Oracle",
}
MAIN = ("independent", "greedy", "optimistic")
REPLAY = ("greedy", "optimistic", "independent", "ppo", "idw", "ground")
SHARING = {"greedy", "optimistic", "idw", "ppo"}
GP_METHODS = {"independent", "greedy", "optimistic", "ground"}
# (baseline, contender): positive seconds saved favor the contender.
PRIMARY = (("independent", "greedy"), ("greedy", "optimistic"))
SECONDARY = (("ppo", "greedy"), ("idw", "greedy"), ("ground", "greedy"), ("ppo", "optimistic"))


def make_scenario(grid, settings, seed, flights):
    draw = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    for attempt in range(1, 10001):
        truth = grid.wind_chol @ draw.standard_normal(grid.xy.shape)
        if np.linalg.norm(truth, axis=1).max() < settings.max_wind_fraction * settings.airspeed_mps:
            break
    else:
        raise RuntimeError("Failed to draw a field in the configured wind range.")
    air_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    ground_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    air_noise = air_rng.normal(0, settings.noise_sd_mps, (flights, *truth.shape))
    ground_noise = ground_rng.normal(0, settings.noise_sd_mps, (len(grid.stations), 2))
    return truth, air_noise, ground_noise, attempt


def vector_rmse(estimate, truth):
    return float(np.sqrt(np.sum((estimate - truth)**2, axis=1).mean()))


MAX_EDGES = 60            # declared route budget for every method (longest pilot route: 22)
RECOVERY_EXTRA_S = 100.0  # prespecified charge for a failed flight, also used by PPO training


def route_time(grid, path, costs):
    if not path:
        return None
    value = float(costs[grid.route_edges(path)].sum())
    return value if np.isfinite(value) else None


def route_check(grid, path, max_edges=MAX_EDGES):
    """Return 'arrived' only for a legal directed walk S -> G within the edge budget."""
    if not path:
        return "no_path"
    if path[0] != grid.start:
        return "bad_start"
    if any((a, b) not in grid.edge_number for a, b in zip(path, path[1:])):
        return "illegal_edge"
    if len(path) - 1 > max_edges or path[-1] != grid.goal:
        return "timeout"
    return "arrived"


def charged_time(grid, path, true_cost, togo):
    """All-field fleet accounting for a failed flight.

    Charge the true time flown along the committed route until it stops (end of the walk,
    an illegal move or an infeasible edge), then the true time-to-go from that node plus
    RECOVERY_EXTRA_S. A flight that never takes off pays the oracle time plus the extra.
    """
    flown, node = 0.0, grid.start
    for a, b in zip(path[:MAX_EDGES + 1], path[1:MAX_EDGES + 1]):
        e = grid.edge_number.get((a, b))
        if e is None or not np.isfinite(true_cost[e]):
            break
        flown, node = flown + float(true_cost[e]), b
    return flown + float(togo[node]) + RECOVERY_EXTRA_S


def plan(method, grid, settings, history, truth, policy=None):
    """Preflight decision of one method. Returns (path, status, mean, sd).

    Only the oracle reads ``truth``. Every other method sees only ``history``,
    which holds the readings revealed to that method before this takeoff.
    """
    mean = sd = None
    if method == "oracle":
        mean = truth
    elif method == "idw":
        mean = idw_predict(grid, history)
    elif method == "ppo":
        path, status = policy.propose_path(grid, history, settings)
        return path, status, None, None
    else:
        mean, sd = gp_predict(grid, history, settings)
    beta = settings.beta if method == "optimistic" else 0
    path = shortest_path(grid, planning_cost(grid, mean, sd, settings, beta))
    return path, ("planned" if path else "no_estimated_path"), mean, sd


def run_field(grid, settings, seed, flights, save_replay=False, methods=None, policy=None, truth=None):
    """Fly every method's fleet on one field. ``truth`` overrides the drawn field (tests only)."""
    drawn, air_noise, ground_noise, attempts = make_scenario(grid, settings, seed, flights)
    truth = drawn if truth is None else truth
    methods = [m for m in LABELS if m != "ppo" or policy is not None] if methods is None else list(methods)
    if "ppo" in methods and policy is None:
        raise ValueError("The PPO baseline needs a trained policy.")
    true_cost = edge_times(grid, truth, settings)
    togo = bellman_values(grid, true_cost)
    oracle_path = shortest_path(grid, true_cost)
    oracle_s = route_time(grid, oracle_path, true_cost)
    if oracle_s is None:
        raise ValueError("The bounded pilot field must have a feasible oracle path.")
    rows = []
    replay = {
        "seed": seed, "xy": grid.xy.tolist(), "start": grid.start, "goal": grid.goal,
        "truth": truth.round(4).tolist(), "oracle_path": oracle_path, "oracle_s": oracle_s,
        "frames": {key: [] for key in REPLAY if key in methods}, "spacing": settings.spacing_m,
        "prior_sd": settings.wind_sd_mps,
    } if save_replay else None

    for method in methods:
        history = Observations(len(grid.xy))
        if method == "ground":
            history.add(grid.stations, truth[grid.stations] + ground_noise)
        for index in range(flights):
            prior_n = int(history.count.sum())
            prior_sites = np.flatnonzero(history.count).tolist()
            path, status, mean, sd = plan(method, grid, settings, history, truth, policy)
            # The committed route is scored only now, on the hidden true wind.
            checked = route_check(grid, path)
            if status in ("planned", "complete"):
                status = "complete" if checked == "arrived" else checked
            elif status == "timeout" and checked == "arrived":
                raise AssertionError("A policy reported a timeout on a route that reached the goal.")
            actual_s = route_time(grid, path, true_cost) if status == "complete" else None
            if status == "complete" and actual_s is None:
                status = "infeasible_in_truth"
            predicted_s = None if mean is None or status != "complete" else route_time(
                grid, path, edge_times(grid, mean, settings))
            charged_s = actual_s if actual_s is not None else charged_time(grid, path, true_cost, togo)
            excess_s = None if actual_s is None else actual_s - oracle_s
            if excess_s is not None and excess_s < -1e-7:
                raise ArithmeticError("A realized path was faster than the same-graph oracle.")
            error = None if mean is None else vector_rmse(mean, truth)
            rows.append({
                "seed": seed, "method": method, "flight": index + 1, "status": status,
                "prior_readings": prior_n, "prior_sites": len(prior_sites),
                "predicted_s": predicted_s, "actual_s": actual_s, "oracle_s": oracle_s,
                "excess_s": excess_s, "charged_s": charged_s, "preflight_rmse_mps": error,
                "edges": max(len(path) - 1, 0), "loops": len(path) - len(set(path)),
                "path_nodes": " ".join(map(str, path)),
            })
            if save_replay and method in replay["frames"]:
                replay["frames"][method].append({
                    "path": path, "prior_sites": prior_sites, "prior_n": prior_n,
                    "mean": None if mean is None else mean.round(4).tolist(),
                    "sd": None if sd is None else sd.round(4).tolist(),
                    "predicted_s": predicted_s, "actual_s": actual_s,
                    "excess_s": excess_s, "charged_s": charged_s, "rmse": error, "status": status,
                })
            # A completed flight reveals one reading per distinct visited node, after landing.
            # Common measurement noise is indexed by field, flight and site.
            if method in SHARING and actual_s is not None:
                sites = np.unique(path)
                history.add(sites, truth[sites] + air_noise[index, sites])
    return rows, replay, attempts


def interval(delta):
    """Paired 95% percentile bootstrap over fields (10,000 draws) and a paired-t interval."""
    out = {"ci95_low_s": None, "ci95_high_s": None, "t95_low_s": None, "t95_high_s": None}
    if len(delta) >= 2:
        rng = np.random.default_rng(707)
        boot = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        out["ci95_low_s"], out["ci95_high_s"] = map(float, np.quantile(boot, [0.025, 0.975]))
        half = stats.t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
        out["t95_low_s"], out["t95_high_s"] = float(delta.mean() - half), float(delta.mean() + half)
    return out


def paired(charged, complete, baseline, contender):
    """Fleet-time saving of ``contender`` over ``baseline``, paired by field.

    The headline uses every field with recovery-charged fleet totals (identical to realized
    totals when no flight failed). The conditional estimate uses jointly complete fields only.
    """
    common = sorted(charged[baseline].keys() & charged[contender].keys())
    delta = np.array([charged[baseline][s] - charged[contender][s] for s in common])
    joint = sorted(complete[baseline] & complete[contender])
    cond = np.array([charged[baseline][s] - charged[contender][s] for s in joint])
    return {"baseline": baseline, "contender": contender, "paired_fields": len(common),
            "mean_seconds_saved_per_fleet": float(delta.mean()) if len(delta) else None,
            **interval(delta),
            "contender_wins": int((delta > 1e-9).sum()), "ties": int((np.abs(delta) <= 1e-9).sum()),
            "joint_complete_fields": len(joint),
            "joint_complete_mean_saved_s": float(cond.mean()) if len(cond) else None}


def summarize(rows, seeds, flights):
    summaries = []
    charged, complete = {}, {}
    methods = [m for m in LABELS if any(r["method"] == m for r in rows)]
    for method in methods:
        mine = [row for row in rows if row["method"] == method]
        fleet, done_fields, oracle_totals = {}, set(), {}
        for seed in seeds:
            part = [row for row in mine if row["seed"] == seed]
            if len(part) != flights:
                raise ValueError(f"{method} has {len(part)} of {flights} flights on field {seed}.")
            fleet[seed] = sum(row["charged_s"] for row in part)
            oracle_totals[seed] = sum(row["oracle_s"] for row in part)
            if all(row["status"] == "complete" for row in part):
                done_fields.add(seed)
        last = [r["preflight_rmse_mps"] for r in mine if r["flight"] == flights]
        done = [r for r in mine if r["status"] == "complete"]
        summaries.append({
            "method": method, "complete_fields": len(done_fields), "total_fields": len(seeds),
            "complete_flights": len(done), "failures": len(mine) - len(done),
            "timeouts": sum(r["status"] == "timeout" for r in mine),
            "flights_with_loops": sum(r["loops"] > 0 for r in mine),
            "mean_fleet_s": float(np.mean([fleet[s] for s in seeds])),
            "mean_fleet_excess_s": float(np.mean([fleet[s] - oracle_totals[s] for s in seeds])),
            "mean_flight_s": float(np.mean([r["actual_s"] for r in done])) if done else None,
            "mean_flight_excess_s": float(np.mean([r["excess_s"] for r in done])) if done else None,
            "mean_last_preflight_rmse_mps": None if any(v is None for v in last) else float(np.mean(last)),
        })
        charged[method], complete[method] = fleet, done_fields
    comparisons = [dict(paired(charged, complete, a, b), role=role)
                   for role, pairs in (("primary", PRIMARY), ("secondary", SECONDARY))
                   for a, b in pairs if a in charged and b in charged]
    return summaries, comparisons
