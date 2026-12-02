"""Acceptance checks from the Codex design review and the start prompt."""

from pathlib import Path
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from windfleet.experiment import (
    LABELS, MAX_EDGES, RECOVERY_EXTRA_S, SHARING, make_scenario, run_field, summarize,
)
from windfleet.model import Grid, Settings, bellman_values, edge_times, shortest_path
from windfleet.ppo import PolicyNet, PPOPolicy, obs_size

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "ppo" / "ppo_policy.pt"


class ScriptedPolicy:
    """Test double with the PPO interface; returns a fixed walk and a claimed status."""

    def __init__(self, walk, claim):
        self.walk, self.claim = walk, claim

    def propose_path(self, grid, history, settings):
        return list(self.walk), self.claim


def random_policy():
    torch.manual_seed(0)
    return PPOPolicy(PolicyNet(obs_size(Grid(Settings()))))


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(limits=1).restore_original_limits)
        cls.s = Settings()
        cls.g = Grid(cls.s)

    def _policies(self):
        yield "random-init", random_policy()
        if CHECKPOINT.exists():
            yield "trained", PPOPolicy.load(CHECKPOINT)

    def test_bellman_cost_to_go_matches_forward_planner(self):
        g, s = self.g, self.s
        cost = edge_times(g, make_scenario(g, s, 3, 1)[0], s)
        value = bellman_values(g, cost)
        residual = [min(cost[e] + value[b] for b, e in g.neighbors[a]) - value[a]
                    for a in range(len(g.xy)) if a != g.goal]
        self.assertLess(np.max(np.abs(residual)), 1e-9)
        self.assertAlmostEqual(value[g.start], cost[g.route_edges(shortest_path(g, cost))].sum())

    def test_walk_that_misses_goal_is_not_credited(self):
        g, s = self.g, self.s
        neighbor = g.neighbors[g.start][0][0]
        walk = [g.start, neighbor] * 20 + [g.start]        # 40 legal edges, ends at S
        rows = run_field(g, s, 0, 2, methods=("ppo",), policy=ScriptedPolicy(walk, "complete"))[0]
        self.assertEqual([r["status"] for r in rows], ["timeout", "timeout"])
        self.assertTrue(all(r["actual_s"] is None for r in rows))
        self.assertEqual(rows[1]["prior_readings"], 0)     # failed flights reveal nothing
        cost = edge_times(g, make_scenario(g, s, 0, 2)[0], s)
        flown = cost[g.route_edges(walk)].sum()
        oracle = bellman_values(g, cost)[g.start]
        self.assertAlmostEqual(rows[0]["charged_s"], flown + oracle + RECOVERY_EXTRA_S)
        too_long = [g.start, neighbor] * 40 + shortest_path(g, cost)
        rows = run_field(g, s, 0, 1, methods=("ppo",), policy=ScriptedPolicy(too_long, "complete"))[0]
        self.assertEqual(rows[0]["status"], "timeout")
        rows = run_field(g, s, 0, 1, methods=("ppo",), policy=ScriptedPolicy([g.start, g.goal], "complete"))[0]
        self.assertEqual(rows[0]["status"], "illegal_edge")

    def test_revisit_gives_one_reading_per_node_per_flight(self):
        g, s = self.g, self.s
        neighbor = g.neighbors[g.start][0][0]
        walk = [g.start, neighbor] + shortest_path(g, np.ones(len(g.src)))   # S -> n -> S -> ... -> G
        rows = run_field(g, s, 0, 3, methods=("ppo",), policy=ScriptedPolicy(walk, "complete"))[0]
        self.assertEqual(rows[0]["status"], "complete")
        self.assertEqual(rows[0]["loops"], 1)
        self.assertEqual(rows[1]["prior_readings"], len(set(walk)))
        self.assertEqual(rows[2]["prior_readings"], 2 * len(set(walk)))

    def test_failure_accounting_uses_all_fields(self):
        def fleet(method, seed, t):
            return [{"method": method, "seed": seed, "flight": 1, "status": "complete" if t else "timeout",
                     "actual_s": t, "oracle_s": 50.0, "charged_s": t or 999.0,
                     "excess_s": None if t is None else t - 50, "loops": 0, "preflight_rmse_mps": None}]
        rows = fleet("greedy", 0, 100.0) + fleet("greedy", 1, 500.0) + fleet("ppo", 0, 99.0) + fleet("ppo", 1, None)
        summary, comps = summarize(rows, [0, 1], 1)
        by = {r["method"]: r for r in summary}
        self.assertEqual(by["ppo"]["complete_fields"], 1)
        self.assertAlmostEqual(by["greedy"]["mean_fleet_s"], 300.0)
        self.assertAlmostEqual(by["ppo"]["mean_fleet_s"], (99.0 + 999.0) / 2)
        c = [c for c in comps if (c["baseline"], c["contender"]) == ("ppo", "greedy")][0]
        self.assertEqual((c["paired_fields"], c["joint_complete_fields"]), (2, 1))
        self.assertAlmostEqual(c["mean_seconds_saved_per_fleet"], ((99 - 100) + (999 - 500)) / 2)
        self.assertAlmostEqual(c["joint_complete_mean_saved_s"], -1.0)
        self.assertIsNone(by["ppo"]["mean_last_preflight_rmse_mps"])

    def test_unrevealed_truth_cannot_change_non_oracle_plans(self):
        g, s, flights = self.g, self.s, 3
        truth = make_scenario(g, s, 0, flights)[0]
        for name, policy in self._policies():
            base = run_field(g, s, 0, flights, policy=policy)[0]
            for method in (m for m in LABELS if m != "oracle"):
                with self.subTest(policy=name, method=method):
                    mine = [r for r in base if r["method"] == method]
                    revealed = set(g.stations.tolist()) if method == "ground" else set()
                    if method in SHARING:
                        for r in mine[:-1]:
                            if r["status"] == "complete":
                                revealed |= set(map(int, r["path_nodes"].split()))
                    hidden = np.array(sorted(set(range(len(g.xy))) - revealed))
                    changed = truth.copy()
                    changed[hidden] = -changed[hidden]              # reverse every unrevealed vector
                    rerun = run_field(g, s, 0, flights, methods=(method,), policy=policy, truth=changed)[0]
                    self.assertEqual([r["path_nodes"] for r in rerun], [r["path_nodes"] for r in mine])
                    self.assertEqual([r["prior_readings"] for r in rerun], [r["prior_readings"] for r in mine])
        # The perturbation is material: the oracle, which may read truth, does change.
        before = [r for r in base if r["method"] == "oracle"][0]["path_nodes"]
        after = run_field(g, s, 0, 1, methods=("oracle",), truth=-truth)[0][0]["path_nodes"]
        self.assertNotEqual(before, after)

    def test_ppo_masks_moves_and_exports_timeouts_and_na(self):
        g, s = self.g, self.s
        for name, policy in self._policies():
            with self.subTest(policy=name):
                rows, replay, _ = run_field(g, s, 1, 3, True, methods=("greedy", "ppo"), policy=policy)
                for r in (r for r in rows if r["method"] == "ppo"):
                    path = list(map(int, r["path_nodes"].split()))
                    self.assertTrue(all((a, b) in g.edge_number for a, b in zip(path, path[1:])))
                    self.assertLessEqual(r["edges"], MAX_EDGES)
                    self.assertIsNone(r["preflight_rmse_mps"])
                    self.assertIsNone(r["predicted_s"])
                    self.assertIn(r["status"], ("complete", "timeout"))
                ppo = [x for x in summarize(rows, [1], 3)[0] if x["method"] == "ppo"][0]
                self.assertIsNone(ppo["mean_last_preflight_rmse_mps"])
                self.assertEqual(len(replay["frames"]["ppo"]), 3)
        timeouts = run_field(g, s, 1, 1, methods=("ppo",), policy=random_policy())[0]
        self.assertEqual(timeouts[0]["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
