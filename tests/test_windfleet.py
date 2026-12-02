import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import bellman_ford
from threadpoolctl import threadpool_limits

from windfleet.experiment import make_scenario, route_time, run_field, summarize
from windfleet.model import (
    Grid, Observations, Settings, edge_times, gp_predict, ground_speed, idw_predict,
    planning_cost, shortest_path,
)
# Additional acceptance checks (Codex design review, truth invariance, PPO) live in test_integrity.py.


class WindFleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(threadpool_limits(limits=1).restore_original_limits)
        cls.settings = Settings()
        cls.grid = Grid(cls.settings)
        cls.rows, cls.replay, _ = run_field(cls.grid, cls.settings, 0, 4, True)

    def test_crab_angle_and_feasibility(self):
        wind = np.array([[0., 0.], [2., 0.], [-2., 0.], [0., 6.], [0., 11.],
                         [-10., 0.], [3., 10.], [-3., 10.]])
        np.testing.assert_allclose(ground_speed(wind, np.array([1., 0.]), 10.),
                                   [10., 12., 8., 8., 0., 0., 3., 0.])

    def test_edge_time_and_reverse(self):
        g, s = self.grid, self.settings
        east = g.edge_number[0, 1]
        west = g.edge_number[1, 0]
        wind = np.zeros_like(g.xy)
        np.testing.assert_allclose(edge_times(g, wind, s), s.spacing_m / s.airspeed_mps)
        wind[:, 0] = 4
        calc = edge_times(g, wind, s)
        np.testing.assert_allclose(calc[[east, west]], [s.spacing_m / 16, s.spacing_m / 8])
        wind[1] = [0, 20]
        self.assertTrue(np.isinf(edge_times(g, wind, s)[east]))

    def test_trapezoid_with_spatially_varying_tailwind(self):
        g, s = self.grid, self.settings
        wind = np.zeros_like(g.xy)
        wind[1] = [3, 0]
        # Integral of 1 / (Va + 3*l/L), evaluated analytically.
        exact = s.spacing_m / 3.0 * np.log(15.0 / 12.0)
        self.assertAlmostEqual(edge_times(g, wind, s)[g.edge_number[0, 1]], exact, delta=.005)

    def test_gp_repeat_readings_and_idw_at_sample(self):
        g, s = self.grid, self.settings
        obs = Observations(len(g.xy))
        obs.add([0], [[2, 4]])
        _, first_sigma = gp_predict(g, obs, s)
        obs.add([0], [[4, 2]])
        mean, second_sigma = gp_predict(g, obs, s)
        shrink = s.wind_sd_mps**2 / (s.wind_sd_mps**2 + s.noise_sd_mps**2 / 2)
        np.testing.assert_allclose(mean[0], np.array([3., 3.]) * shrink)
        self.assertLess(second_sigma[0], first_sigma[0])
        self.assertGreater(second_sigma[-1], second_sigma[0])
        np.testing.assert_allclose(idw_predict(g, obs)[0], [3, 3])

    def test_dijkstra_matches_bellman_ford_oracle(self):
        g, s = self.grid, self.settings
        truth = make_scenario(g, s, 0, 2)[0]
        cost = edge_times(g, truth, s)
        graph = csr_matrix((cost, (g.src, g.dst)), shape=(len(g.xy), len(g.xy)))
        exact = bellman_ford(graph, directed=True, indices=g.start)[g.goal]
        path = shortest_path(g, cost)
        self.assertAlmostEqual(route_time(g, path, cost), exact)
        self.assertEqual(shortest_path(g, np.full(len(cost), np.inf)), [])

    def test_first_sortie_and_history_boundary(self):
        by_method = {k: [r for r in self.rows if r["method"] == k]
                     for k in ("independent", "greedy", "optimistic", "agnostic", "ground")}
        shared = by_method["greedy"]
        initial = shared[0]
        self.assertEqual(initial["prior_readings"], 0)
        self.assertEqual(initial["path_nodes"], by_method["optimistic"][0]["path_nodes"])
        self.assertEqual(initial["path_nodes"], by_method["independent"][0]["path_nodes"])
        self.assertEqual(shared[1]["prior_readings"], len(initial["path_nodes"].split()))
        self.assertEqual(set(self.replay["frames"]["greedy"][1]["prior_sites"]),
                         set(map(int, initial["path_nodes"].split())))
        for r, a in zip(by_method["independent"], by_method["agnostic"]):
            self.assertEqual(r["prior_readings"], 0)
            self.assertEqual(r["path_nodes"], a["path_nodes"])
        self.assertTrue(all(r["prior_readings"] == 4 for r in by_method["ground"]))
        self.assertTrue(all(r["excess_s"] >= -1e-7 for r in self.rows))

    def test_optimism_floor_beta_zero_and_blocked_edges(self):
        g, s = self.grid, self.settings
        mean, sd = gp_predict(g, Observations(len(g.xy)), s)
        costs = edge_times(g, mean, s)
        np.testing.assert_allclose(planning_cost(g, mean, sd, s, beta=0), costs)
        self.assertGreater(planning_cost(g, mean, sd, s, beta=10000).min(), 0)
        mean[1] = [0, 20]
        self.assertTrue(np.isinf(planning_cost(g, mean, sd, s, beta=10000)[g.edge_number[0, 1]]))
        rows = run_field(g, Settings(beta=0), 0, 4)[0]
        paths = lambda key: [r["path_nodes"] for r in rows if r["method"] == key]
        self.assertEqual(paths("optimistic"), paths("greedy"))

    def test_seed_replay_and_paired_unit(self):
        rows, _, _ = run_field(self.grid, self.settings, 0, 4)
        self.assertEqual(rows, self.rows)
        other = run_field(self.grid, self.settings, 1, 4)[0]
        _, paired = summarize(rows + other, [0, 1], 4)
        primary = [p for p in paired if p["role"] == "primary"]
        self.assertEqual([(p["baseline"], p["contender"]) for p in primary],
                         [("independent", "greedy"), ("greedy", "optimistic")])
        self.assertTrue(all(p["paired_fields"] == 2 for p in paired))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
