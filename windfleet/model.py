"""Flight physics, the geographic graph, and estimators used by the pilot."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Settings:
    cols: int = 17
    rows: int = 11
    spacing_m: float = 80.0
    airspeed_mps: float = 12.0
    lengthscale_m: float = 220.0
    wind_sd_mps: float = 3.4
    noise_sd_mps: float = 0.6
    max_wind_fraction: float = 0.90
    edge_samples: int = 5
    beta: float = 1.0


class Grid:
    """Centers of a staggered hexagonal tiling. Both directions of every edge exist."""

    def __init__(self, s):
        self.xy = s.spacing_m * np.array([
            (col + 0.5 * (row % 2), row * np.sqrt(3) / 2)
            for row in range(s.rows) for col in range(s.cols)
        ])
        self.distance = cdist(self.xy, self.xy)
        self.src, self.dst = np.where(np.isclose(self.distance, s.spacing_m))
        delta = self.xy[self.dst] - self.xy[self.src]
        self.length = np.full(len(delta), s.spacing_m)
        self.direction = delta / np.linalg.norm(delta, axis=1, keepdims=True)
        self.neighbors = [[] for _ in self.xy]
        self.edge_number = {}
        for e, (a, b) in enumerate(zip(self.src, self.dst)):
            self.neighbors[a].append((int(b), e))
            self.edge_number[int(a), int(b)] = e
        self.start = s.cols * (s.rows // 4)
        self.goal = s.cols * (s.rows - 1 - s.rows // 4) + s.cols - 1
        self.stations = np.array([
            row * s.cols + col
            for row in (1, s.rows - 2) for col in (s.cols // 4, 3 * s.cols // 4)
        ])
        self.kernel = s.wind_sd_mps**2 * np.exp(-0.5 * (self.distance / s.lengthscale_m)**2)
        self.wind_chol = np.linalg.cholesky(self.kernel + 1e-8 * np.eye(len(self.xy)))
        # Six fixed heading actions (0, 60, ..., 300 degrees from east). -1 marks a move
        # that leaves the finite grid, i.e. a physically nonexistent edge.
        heading = np.round(np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) / 60).astype(int) % 6
        self.action_next = np.full((len(self.xy), 6), -1, dtype=int)
        self.action_edge = np.full((len(self.xy), 6), -1, dtype=int)
        self.action_next[self.src, heading] = self.dst
        self.action_edge[self.src, heading] = np.arange(len(self.src))
        self.reverse_neighbors = [[] for _ in self.xy]
        for e, (a, b) in enumerate(zip(self.src, self.dst)):
            self.reverse_neighbors[b].append((int(a), e))

    def route_edges(self, path):
        return [self.edge_number[a, b] for a, b in zip(path, path[1:])]


def ground_speed(wind, direction, airspeed):
    """Ground speed for an exact track. Zero marks infeasibility."""
    along = np.sum(wind * direction, axis=-1)
    cross = wind - along[..., None] * direction
    remaining = airspeed**2 - np.sum(cross**2, axis=-1)
    speed = along + np.sqrt(np.maximum(remaining, 0))
    # Tolerance handles floating point at exactly the crosswind limit.
    possible = (remaining >= -1e-12 * airspeed**2) & (speed > 1e-12)
    return np.where(possible, speed, 0.0)


def edge_times(grid, wind, settings):
    """Trapezoidal quadrature of reciprocal speed, including both endpoints."""
    fractions = np.linspace(0, 1, settings.edge_samples)[None, :, None]
    local = (1 - fractions) * wind[grid.src, None, :] + fractions * wind[grid.dst, None, :]
    speed = ground_speed(local, grid.direction[:, None, :], settings.airspeed_mps)
    feasible = np.all(speed > 0, axis=1)
    cost = np.full(len(speed), np.inf)
    inverse = 1.0 / speed[feasible]
    integral = (0.5 * (inverse[:, 0] + inverse[:, -1]) + inverse[:, 1:-1].sum(axis=1))
    cost[feasible] = grid.length[feasible] * integral / (settings.edge_samples - 1)
    return cost


def shortest_path(grid, cost):
    """Dijkstra's label-setting solution of the positive-cost Bellman equation."""
    if np.any(cost < 0) or np.any(np.isnan(cost)):
        raise ValueError("Edge costs must be nonnegative or infinite.")
    dist = np.full(len(grid.xy), np.inf)
    prev = np.full(len(grid.xy), -1, dtype=int)
    dist[grid.start] = 0
    queue = [(0.0, grid.start)]
    while queue:
        value, a = heappop(queue)
        if value > dist[a] + 1e-10:
            continue
        if a == grid.goal:
            path = [a]
            while path[-1] != grid.start:
                path.append(int(prev[path[-1]]))
            return path[::-1]
        for b, e in grid.neighbors[a]:
            new = value + cost[e]
            if new < dist[b] - 1e-10:
                dist[b], prev[b] = new, a
                heappush(queue, (new, b))
    return []


def bellman_values(grid, cost):
    """Cost-to-go V(i) = min_j [c_ij + V(j)], V(goal) = 0, on the directed graph.

    Solved by Dijkstra on reversed edges, which is exact for nonnegative costs.
    Unreachable nodes keep V = inf. Used to verify the forward planner and to
    score PPO timeouts during training.
    """
    if np.any(cost < 0) or np.any(np.isnan(cost)):
        raise ValueError("Edge costs must be nonnegative or infinite.")
    value = np.full(len(grid.xy), np.inf)
    value[grid.goal] = 0.0
    queue = [(0.0, grid.goal)]
    while queue:
        v, b = heappop(queue)
        if v > value[b] + 1e-10:
            continue
        for a, e in grid.reverse_neighbors[b]:
            new = v + cost[e]
            if new < value[a] - 1e-10:
                value[a] = new
                heappush(queue, (new, a))
    return value


class Observations:
    """Sufficient statistics for repeated independent readings at each node."""

    def __init__(self, n):
        self.count = np.zeros(n, dtype=int)
        self.total = np.zeros((n, 2))

    def add(self, sites, wind_readings):
        np.add.at(self.count, sites, 1)
        np.add.at(self.total, sites, wind_readings)


def gp_predict(grid, obs, settings):
    sites = np.flatnonzero(obs.count)
    if not len(sites):
        return np.zeros_like(grid.xy), np.full(len(grid.xy), settings.wind_sd_mps)
    mean_reading = obs.total[sites] / obs.count[sites, None]
    k = grid.kernel[np.ix_(sites, sites)].copy()
    k.flat[:: len(sites) + 1] += settings.noise_sd_mps**2 / obs.count[sites] + 1e-8
    factor = cho_factor(k, lower=True, check_finite=False)
    cross_cov = grid.kernel[:, sites]
    mu = cross_cov @ cho_solve(factor, mean_reading, check_finite=False)
    projected = solve_triangular(factor[0], cross_cov.T, lower=True, check_finite=False)
    sd = np.sqrt(np.maximum(settings.wind_sd_mps**2 - (projected**2).sum(axis=0), 0))
    return mu, sd


def idw_predict(grid, obs):
    sites = np.flatnonzero(obs.count)
    if not len(sites):
        return np.zeros_like(grid.xy)
    measured = obs.total[sites] / obs.count[sites, None]
    inverse_sq = 1.0 / np.maximum(grid.distance[:, sites], 1e-8)**2
    estimate = (inverse_sq / inverse_sq.sum(axis=1, keepdims=True)) @ measured
    estimate[sites] = measured
    return estimate


def planning_cost(grid, mean, sd, settings, beta=0.0):
    expected = edge_times(grid, mean, settings)
    if beta == 0:
        return expected
    # Latent SD of either wind component; L * SD / Va^2 has units of seconds.
    edge_sd = 0.5 * (sd[grid.src] + sd[grid.dst])
    bonus_s = beta * grid.length * edge_sd / settings.airspeed_mps**2
    floor_s = 0.1 * grid.length / settings.airspeed_mps
    return np.maximum(floor_s, expected - bonus_s)
