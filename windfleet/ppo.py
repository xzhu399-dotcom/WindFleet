"""Model-free PPO baseline (proposal baseline 4).

Interface. Before takeoff the policy receives a *frozen* observation: its own fleet's
raw readings (mean reading and a sampled flag per node; no GP), the current node, and
the goal. It then proposes the entire route with six heading actions; moves that leave
the grid are masked. The route is committed before any of its costs are revealed.
Revisits are allowed and counted as loops; a route that has not reached the goal after
``MAX_STEPS`` edges is a timeout. Training rewards are the true elapsed edge times;
evaluation reveals the realized time only after the full path is committed.
"""

import numpy as np
import torch
from torch import nn

from .experiment import MAX_EDGES as MAX_STEPS, RECOVERY_EXTRA_S as TIMEOUT_EXTRA_S
from .model import bellman_values, edge_times

REWARD_SCALE = 10.0       # reward = -seconds / REWARD_SCALE


def static_features(grid, history, settings):
    """Per-node raw-reading features shared by every step of one flight."""
    seen = history.count > 0
    mean = np.zeros((len(grid.xy), 2))
    mean[seen] = history.total[seen] / history.count[seen, None]
    return np.concatenate([mean[:, 0] / settings.wind_sd_mps, mean[:, 1] / settings.wind_sd_mps,
                           seen.astype(float)]).astype(np.float32)


def step_features(grid, node):
    n = len(grid.xy)
    extent = np.ptp(grid.xy, axis=0)
    out = np.zeros(2 * n + 2, dtype=np.float32)
    out[node] = 1.0
    out[n + grid.goal] = 1.0
    out[2 * n:] = (grid.xy[grid.goal] - grid.xy[node]) / extent
    return out


def obs_size(grid):
    return 5 * len(grid.xy) + 2


class PolicyNet(nn.Module):
    def __init__(self, inputs, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, 6)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, x, mask):
        h = self.trunk(x)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


class PPOPolicy:
    """Deterministic (argmax) evaluation wrapper around a trained network."""

    def __init__(self, net, meta=None):
        self.net = net.eval()
        self.meta = meta or {}

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        net = PolicyNet(blob["inputs"], blob["hidden"])
        net.load_state_dict(blob["state_dict"])
        return cls(net, blob.get("meta"))

    @torch.no_grad()
    def propose_path(self, grid, history, settings):
        static = static_features(grid, history, settings)
        node, path = grid.start, [grid.start]
        for _ in range(MAX_STEPS):
            x = torch.from_numpy(np.concatenate([static, step_features(grid, node)]))[None]
            mask = torch.from_numpy(grid.action_next[node] >= 0)[None]
            logits, _ = self.net(x, mask)
            node = int(grid.action_next[node, int(logits.argmax())])
            path.append(node)
            if node == grid.goal:
                return path, "complete"
        return path, "timeout"


def save_policy(net, path, meta):
    torch.save({"state_dict": net.state_dict(), "inputs": net.trunk[0].in_features,
                "hidden": net.trunk[0].out_features, "meta": meta}, path)


class FleetBatch:
    """B training fields flown as sequential fleets; each flight is one episode."""

    def __init__(self, grid, settings, seeds, flights, make_scenario, observations_cls):
        self.grid, self.settings, self.flights = grid, settings, flights
        self.truth, self.noise, self.cost, self.togo, self.history = [], [], [], [], []
        for seed in seeds:
            truth, air_noise, _, _ = make_scenario(grid, settings, seed, flights)
            cost = edge_times(grid, truth, settings)
            self.truth.append(truth)
            self.noise.append(air_noise)
            self.cost.append(cost)
            self.togo.append(bellman_values(grid, cost))
            self.history.append(observations_cls(len(grid.xy)))

    def rollout_flight(self, net, flight):
        """Sample one flight for every field. Returns transitions and per-field routes."""
        g, B = self.grid, len(self.truth)
        static = np.stack([static_features(g, h, self.settings) for h in self.history])
        node = np.full(B, g.start)
        alive = np.ones(B, dtype=bool)
        paths = [[g.start] for _ in range(B)]
        status = ["timeout"] * B
        buf = {k: [] for k in ("obs", "mask", "act", "logp", "val", "rew", "done", "env")}
        for step in range(MAX_STEPS):
            ids = np.flatnonzero(alive)
            if not len(ids):
                break
            obs = np.stack([np.concatenate([static[b], step_features(g, node[b])]) for b in ids])
            mask = g.action_next[node[ids]] >= 0
            with torch.no_grad():
                logits, value = net(torch.from_numpy(obs), torch.from_numpy(mask))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)
            act = act.numpy()
            for j, b in enumerate(ids):
                e = g.action_edge[node[b], act[j]]
                nxt = g.action_next[node[b], act[j]]
                reward = -self.cost[b][e] / REWARD_SCALE
                paths[b].append(int(nxt))
                node[b] = nxt
                done = nxt == g.goal
                if done:
                    status[b] = "complete"
                elif step == MAX_STEPS - 1:
                    reward -= (self.togo[b][nxt] + TIMEOUT_EXTRA_S) / REWARD_SCALE
                    done = True
                if done:
                    alive[b] = False
                for key, val in (("obs", obs[j]), ("mask", mask[j]), ("act", act[j]), ("logp", float(logp[j])),
                                 ("val", float(value[j])), ("rew", reward), ("done", done), ("env", b)):
                    buf[key].append(val)
        # Reveal this flight's readings to its own fleet only after the route was flown.
        for b in range(B):
            if status[b] == "complete":
                sites = np.unique(paths[b])
                self.history[b].add(sites, self.truth[b][sites] + self.noise[b][flight, sites])
        return buf, paths, status


def gae(buf, gamma=1.0, lam=0.95):
    """Advantages per environment trajectory; episodes always terminate within a flight."""
    rew, val, done, env = (np.asarray(buf[k], dtype=float) for k in ("rew", "val", "done", "env"))
    adv = np.zeros_like(rew)
    for b in np.unique(env):
        idx = np.flatnonzero(env == b)
        running = 0.0
        for t in reversed(range(len(idx))):
            i = idx[t]
            next_val = 0.0 if done[i] else val[idx[t + 1]]
            delta = rew[i] + gamma * next_val - val[i]
            running = delta + gamma * lam * (0.0 if done[i] else running)
            adv[i] = running
    return adv, adv + val
