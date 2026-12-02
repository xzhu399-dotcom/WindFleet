"""Train the model-free PPO baseline on wind fields disjoint from development and test seeds.

Training fields: seeds 1000, 1001, ... (one fresh field per environment per iteration).
Checkpoint selection: validation fields 500-531 with deterministic actions and the exact
evaluation code path (``run_field``). Development (0-7) and test (100-129) fields are
never touched here.
"""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from windfleet.experiment import make_scenario, run_field, summarize
from windfleet.model import Grid, Observations, Settings
from windfleet.ppo import FleetBatch, PolicyNet, PPOPolicy, gae, obs_size, save_policy, MAX_STEPS

TRAIN_SEED_START = 1000
RESERVED = set(range(0, 8)) | set(range(100, 130)) | set(range(500, 532))


def validate(net, grid, settings, seeds, flights):
    policy = PPOPolicy(net)
    rows = []
    for seed in seeds:
        rows += run_field(grid, settings, seed, flights, methods=("ppo",), policy=policy)[0]
    net.train()
    summary = summarize(rows, seeds, flights)[0][0]
    return summary, rows


def update(net, opt, data, epochs, minibatch, clip, ent_coef, vf_coef):
    n = len(data["act"])
    stats = []
    for _ in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, minibatch):
            i = order[start:start + minibatch]
            logits, value = net(data["obs"][i], data["mask"][i])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(data["act"][i])
            ratio = torch.exp(logp - data["logp"][i])
            adv = data["adv"][i]
            pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            vf = 0.5 * (value - data["ret"][i]).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kl = (data["logp"][i] - logp).mean().item()
            stats.append((pg.item(), vf.item(), ent.item(), kl))
    return np.mean(stats, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--envs", type=int, default=32, help="Training fields (fleets) per iteration.")
    parser.add_argument("--flights", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--val-seeds", type=int, nargs="+", default=list(range(500, 532)))
    parser.add_argument("--torch-seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=Path("models/ppo"))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing ppo_policy.pt in --out.")
    args = parser.parse_args()
    last_train_seed = TRAIN_SEED_START + args.iterations * args.envs - 1
    if set(args.val_seeds) & (set(range(0, 8)) | set(range(100, 130))):
        parser.error("Validation seeds must not overlap development or test seeds.")
    if (args.out / "ppo_policy.pt").exists() and not args.overwrite:
        parser.error(f"{args.out / 'ppo_policy.pt'} exists (it may be the frozen checkpoint). "
                     "Use a new --out, e.g. models/ppo_retrain, or pass --overwrite.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.torch_seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    settings = Settings()
    grid = Grid(settings)
    net = PolicyNet(obs_size(grid))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    log, checkpoints, best = [], [], None
    began = time.time()
    seed = TRAIN_SEED_START
    transitions = 0
    with threadpool_limits(limits=1):
        for it in range(1, args.iterations + 1):
            frac = 1 - (it - 1) / args.iterations
            for group in opt.param_groups:
                group["lr"] = args.lr * frac
            seeds = list(range(seed, seed + args.envs))
            seed += args.envs
            batch = FleetBatch(grid, settings, seeds, args.flights, make_scenario, Observations)
            parts, done_times, completions = [], [], 0
            for flight in range(args.flights):
                buf, paths, status = batch.rollout_flight(net, flight)
                adv, ret = gae(buf)
                parts.append((buf, adv, ret))
                for b, (p, s) in enumerate(zip(paths, status)):
                    if s == "complete":
                        completions += 1
                        done_times.append(float(batch.cost[b][grid.route_edges(p)].sum()))
            data = {
                "obs": torch.from_numpy(np.concatenate([np.stack(b["obs"]) for b, _, _ in parts])),
                "mask": torch.from_numpy(np.concatenate([np.stack(b["mask"]) for b, _, _ in parts])),
                "act": torch.from_numpy(np.concatenate([np.asarray(b["act"]) for b, _, _ in parts])).long(),
                "logp": torch.tensor(np.concatenate([b["logp"] for b, _, _ in parts]), dtype=torch.float32),
                "adv": torch.tensor(np.concatenate([a for _, a, _ in parts]), dtype=torch.float32),
                "ret": torch.tensor(np.concatenate([r for _, _, r in parts]), dtype=torch.float32),
            }
            data["adv"] = (data["adv"] - data["adv"].mean()) / (data["adv"].std() + 1e-8)
            transitions += len(data["act"])
            pg, vf, ent, kl = update(net, opt, data, epochs=4, minibatch=1024, clip=0.2,
                                     ent_coef=0.01 * frac, vf_coef=0.5)
            entry = {"iteration": it, "transitions": transitions, "train_completion": completions / (args.envs * args.flights),
                     "train_mean_flight_s": float(np.mean(done_times)) if done_times else None,
                     "policy_loss": pg, "value_loss": vf, "entropy": ent, "approx_kl": kl,
                     "wall_s": time.time() - began}
            log.append(entry)
            print(f"it {it:4d}  done {entry['train_completion']:.2f}  flight {entry['train_mean_flight_s']}  ent {ent:.3f}  kl {kl:.4f}", flush=True)
            if it % args.eval_every == 0 or it == args.iterations:
                summary, _ = validate(net, grid, settings, args.val_seeds, args.flights)
                ckpt = args.out / f"ckpt_{it:04d}.pt"
                save_policy(net, ckpt, {"iteration": it})
                record = {"iteration": it, "checkpoint": ckpt.name, **{k: summary[k] for k in (
                    "complete_fields", "failures", "timeouts", "flights_with_loops", "mean_fleet_s", "mean_flight_s")}}
                checkpoints.append(record)
                key = record["mean_fleet_s"]  # recovery-charged, all validation fields
                if best is None or key < best[0]:
                    best = (key, record)
                print("  validation", record, flush=True)
    chosen = best[1]
    meta = {
        "selected_checkpoint": chosen, "selection_rule": "lowest mean recovery-charged fleet time over all validation fields (same accounting as the evaluation)",
        "train_seeds": [TRAIN_SEED_START, last_train_seed], "validation_seeds": args.val_seeds,
        "iterations": args.iterations, "envs_per_iteration": args.envs, "flights": args.flights,
        "transitions": transitions, "wall_seconds": time.time() - began, "max_steps": MAX_STEPS,
        "hyperparameters": {"lr": args.lr, "lr_schedule": "linear to 0", "epochs": 4, "minibatch": 1024, "clip": 0.2,
                            "gamma": 1.0, "gae_lambda": 0.95, "entropy": "0.01 linear to 0", "value_coef": 0.5,
                            "hidden": [256, 256], "torch_seed": args.torch_seed},
        "settings": asdict(settings), "checkpoints": checkpoints,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    best_net = PPOPolicy.load(args.out / chosen["checkpoint"]).net
    save_policy(best_net, args.out / "ppo_policy.pt", meta)
    (args.out / "training_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    with (args.out / "training_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    assert not set(range(TRAIN_SEED_START, last_train_seed + 1)) & RESERVED
    print("selected", chosen)


if __name__ == "__main__":
    main()
