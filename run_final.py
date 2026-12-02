"""Freeze the final protocol, then run the held-out evaluation exactly as frozen.

    python run_final.py freeze            # once, before any test-seed outcome is examined
    python run_final.py run               # verifies hashes, writes outputs/final_v<version>

Analysis files and the PPO checkpoint are hash-locked. Display-only files (figure and HTML
code) may change after freezing; their hashes are recorded with each run.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import shutil

from run_pilot import ROOT, run_study, sha256
from windfleet.model import Settings

PROTOCOL = ROOT / "protocol" / "final_protocol.json"
LOCKED = ("windfleet/model.py", "windfleet/experiment.py", "windfleet/ppo.py", "run_final.py", "run_pilot.py")
TEST_SEEDS = list(range(100, 130))
CHECKPOINT = Path("models/ppo/ppo_policy.pt")


def freeze(reason):
    beta_file = json.loads((ROOT / "outputs/beta_selection/beta_selection.json").read_text(encoding="utf-8"))
    train = json.loads((ROOT / "models/ppo/training_meta.json").read_text(encoding="utf-8"))
    version = 1
    if PROTOCOL.exists():
        if not reason:
            raise SystemExit("A frozen protocol exists. Pass --supersede 'reason' to issue a new version.")
        old = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        version = old["protocol_version"] + 1
        shutil.copy(PROTOCOL, PROTOCOL.with_name(f"final_protocol_v{old['protocol_version']}.json"))
    PROTOCOL.parent.mkdir(exist_ok=True)
    settings = replace(Settings(), beta=beta_file["selected_beta"])
    protocol = {
        "protocol_version": version, "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "supersede_reason": reason,
        "label": "Held-out evaluation (fresh test fields 100-129)",
        "settings": asdict(settings), "flights": 8, "test_seeds": TEST_SEEDS, "replay_seed": TEST_SEEDS[0],
        "replay_rule": "first test seed, declared before evaluation",
        "seed_ranges": {"development": [0, 7], "test": [100, 129], "ppo_validation": [500, 531],
                        "ppo_training": train["train_seeds"]},
        "beta_selection": {"rule": beta_file["rule"], "grid": beta_file["betas"], "selected": beta_file["selected_beta"],
                           "dev_seeds": beta_file["dev_seeds"]},
        "methods": ["independent", "greedy", "optimistic", "agnostic", "ground", "idw", "ppo", "oracle"],
        "primary_endpoint": "total realized fleet time over 8 flights, all test fields",
        "comparisons": {"primary": [["independent", "greedy"], ["greedy", "optimistic"]],
                        "secondary": [["ppo", "greedy"], ["idw", "greedy"], ["ground", "greedy"], ["ppo", "optimistic"]]},
        "interval": "paired 95% percentile bootstrap over fields (10,000 draws, rng 707); paired-t sensitivity",
        "failure_rule": "a failed flight is charged flown time + true time-to-go + 100 s; completion reported; "
                        "joint-completion conditional difference reported alongside",
        "ppo": {"checkpoint": CHECKPOINT.as_posix(), "sha256": sha256(ROOT / CHECKPOINT),
                "evaluation_action": "argmax over masked logits", "selected": train["selected_checkpoint"],
                "budget": {k: train[k] for k in ("iterations", "envs_per_iteration", "transitions", "wall_seconds")}},
        "locked_sha256": {name: sha256(ROOT / name) for name in LOCKED},
    }
    PROTOCOL.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Froze protocol v{version} at {PROTOCOL}")


def run(out):
    from windfleet.ppo import PPOPolicy
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    changed = [n for n, h in protocol["locked_sha256"].items() if sha256(ROOT / n) != h]
    if sha256(ROOT / protocol["ppo"]["checkpoint"]) != protocol["ppo"]["sha256"]:
        changed.append(protocol["ppo"]["checkpoint"])
    if changed:
        raise SystemExit(f"Locked files changed since freezing: {changed}. Re-freeze with --supersede.")
    out = out or ROOT / "outputs" / f"final_v{protocol['protocol_version']}"
    settings = Settings(**protocol["settings"])
    policy = PPOPolicy.load(ROOT / protocol["ppo"]["checkpoint"])
    run_study(out, protocol["test_seeds"], protocol["flights"], settings, protocol["label"], policy,
              extra={"frozen_protocol": protocol})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--supersede", default="", help="Reason for issuing a new protocol version.")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path)
    args = parser.parse_args()
    freeze(args.supersede) if args.command == "freeze" else run(args.out)


if __name__ == "__main__":
    main()
