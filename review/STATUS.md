# Team handoff · AE 8803 wind-aware fleet planning

Owner of integration: Xingyu (planning/optimization), with Claude Code implementing and Codex CLI reviewing.
Deadline: in-class demo December 7, 2026. Keep this file short enough for another agent to resume.

## 2026-11-30 · Inventory at session start

**Found in `D:\WindFleet`:** `inputs/proposal.tex` (no bibliography files), starter reference code in `windfleet/`, the pilot runner, 8 tests, the cached development pilot in `outputs/pilot`, the video script, and `DEMO_5_MIN.md`.
**Not found:** grading rubric or demo instructions, a team git repository or branches, teammate modules (`inputs/team_code/` does not exist), `references*.bib`, and a pre-existing PPO implementation. The folder is not a git repository.
**Provenance:** every module present comes from the supplied starter. Role mapping follows the proposal. Arnold → simulator (`model.py`: `Grid`, `ground_speed`, `edge_times`; `experiment.make_scenario`). William → GP (`model.gp_predict`, `Observations`). Xingyu → planner (`model.planning_cost`, `shortest_path`). Yihan → baselines (`experiment.run_field` branches and `model.idw_predict`). No teammate-authored code was available to substitute. If teammates supply modules, they should replace these functions behind the same signatures.
**Toolchain on this laptop:** Python 3.11.4 only (README assumed 3.12). `.venv` was created with the pinned requirements. Codex CLI 0.171 exists only inside the VS Code extension (`%USERPROFILE%\.vscode\extensions\openai.chatgpt-*\bin\windows-x86_64\codex.exe`). It is signed in and must be put on PATH for `review_with_codex.py`. FFmpeg is not on PATH.

| Deliverable | State |
|---|---|
| 8 pilot tests | **Working.** 8/8 pass under the system Python and `.venv`. |
| Pilot reproduction (`outputs/reproduced`) | **Working.** 448 flight rows. All routes and statuses match the checked-in pilot. Max numeric difference 1.8e-7 s, from BLAS/Python differences. Not byte-identical across machines. |
| Pilot figures and HTML | **Inspected.** `flight_map.png` and `fleet_curves.png` render correctly. In the cross-field means, greedy and optimistic coincide at flight 2 by chance: per-field differences cancel. |
| PPO baseline | **Missing.** |
| Held-out evaluation, beta selection, frozen protocol | **Missing.** |
| Truth-invariance test (unrevealed truth cannot change a non-oracle plan) | **Missing.** |
| Final demo, video, speaker notes | **Pilot only.** They must be regenerated from final data. |
| Codex design and results reviews | **Pending.** |

## Proposed design for the final experiment (recorded before the design review)

**Interfaces (unchanged signatures).** `make_scenario(grid, settings, seed, flights) -> truth, air_noise, ground_noise, attempts`. `gp_predict(grid, obs, settings) -> mean[n,2] (m/s), latent sd[n] (m/s)`. `planning_cost(grid, mean, sd, settings, beta) -> seconds per directed edge`. `shortest_path(grid, cost) -> node list`. New: `bellman_values(grid, cost)` returns the cost-to-go to G and is used to check the Bellman residual. New PPO policy interface: `policy.propose_path(frozen_obs) -> node list`. The policy takes a frozen preflight observation and the current node and goal, and chooses among six hex directions. Nonexistent moves are masked. Revisits are allowed. Routes are capped at 60 steps. Loops and timeouts are recorded.
**Information.** History at takeoff of flight k contains only readings from completed flights 1..k−1 of the same method. Each visited node is read once per flight. Noise is common and indexed by (field, flight, node). Ground-only receives four noisy station readings of the flight-altitude field. This is a stated approximation that favors the ground baseline. The oracle sees the truth. The GP uses the generator's kernel hyperparameters, a stated privilege. PPO receives the same observation budget as greedy sharing: its own fleet's raw readings, not a GP. It reports no wind estimate, so its RMSE is N/A.
**Seeds.** Development 0–7 for debugging, beta selection and the pilot. PPO validation for checkpoint selection 500–531. PPO training ≥ 1000. Held-out test 100–129 (30 fields). None of these ranges had been used. The replay field is test seed 100, declared before evaluation.
**Beta selection.** Run beta ∈ {0, 0.5, 1, 2} on dev seeds 0–7. Pick the lowest mean optimistic fleet time and break ties toward smaller beta. Beta = 0 must reproduce greedy exactly.
**Endpoints.** The primary endpoint is total realized fleet time over 8 flights. Ordered comparisons: (1) independent → greedy, (2) greedy → uncertainty-aware. Secondary comparisons pair greedy against PPO, IDW, ground and agnostic. Also reported: per-flight time and excess over the same-field oracle, cumulative excess, last-flight preflight vector RMSE, completion counts, and loops/timeouts. Incomplete fleets are excluded from fleet means and counted. Paired 95% percentile bootstrap over fields (10,000 draws) with a paired-t sensitivity interval.
**Assumptions.** Steady 2-D wind with |w| < 0.9·Va. This bound makes every true edge feasible because v_g > along + |along| ≥ 0, so infeasibility is exercised only in tests. Linear edge interpolation, 5-point trapezoid, constant airspeed 12 m/s. Independent and agnostic coincide by construction, and the result is kept visible and explained.

## Codex design review: dispositions
The review file is `review/codex-design-20261130-172701-507686.md`. It was run with Codex CLI 0.171 (`codex exec --sandbox read-only`) and reviewed the starter code. Claude checked each finding against the code.

| # | Codex finding | Verified? | Decision / fix |
|---|---|---|---|
| 1 | Scorer credits any finite path, including a walk that never reaches G | Yes. The old `run_field` only checked cost finiteness. | `route_check` now requires the start, legal directed edges, arrival at G and ≤ 60 edges for **every** method. Test: `test_walk_that_misses_goal_is_not_credited`, using Codex's 40-step S↔n walk. |
| 2 | Dropping failed fields biases means and paired savings | Yes. Means came from different field sets. | Prespecified rule: fleet totals use **all** fields, and a failed flight is charged flown time + true time-to-go + 100 s. Completion counts and the joint-completion conditional saving are reported. PPO checkpoint selection uses the same accounting. Test: `test_failure_accounting_uses_all_fields`, using Codex's two-field fixture. |
| 3 | Revisits create duplicate correlated readings | Yes, in the old code. | One reading per distinct node per flight (`np.unique`). Every traversed edge is still charged. Test: `test_revisit_gives_one_reading_per_node_per_flight`. |
| 4 | PPO outstanding; check invariance, timeout export, N/A RMSE, 60-step budget | Accepted | Implemented below. Tests: `test_unrevealed_truth_cannot_change_non_oracle_plans` (all 7 non-oracle methods, random and trained PPO) and `test_ppo_masks_moves_and_exports_timeouts_and_na`. A mutation check showed that a leaky GP fails the invariance test. |
| — | Dev sweep selects β = 0.5 | Yes. Claude's `select_beta.py` independently selected 0.5. | β = 0.5 is used for the final run. |
| — | Flight-2 means "nearly" overlap (137.376 vs 137.311) | Yes | Wording corrected. |

## Implementation added 2026-11-30 (Claude)
- Planner (Xingyu): `bellman_values` computes the cost-to-go by reverse Dijkstra, and the zero Bellman residual is tested. `Grid.action_next/action_edge` provide the six heading actions with −1 for moves off the grid.
- PPO (Yihan's baseline 4): `windfleet/ppo.py` and `train_ppo.py`. Input is the frozen preflight observation: own-fleet raw readings (u, v, sampled flag per node), current node one-hot, goal one-hot, and the vector to the goal. The policy is an MLP 256-256 with masked logits. Reward is −(true edge time)/10. A timeout is charged −(true time-to-go + 100 s)/10, which matches the evaluation charge. Evaluation takes the argmax. The smoke test (`models/ppo_smoke`, 3 iterations) ran end to end. The full run trained 300 iterations × 32 fleets × 8 flights on seeds 1000–10599 (9,600 fields, 1.66M transitions, 233 s CPU, torch seed 0). The checkpoint was selected on validation seeds 500–531 by charged fleet time: **iteration 225, 1132.3 s per fleet, 32/32 complete**.
- Pre-freeze context on the **validation** fields 500–531 (not test): independent 1167.1, greedy 1032.9, optimistic β = 0.5 1037.5, PPO 1132.3 s per fleet. PPO used about 3.7 distinct routes per fleet, so it adapts to its readings. Claude saw that β = 0.5 was slightly worse than greedy here and did **not** reselect β, because the rule was declared on dev seeds.
- Runner: `run_pilot.py` (dev) and `run_final.py freeze|run` (test) share `run_study`. The final run hash-locks model, experiment, ppo, run_pilot and run_final, plus the checkpoint. `run_pilot.py` refuses seeds 100–129.
- Presentation: `windfleet/story.py` computes every narrated number from the logs using fixed selection rules. `make_presentation.py` writes `DEMO_5_MIN.md`, `talk_numbers.json` and the MP4, using FFmpeg from `imageio-ffmpeg`. The HTML supports deep links (`#method=…&flight=…&reveal=1`, `#view=results`).

## Final held-out evaluation (protocol v1)
- **Frozen:** `protocol/final_protocol.json`, 2026-11-30T17:39:05, *before* any test-seed run. It locks the SHA-256 of model/experiment/ppo/run_pilot/run_final and of the PPO checkpoint (`164ae1a9…`). β = 0.5. Test seeds 100–129. Replay field 100. Display code is not locked; its hashes are recorded in `outputs/final_v1/protocol.json`.
- **Output:** `outputs/final_v1/` contains flights.csv (1,920 rows), fleet_summary.csv, paired_comparisons.csv, protocol.json, replay_data.json, demo.html, the figures, DEMO_5_MIN.md, talk_numbers.json and demo_5min.mp4. A rerun to a scratch directory was byte-identical. The final run was later re-rendered once for a legend-placement fix, and flights.csv was verified unchanged.
- **Completion:** 30/30 fleets and 240/240 flights for every method. 0 timeouts and 0 loops (PPO included). The recovery rule was therefore never invoked.

| Method | Mean fleet s | Excess s | Last RMSE m/s |
|---|---|---|---|
| Independent = Wind-agnostic | 1134.2 | 154.3 | 4.65 |
| Greedy sharing | 1013.5 | 33.7 | 2.07 |
| Uncertainty-aware (β = 0.5) | 1015.7 | 35.9 | 1.80 |
| Ground sensors | 1060.1 | 80.3 | 3.61 |
| IDW sharing | 1027.0 | 47.2 | 3.00 |
| PPO | 1090.9 | 111.1 | N/A |
| Oracle | 979.8 | 0 | 0 |

Paired savings per fleet (positive = second method faster), 95% bootstrap over 30 fields:
- Independent → greedy: **120.7 s [76.7, 171.1]**. Greedy wins 26, ties 3.
- Greedy → uncertainty-aware: **−2.2 s [−6.7, 2.4]**. Inconclusive.
- PPO → greedy 77.4 [56.8, 99.9]. IDW → greedy 13.5 [4.8, 24.2]. Ground → greedy 46.6 [19.3, 77.3]. PPO → uncertainty-aware 75.2 [56.1, 95.4].
- Last-flight RMSE, greedy minus uncertainty-aware: 0.28 m/s [0.15, 0.43], lower for uncertainty-aware on 23/30 fields. Exploration bought a better map but no detectable time saving.

## Codex results review: what it verified and the dispositions
The review file is `review/codex-results-20261130-174424-631099.md`. Codex ran read-only and did the following:
- Ran the 14 tests (all passed). Verified the locked-source and checkpoint hashes. Reran `run_field` on seeds 100–129. All 1,920 rows, 8 summaries and 6 comparisons matched byte for byte.
- Rebuilt the edge times independently and solved all 30 oracles with SciPy `bellman_ford`. All matched; field 100 = 100.681666 s.
- Recomputed the field-100 greedy-vs-optimistic fleet difference (−0.500340 s) and all six bootstrap and paired-t intervals.
- Checked all 48 cached replay frames against the logs, and confirmed the curve PNG is byte-identical when redrawn.
- Answered the instructor question: exploration's time payoff is inconclusive (−2.2 s [−6.7, 2.4]), though it lowered pre-flight-8 RMSE by 0.28 m/s [0.15, 0.43].
- Could not establish from the records alone that no unlogged test run happened before freezing. Claude's account: none did. The first run touching seeds 100–129 was `run_final.py run` after the 17:39:05 freeze.

| # | Finding | Verified? | Fix |
|---|---|---|---|
| 1 | The talk says PPO had "the same readings". Field 100 pre-flight-8: PPO 140 readings at 22 sites, greedy 140 at 45. The checkpoint saw 7,200 fields, not 9,600. | Yes | Talk, video and Q&A now say "same sensing rule, own routes". They cite 7,200 fields for the checkpoint (run total 9,600). |
| 2 | The video's PPO marker is off-route and ends about 49 px from G | Yes. The grey panel has no colorbar, so its axes box differs. | Per-panel transforms (`panel_nodes`). Frames at 2:50 and 3:19.8 checked: on route, ending at G. Caption added: "Marker pace is schematic". |
| 3 | Takeoff information is mixed with simulator scores; the video says "Final RMSE" | Yes | HTML cards and the video now carry "Takeoff:" and "Simulator score/Scored:" labels. The table header now reads "RMSE before flight 8". |
| 4 | The README retrain command overwrites the frozen checkpoint, and the hash covers wall time | Yes | `train_ppo.py` refuses to overwrite without `--overwrite`. README now uses `--out models\ppo_retrain`. |
| — | Replay field 100 has the largest sharing gain of all 30 (545.4 s) | Yes. `story.replay_sharing_gain` gives rank 1/30. | The talk now says this aloud at 3:20 and directs trust to the 30-field averages. |

All fixes are display or presentation changes. The hash-locked analysis files are unchanged, so protocol v1 stands. `outputs/final_v1/flights.csv` was verified unchanged after re-rendering. `verify_talk.py` traces all 86 narrated numbers to the raw files, and an injected fake number is caught. The video is 5:00.00.

## Pending / needs team input
- **Teammate code, rubric and bibliography were never supplied.** Every module still comes from the starter. If Arnold, William or Yihan have their own implementations, they should swap them in behind the same signatures, then supersede the protocol and rerun.
- **Optional sensitivity analyses, not run:** GP with misspecified hyperparameters, and a ground-to-altitude bias for the stations.
- **The live rehearsal with a stopwatch is Xingyu's.** The notes are paced at 101–153 wpm.

## Log
- 2026-11-30 · Inventory, tests and pilot reproduction above. Codex design review read and dispositioned. β selected (0.5). PPO smoke test, then full training. 14/14 tests pass. Protocol frozen, then test seeds run. Talk, video and demo regenerated from `outputs/final_v1`. The top-level `DEMO_5_MIN.md` now points to the final notes; the pilot script moved to `outputs/pilot/DEMO_5_MIN_pilot.md`. Next: Codex results review.
- 2026-11-30 · Codex results review run, 4 findings verified and fixed (display-only; protocol v1 unchanged). End-to-end: tests 14/14, frozen run, talk verifier, 5:00 video, launcher opens demo. Done pending team input above.
