# AE 8803 · Wind-aware trajectory planning

**Start here.** This folder contains the team's proposal, prompts for Claude Code and Codex, a small runnable reference implementation, and a five-minute development-pilot demo. The team can replace individual components with its own work. Run all commands from the folder containing this README unless you are integrating an existing repository.

## Open it on Windows

1. Extract the ZIP under `D:\`. The folder containing this file will be `D:\WindFleet`. If you already have a team repository, place the entire `WindFleet` subfolder inside the existing checkout and start Claude at the checkout root so it can see both.
2. To preview the demo immediately, double-click `outputs\pilot\demo.html` in Explorer. Use **Next flight**, **Reveal true wind**, the planner selector, and **Fleet results**. The page embeds its measurements and figures and opens offline. The five-minute MP4 in the same directory is a silent backup for live narration. Open `outputs/pilot/DEMO_5_MIN_pilot.md` alongside it. For the final held-out demo, use `launch_demo.cmd` (see below).
3. To start development, open PowerShell and run the following. Both CLIs use your existing local sign-ins.

```powershell
Set-Location 'D:\WindFleet'
claude
```

**Paste this in Claude Code**

> Read `prompts/START_CLAUDE_CODE.md` and execute it. Use the team proposal, any rubric and teammate files you find, and the working pilot as your starting point. You own implementation and demo integration. Call the actual local Codex CLI for independent design and results reviews, read its findings, fix the verified issues, and continue through the held-out runs and five-minute rehearsal. Begin by inspecting the folder, running the tests, and reproducing the pilot.

If you opened an existing team repository, give the relative path `WindFleet/prompts/START_CLAUDE_CODE.md` in that message.

## Inputs to gather

| Item | Where it goes | Why |
|---|---|---|
| Proposal from the chat | Already in `inputs/proposal.tex` | Problem, methods, metrics and division of work |
| Current assignment rubric or demo instructions, if available | `inputs/` | Determines grading requirements and deliverable format |
| Arnold's simulator, William's GP, Yihan's baselines, Xingyu's planner | Keep their existing checkout and point Claude to each module. For loose files, use `inputs/team_code/` | Lets Claude integrate the team's implementation |
| `references_chen.bib` and `references.bib` | `inputs/` next to the TeX file | Needed to resolve citations when compiling the paper |

The pilot generates its own wind fields and sensor readings. A Windows laptop with a browser can present the cached demo. The pilot was rebuilt on CPU with Python 3.12.

## Final results and class demo (protocol v1, held-out fields 100–129)

The class demo is `launch_demo.cmd`, which opens `outputs\final_v1\demo.html`. The notes are `outputs\final_v1\DEMO_5_MIN.md`, and the backup video is `outputs\final_v1\demo_5min.mp4`. Status, decisions and both Codex reviews are in `review\`.

Reproduce everything on Windows with Python 3.11 or 3.12:

```powershell
Set-Location 'D:\WindFleet'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v           # 14 tests
.\.venv\Scripts\python.exe run_pilot.py --out outputs\reproduced       # dev pilot, seeds 0-7, beta 1
.\.venv\Scripts\python.exe select_beta.py                              # dev seeds only -> beta 0.5
.\.venv\Scripts\python.exe train_ppo.py --out models\ppo_retrain       # optional, ~4 min CPU; never overwrites the frozen models\ppo
.\.venv\Scripts\python.exe run_final.py run                            # verifies hashes, writes outputs\final_v1
.\.venv\Scripts\python.exe make_presentation.py --input outputs\final_v1
.\launch_demo.cmd
```

`run_final.py run` refuses to start if a locked analysis file or the PPO checkpoint differs from `protocol\final_protocol.json`. The frozen numbers use the shipped `models\ppo\ppo_policy.pt`. Its hash covers embedded training metadata such as wall time, so even an identical retrain gets a new hash. `train_ppo.py` therefore refuses to overwrite it without `--overwrite`. Evaluating a retrained policy needs a superseding protocol. If you change methods or settings, issue a new protocol with `run_final.py freeze --supersede "reason"`. The run then writes `outputs\final_v2`.

## Reproduce the pilot

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_pilot.py --out outputs\reproduced
Start-Process .\outputs\reproduced\demo.html
```

On a different Python/BLAS build the pilot reproduces route-for-route, with fleet times equal to within 1e-6 s rather than byte-identical.

On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python` in the corresponding commands. To run a quick numeric ablation, use `python run_pilot.py --beta 0 --seeds 0 1 --out outputs/beta0 --metrics-only` with the project interpreter. The greedy and optimistic paths should coincide in this run. To rebuild the pilot MP4, run `python make_pilot_video.py --input outputs/pilot` with FFmpeg on PATH. Final-run notes and video come from `make_presentation.py`, which falls back to the FFmpeg bundled in imageio-ffmpeg.

## Claude and Codex in the same project

Claude edits and runs the code. The small review wrapper sends Codex the actual review instructions via standard input in the same checkout, asks it to inspect files read-only, and saves its final message to `review/codex-<stage>-<timestamp>.md`. Claude reads that file and updates `review/STATUS.md` with its decisions. In the Windows commands below, `py -3.12` is sufficient for the wrapper.

```powershell
py -3.12 review_with_codex.py design
py -3.12 review_with_codex.py results
```

On Xingyu's laptop, Codex CLI ships inside the VS Code extension and is not on PATH, and only Python 3.11 is installed. Use:

```powershell
$env:PATH = (Get-ChildItem "$env:USERPROFILE\.vscode\extensions\openai.chatgpt-*-win32-x64\bin\windows-x86_64\codex.exe" |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1).DirectoryName + ";$env:PATH"
.\.venv\Scripts\python.exe review_with_codex.py results
```

Claude runs the first command after recording its design and the second after it has final logs. If you want to run the review manually, open a second terminal or Codex IDE session at the same project root and paste the following. If you use a separate cloud chat, attach the current project and latest results in a ZIP so the reviewer sees the same version.

> Run the **design** review in `prompts/CODEX_REVIEW.md` on this checkout. Use the team's actual files. Return your independent findings and the checks you ran. Claude Code will implement the fixes.

Give the reply to Claude and ask it to resolve verified findings in `review/STATUS.md`. Substitute **results** after evaluation. If working from a parent checkout, adjust the prompt path and use `py -3.12 .\WindFleet\review_with_codex.py design --project .`.

CLI references appear in the official documentation. [Claude Code quickstart](https://code.claude.com/docs/en/quickstart) · [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive/)

## Model and experiment conventions

| Component | Pilot choice |
|---|---|
| Fleet | Eight consecutive flights through one steady field. A full path is committed at takeoff. The next flight may use readings returned by earlier flights. |
| Geometry and wind | 17 × 11 hex centers, 80 m spacing, six connected directions at interior nodes. Independent squared-exponential Gaussian draws for the two wind components, 3.4 m/s component SD and 220 m length scale. The sampler redraws a whole field if any node reaches 90% of the 12 m/s airspeed. Edge wind is linearly interpolated between its endpoints. |
| Flight time | The proposal's crab-angle ground speed and five-point trapezoidal integration of reciprocal speed. Infeasible edges have infinite cost. The realized cost and the oracle use the same graph and quadrature. |
| Sensor and GP | One noisy 2-D wind reading per visited node (component noise SD 0.6 m/s). Two zero-mean GPs share a fixed kernel and known noise. The sufficient statistics retain repeated independent reads at a node. The simulator uses truth to generate observations and score routes. Each preflight estimate uses the readings available to that method. |
| Planning | Dijkstra solves the minimum-time Bellman recursion with positive directed edge costs. Same tie-breaking for all methods. Greedy uses `c(mean wind)`. Optimism subtracts `beta * edge_length * mean_endpoint_SD / airspeed²`, in seconds, with a positive floor of `0.1 * edge_length / airspeed`. The bonus approximates a time scale for exploration. Pilot beta is 1; the final run uses beta = 0.5, selected on dev seeds by `select_beta.py`. |
| Information baselines | Independent/agnostic both start with an empty wind map on every flight. Ground-only receives one noisy reading at each of four fixed stations for the whole fleet, sampling the simulated flight-altitude field as a proxy. IDW uses its own shared airborne readings with inverse squared distance. Oracle sees the true field. PPO (`windfleet/ppo.py`) sees its own fleet's raw readings, proposes the whole route with six masked heading actions, and is evaluated with argmax actions. |
| Fair pairing | Each policy has its own history. A seed fixes the field and all sensor noise by flight and node. When two policies visit the same node on the same flight, they see the same reading. |
| Metrics | Flight time is evaluated on true wind. Excess is actual time minus same-field oracle time. Fleet time sums flights. Wind RMSE is the square root of the grid mean of squared 2-D vector errors measured **before** takeoff. The output records failures and the number of complete fields contributing to each fleet comparison. |
| Statistical unit | One independent wind field. The interval resamples paired differences in total fleet time across fields, 10,000 bootstrap replicates. Reserve fresh wind fields for final evaluation after the eight-field pilot. |

## What is in the folder

| Open this | Purpose |
|---|---|
| `prompts/START_CLAUDE_CODE.md` | Implementation, review checkpoints, final evaluation and demo instructions |
| `prompts/CODEX_REVIEW.md` and `review/STATUS.md` | Independent audit and team handoff |
| `windfleet/model.py` | Xingyu's planner, numerical physics, graph, GP and IDW interfaces |
| `windfleet/experiment.py` | Sequential flights, baselines, matched noise, scoring and paired statistics |
| `run_pilot.py` and `tests/` | Reproduction command and targeted checks |
| `outputs/pilot/flights.csv` | Individual plans, preflight observation counts, predicted and actual costs, oracle costs, RMSE and failures |
| `outputs/pilot/fleet_summary.csv` and `paired_comparisons.csv` | Fleet means and paired effects used in the demo |
| `outputs/pilot/protocol.json` and `replay_data.json` | Settings, software versions, seed selection, and recorded maps and paths |
| `outputs/pilot/demo.html`, `flight_map.png`, `fleet_curves.png`, and `pilot_5min.mp4` | Offline live demo and presentation backups |
| `DEMO_5_MIN.md` | Pointer to the final speaker notes (`outputs/final_v1/DEMO_5_MIN.md`) and the archived pilot script |
