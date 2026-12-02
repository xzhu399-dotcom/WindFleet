# Five-minute demo · Learning the wind from earlier flights

**Source run:** `outputs\final_v1` — Held-out evaluation (fresh test fields 100-129), 30 fields × 8 flights, β = 0.5. Every number below is generated from this run's CSVs by `make_presentation.py`; `talk_numbers.json` maps each one to its raw-log row. **These are held-out results; the development pilot is labelled separately in `outputs/pilot`.**

**In class:** run `launch_demo.cmd` (or open `outputs\final_v1\demo.html`), choose **Greedy sharing**, **Flight 1**, full screen (F11). **Backup:** play `outputs\final_v1\demo_5min.mp4` (silent, exactly 5:00) and speak over it. Deep links recover any state: `demo.html#method=optimistic&flight=2&reveal=1`, `demo.html#view=results`.

### 0:00–0:30 · The decision

**Show** Greedy sharing, flight 1, uncertainty panel. Point to S, G and the blank estimate.

**Say** “Eight UAVs fly the same trip, one after another, through wind nobody has measured. The first must commit to a route before takeoff, but its flight also collects wind readings for the 7 behind it. Two questions: does sharing those readings save fleet time, and does deliberately exploring uncertain areas pay for itself? Everything here uses fresh test fields we never tuned on. This is field 100.”

### 0:30–1:15 · Why direction matters, and how the planner decides

**Show** Click **Reveal true wind**. Trace the burgundy route, then the dashed oracle route.

**Say** “Each aircraft holds 12 meters per second of airspeed. On an 80-meter edge a 4 meter-per-second tailwind gives 5.0 seconds; reversed, 10.0. Crosswind costs airspeed to hold the track. My planner converts a wind map into travel times for both directions of every edge and solves the Bellman minimum-time equation with Dijkstra, which is exact because every time is positive. In calm air, flight one predicts 126.7 seconds. On the true wind it takes 179.3. The dashed oracle route, same graph and physics with full wind knowledge, needs 100.7.”

### 1:15–2:00 · Watching the fleet learn

**Show** Click **Show uncertainty**. Step to flights 2, 3 and 8. Point to the white measurement dots and the pale low-uncertainty band around them. At flight 2, point out that the route moved.

**Say** “Before the second takeoff, flight one has returned 20 readings along its path. A Gaussian process estimates both wind components everywhere, with uncertainty that falls near the readings and stays high far away. Flight two takes 104.9 seconds, faster than flight one; flight three takes 100.7. At flight 2 the route itself changed: 20 newly measured sites shifted the estimate enough to move the plan. By flight 8, greedy sharing takes 100.7 seconds, matching the oracle.”

### 2:00–2:45 · Greedy versus deliberate exploration

**Show** Flight 3: toggle **Greedy sharing** and **Uncertainty-aware sharing**. Then flight 8 for both.

**Say** “Here is a controlled comparison. Flight 3 is the first where the two planners choose different routes, and at takeoff both hold exactly the same 40 readings. Greedy picks the lowest estimated time. The uncertainty-aware planner subtracts a time bonus on uncertain edges, with β equal to 0.5, chosen on development fields only. On this flight exploring took 100.9 seconds against 100.7 for greedy, so the detour cost 0.2 seconds. On this field, before the last flight, the exploring fleet has sampled 46 distinct sites and its wind error is 1.50 meters per second; greedy has 45 sites and 1.56. The question is whether that better map repays the exploration.”

### 2:45–3:20 · The model-free baseline

**Show** Planner **PPO (model-free RL)**, flight 8. Point to the grey map: no wind estimate.

**Say** “Our fifth baseline is model-free reinforcement learning. The policy we evaluate was selected after training on 7,200 separate wind fields, rewarded by true flight time. At takeoff it sees the raw readings its own fleet collected, under the same sensing rule as greedy, and proposes the whole route, one hex move at a time. It builds no wind map, so wind error does not apply. On this flight it takes 119.0 seconds versus 100.7 for greedy. Across the test fields it completed 30 of 30 fleets.”

### 3:20–4:30 · Results on all held-out fields

**Show** **Fleet results**. Point to the cumulative-excess plot, then the comparison list, then the table.

**Say** “One field illustrates a decision; 30 fields test it. Field 100 was fixed in advance, but it turns out to be the field where sharing helped most, so trust these averages, not the showcase. Every method gets the same wind and sensor noise. The right plot charges every second above the oracle, exploration included. Independent flights average 1,134.2 seconds per eight-aircraft fleet. Greedy sharing averages 1,013.5, uncertainty-aware sharing 1,015.7, PPO 1,090.9, and the oracle 979.8. Flights in a field share history, so we pair by field. Sharing saves 120.7 seconds per fleet; the 95 percent interval runs from 76.7 to 171.1 seconds: a clear saving. Relative to greedy, deliberate exploration costs 2.2 seconds per fleet on average; the 95 percent interval for its saving runs from minus 6.7 to plus 2.4 seconds: the interval includes zero, so this comparison is inconclusive. Against PPO, greedy sharing saves 77.4 seconds, interval from 56.8 to 99.9 seconds. Fixed ground sensors average 1,060.1 and inverse-distance sharing 1,027.0. Independent and wind-agnostic coincide by construction: an empty prior gives the calm-air route every time.”

### 4:30–5:00 · The claim we can defend

**Show** Stay on the comparison list.

**Say** “On held-out fields, passing wind readings from one aircraft to the next reduced total fleet time, by about 120.7 seconds per fleet. Exploration built a better map, 0.28 meters per second less wind error, but no measurable time saving. PPO, under the same sensing rule, was slower than the GP planner. All of this is a simulated, steady, two-dimensional wind task.”

### If the instructor asks

- **Did deliberate exploration pay for itself?** Not detectably: mean saving -2.2 s per fleet versus greedy (negative = cost), paired 95% interval [-6.7, 2.4] s over 30 held-out fields; the interval includes zero, so this comparison is inconclusive. It did buy a better map: last-flight preflight wind RMSE 0.28 m/s lower than greedy (lower on 23/30 fields, paired 95% interval [0.15, 0.43] m/s).
- **Where is the machine learning?** The GP learns both wind components and their uncertainty from sparse noisy readings; PPO is the model-free learning baseline. The graph solver turns the learned map into a route.
- **Why is Dijkstra the Bellman solution?** V(i) = min over outgoing edges of c(i,j) + V(j), V(G) = 0. All edge times are positive, so label-setting is exact. The tests check the Bellman residual is zero and cross-check with Bellman–Ford.
- **What makes the oracle fair?** Same directed edges, airspeed, quadrature and hidden wind used for scoring; its only privilege is full wind knowledge before takeoff.
- **How was β chosen?** From {0, 0.5, 1, 2} on development fields 0–7 by lowest mean fleet time, before freezing the protocol. Test fields 100–129 were first run after freezing.
- **What does PPO know?** Its own fleet's raw readings at takeoff, collected under the same sensing rule as greedy (one reading per visited node per completed flight, matched noise at shared flight/site pairs), but along its own routes, so its sites differ; its current node and the goal; illegal moves are masked; 0 timeouts and 0 looping flights on the test set.
- **Assumptions.** Steady 2-D wind below 90% of airspeed, linear interpolation along edges, four ground stations that read the flight-altitude field (favours that baseline), GP with the generator's kernel.
