# Five-minute demo · Learning the wind from earlier flights

**In class** open `outputs/pilot/demo.html` in a browser, select **Greedy sharing** and **Flight 1**, and use full screen. **For a timed rehearsal or backup** play `outputs/pilot/pilot_5min.mp4` and speak over it. The movie is exactly 5:00 and has no audio. Its gold markers trace the saved paths at a compressed display speed. The time cards give the simulated travel times.

This script describes the saved **development pilot**. When Claude incorporates your team's modules and runs the held-out evaluation, regenerate the visuals and replace the numbers in this script with values from that run's CSVs.

### 0:00–0:35 · Set up the decision

**Show** Greedy sharing, flight 1, with the uncertainty panel visible. Point to S, G and the blank estimate.

**Say** “Suppose eight UAVs have to make this same trip across a region where nobody has measured the wind. The first aircraft still has to choose a route. Its flight also gives us a chance to collect measurements for the seven aircraft behind it. Our question is whether sharing those observations saves time over the entire fleet. The line is the route chosen before takeoff. On flight one, the planner has zero observations.”

### 0:35–1:20 · Show why the shortest route can cost more

**Show** Click **Reveal true wind**. Trace the burgundy route and a dashed section of the oracle route. The video shows a numerical edge example at 0:35 and scores the first route at 1:00.

**Say** “The aircraft holds an airspeed of 12 meters per second. On an 80-meter edge with a four-meter-per-second tailwind, the trip takes five seconds. Reverse that wind and the same edge takes ten seconds. With a crosswind, some airspeed goes into holding the track. My planning component computes the travel time in both directions and finds the lowest-time sequence of edges. On this first flight the calm-wind prediction is 126.7 seconds. It actually takes 132.9. The dashed route is what the oracle would choose with full wind information. It takes 121.6 seconds on this field.”

### 1:20–2:15 · Watch the second and third aircraft learn

**Show** Switch back to **Show uncertainty**. Advance to flights 2, 3, and 8. Point to the white measurement sites, the light region around them, and an unsampled dark region.

**Say** “At the second takeoff, the first aircraft has supplied 20 readings along its path. The Gaussian process estimates both wind components at each grid point. The uncertainty falls around those sampled sites and stays higher farther away. Notice what happens when we follow that new estimate. Flight two takes 143.0 seconds, slower than flight one. A little information can send us down an unmeasured corridor where the prediction is wrong. The next flight incorporates that experience and takes 123.3 seconds. By flight eight, greedy sharing takes 121.7 seconds, close to this field's oracle. The white dots show exactly where the evidence came from.”

### 2:15–3:15 · Compare greed with deliberate exploration

**Show** Return to flight 2. Toggle **Greedy sharing** and **Uncertainty-aware sharing** at that same flight number. Then compare the two at flight 8. The video puts the routes side by side.

**Say** “Here is a controlled comparison. At the second takeoff both planners have exactly the same first-flight measurements. Greedy sharing picks the route with the lowest estimated time. The uncertainty-aware planner gives uncertain edges a time discount when choosing its path. That discount affects the decision. When we score the flight, the aircraft pays the actual travel time. On this field its second flight takes 152.5 seconds versus 143.0 for greedy. Look at the last flight. The exploratory fleet has measured 55 distinct sites and its wind error is 1.50 meters per second. Greedy has measured 50 sites and its error is 1.82. We can now ask whether that better map repaid the earlier flight-time cost.”

### 3:15–4:30 · Read the fleet results

**Show** Open **Fleet results**. First point to cumulative excess over the oracle. Then point to the comparison table and the two intervals. The video changes to the baseline table at 3:52.

**Say** “A single map can illustrate a decision, but it cannot establish how often the decision helps. These are eight independently generated development fields. In each field all methods get the same start, goal, wind and sensor noise at matching observations. The right plot accumulates every second above the oracle, including early exploration. Independent flights average 1,203.5 seconds per eight-aircraft fleet. Greedy sharing brings that to 1,033.3. The uncertainty-aware planner averages 1,028.3. We pair results by wind field because flights within one field depend on earlier flights. Sharing saves 170.2 seconds per fleet on average in this pilot. The additional saving from deliberate exploration is 5.1 seconds, with a paired 95 percent interval from minus 8.6 to plus 23.6 seconds. These data are consistent with either a small cost or a benefit from exploration. The table also shows fixed ground sensors, inverse-distance interpolation and the oracle.”

### 4:30–5:00 · Close on the claim you can defend

**Show** Keep both paired comparisons visible. The video's closing frame gives the pilot assumptions and the next experiment.

**Say** “The strongest result here is that passing wind observations from one aircraft to the next reduced total fleet time in this pilot. Better wind-map accuracy alone did not settle whether paying for exploration was worthwhile. These results use steady two-dimensional winds, a fixed sensor noise level and eight development fields. The next test is to freeze the settings, include our proposed PPO baseline, and repeat the paired comparison on fresh wind fields.”

### If the instructor asks

- **Where is the machine learning?** The GP predicts the two wind components and their uncertainty from sparse noisy readings. The graph solver converts that learned map into a route.
- **Why do independent and wind-agnostic overlap?** Each independent aircraft starts with an empty prior and commits its route before collecting readings. Under these assumptions it solves the same calm-wind problem every time.
- **Why does Dijkstra implement your planning objective?** The value of a node is the minimum over outgoing edges of edge time plus the neighbor's remaining time. Every usable edge has positive cost. Dijkstra solves this Bellman shortest-path problem on the cyclic directed graph. The test suite cross-checks one oracle with Bellman–Ford.
- **What makes the oracle fair?** It uses the identical directed edges, airspeed, numerical integration and hidden wind used for scoring. Its advantage is access to the complete wind field before takeoff.
- **What did the pilot assume about wind?** It conditions on fields whose maximum nodal wind is below 90% of airspeed, and it uses the generator's kernel hyperparameters in the estimator. These choices make the classroom example feasible and the GP well matched to its data.
