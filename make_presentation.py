"""Regenerate the five-minute talk track and the silent backup video from one run's logs.

    python make_presentation.py --input outputs/final_v1

Writes <input>/DEMO_5_MIN.md, <input>/talk_numbers.json (each narrated number with its
raw-log source row) and <input>/demo_5min.mp4. Every number comes from windfleet.story.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw

from make_pilot_video import (
    BOX_X, IMG_H, IMG_W, IMG_X, IMG_Y, INK, PAPER, RULE, TEAL, MUTED, field_page, from_uri, metrics, note, page, put,
)
import matplotlib.pyplot as plt
import numpy as np

from windfleet.display import draw_map
from windfleet.model import Settings
from windfleet.story import build_story


def s1(x):
    return "N/A" if x is None else f"{x:,.1f}"


def ci(c):
    return f"[{s1(c['ci95_low_s'])}, {s1(c['ci95_high_s'])}] s"


def say_num(x):
    return f"minus {s1(-x)}" if x < 0 else s1(x)


def spoken_ci(c):
    lo, hi = c['ci95_low_s'], c['ci95_high_s']
    return f"from {say_num(lo)} to {'plus ' if lo < 0 < hi else ''}{say_num(hi)} seconds"


def spoken_saving(c, what):
    m = c["mean_seconds_saved_per_fleet"]
    if m >= 0:
        return f"{what} saves {s1(m)} seconds per fleet; the 95 percent interval runs {spoken_ci(c)}"
    return (f"{what} costs {s1(-m)} seconds per fleet on average; the 95 percent interval for its saving runs "
            f"{spoken_ci(c)}")


def verdict(c, gain, loss):
    if c["ci95_low_s"] > 0:
        return gain
    if c["ci95_high_s"] < 0:
        return loss
    return "the interval includes zero, so this comparison is inconclusive"


def faster_or_slower(a, b):
    return "faster than" if a < b else "slower than" if a > b else "the same as"


def talk(st):
    g, o, n, f = st["greedy"], st["optimistic"], st["flights"], st["fleet"]
    g1, g2, g3, gl = g[0], g[1], g[2], g[-1]
    k = st["explore_k"]
    ge, oe = g[k - 1], o[k - 1]
    share, expl = st["cmp"]["independent->greedy"], st["cmp"]["greedy->optimistic"]
    ppo_c, ppo = st["cmp"]["ppo->greedy"], st["ppo_last"]
    ol = st["optimistic_last"]
    # explore_k is the first flight whose routes differ, so flights 1..k-1 were identical and
    # both fleets hold the same readings at flight k (same nodes, same common noise).
    assert ge["prior_readings"] == oe["prior_readings"] and ge["prior_sites"] == oe["prior_sites"]
    at_oracle = gl["excess_s"] is not None and gl["excess_s"] < 0.05
    gap = st["rmse_gap"]
    va, L = st["airspeed"], st["spacing"]
    lines = [
        "# Five-minute demo · Learning the wind from earlier flights",
        "",
        f"**Source run:** `{st['run_dir']}` — {st['label']}, {st['fields']} fields × {n} flights, β = {st['beta']:g}. "
        "Every number below is generated from this run's CSVs by `make_presentation.py`; "
        "`talk_numbers.json` maps each one to its raw-log row. **These are held-out results; the development pilot is labelled separately in `outputs/pilot`.**",
        "",
        f"**In class:** run `launch_demo.cmd` (or open `{st['run_dir']}\\demo.html`), choose **Greedy sharing**, **Flight 1**, full screen (F11). "
        f"**Backup:** play `{st['run_dir']}\\demo_5min.mp4` (silent, exactly 5:00) and speak over it. "
        "Deep links recover any state: `demo.html#method=optimistic&flight=2&reveal=1`, `demo.html#view=results`.",
        "",
        "### 0:00–0:30 · The decision",
        "",
        "**Show** Greedy sharing, flight 1, uncertainty panel. Point to S, G and the blank estimate.",
        "",
        f"**Say** “Eight UAVs fly the same trip, one after another, through wind nobody has measured. "
        f"The first must commit to a route before takeoff, but its flight also collects wind readings for the {n - 1} behind it. "
        "Two questions: does sharing those readings save fleet time, and does deliberately exploring uncertain areas pay for itself? "
        f"Everything here uses fresh test fields we never tuned on. This is field {st['seed']}.”",
        "",
        "### 0:30–1:15 · Why direction matters, and how the planner decides",
        "",
        "**Show** Click **Reveal true wind**. Trace the burgundy route, then the dashed oracle route.",
        "",
        f"**Say** “Each aircraft holds {va:g} meters per second of airspeed. On an {L:g}-meter edge a 4 meter-per-second tailwind gives "
        f"{L / (va + 4):.1f} seconds; reversed, {L / (va - 4):.1f}. Crosswind costs airspeed to hold the track. "
        "My planner converts a wind map into travel times for both directions of every edge and solves the Bellman minimum-time equation "
        "with Dijkstra, which is exact because every time is positive. "
        f"In calm air, flight one predicts {s1(g1['predicted_s'])} seconds. On the true wind it takes {s1(g1['actual_s'])}. "
        f"The dashed oracle route, same graph and physics with full wind knowledge, needs {s1(g1['oracle_s'])}.”",
        "",
        "### 1:15–2:00 · Watching the fleet learn",
        "",
        f"**Show** Click **Show uncertainty**. Step to flights 2, 3 and {n}. Point to the white measurement dots and the pale low-uncertainty band around them."
        + (f" At flight {st['change_k']}, point out that the route moved." if st["change_k"] else ""),
        "",
        f"**Say** “Before the second takeoff, flight one has returned {g2['prior_readings']} readings along its path. "
        "A Gaussian process estimates both wind components everywhere, with uncertainty that falls near the readings and stays high far away. "
        f"Flight two takes {s1(g2['actual_s'])} seconds, {faster_or_slower(g2['actual_s'], g1['actual_s'])} flight one; flight three takes {s1(g3['actual_s'])}. "
        + (f"At flight {st['change_k']} the route itself changed: {st['change_new_sites']} newly measured sites shifted the estimate enough to move the plan. "
           if st["change_k"] else "The route never changed on this field; only the estimate sharpened. ")
        + (f"By flight {n}, greedy sharing takes {s1(gl['actual_s'])} seconds, matching the oracle.”" if at_oracle else
           f"By flight {n}, greedy sharing takes {s1(gl['actual_s'])} seconds, {s1(gl['excess_s'])} above the oracle.”"),
        "",
        "### 2:00–2:45 · Greedy versus deliberate exploration",
        "",
        f"**Show** Flight {k}: toggle **Greedy sharing** and **Uncertainty-aware sharing**. Then flight {n} for both.",
        "",
        f"**Say** “Here is a controlled comparison. Flight {k} is the first where the two planners choose different routes, "
        f"and at takeoff both hold exactly the same {ge['prior_readings']} readings. "
        + f"Greedy picks the lowest estimated time. The uncertainty-aware planner subtracts a time bonus on uncertain edges, with β equal to {st['beta']:g}, "
        "chosen on development fields only. "
        f"On this flight exploring took {s1(oe['actual_s'])} seconds against {s1(ge['actual_s'])} for greedy"
        + (f", so the detour cost {s1(oe['actual_s'] - ge['actual_s'])} seconds. " if oe["actual_s"] > ge["actual_s"]
           else f", so here it happened to be {s1(ge['actual_s'] - oe['actual_s'])} seconds faster. ")
        + f"On this field, before the last flight, the exploring fleet has sampled {ol['prior_sites']} distinct sites and its wind error is {ol['rmse']:.2f} meters per second; "
        f"greedy has {gl['prior_sites']} sites and {gl['rmse']:.2f}. The question is whether that better map repays the exploration.”",
        "",
        "### 2:45–3:20 · The model-free baseline",
        "",
        f"**Show** Planner **PPO (model-free RL)**, flight {n}. Point to the grey map: no wind estimate.",
        "",
        f"**Say** “Our fifth baseline is model-free reinforcement learning. The policy we evaluate was selected after training on {st['ppo_ckpt_fields']:,} separate wind fields, rewarded by true flight time. "
        "At takeoff it sees the raw readings its own fleet collected, under the same sensing rule as greedy, and proposes the whole route, one hex move at a time. It builds no wind map, so wind error does not apply. "
        + (f"On this flight it takes {s1(ppo['actual_s'])} seconds versus {s1(gl['actual_s'])} for greedy. " if ppo and ppo["status"] == "complete"
           else "On this flight it did not reach the goal within the 60-move budget. ")
        + f"Across the test fields it completed {f['ppo']['complete_fields']} of {f['ppo']['total_fields']} fleets.”",
        "",
        "### 3:20–4:30 · Results on all held-out fields",
        "",
        "**Show** **Fleet results**. Point to the cumulative-excess plot, then the comparison list, then the table.",
        "",
        f"**Say** “One field illustrates a decision; {st['fields']} fields test it. "
        + (f"Field {st['seed']} was fixed in advance, but it turns out to be the field where sharing helped most, so trust these averages, not the showcase. "
           if st["replay_sharing_gain"]["rank"] <= 3 else "")
        + "Every method gets the same wind and sensor noise. "
        "The right plot charges every second above the oracle, exploration included. "
        f"Independent flights average {s1(f['independent']['mean_fleet_s'])} seconds per eight-aircraft fleet. Greedy sharing averages {s1(f['greedy']['mean_fleet_s'])}, "
        f"uncertainty-aware sharing {s1(f['optimistic']['mean_fleet_s'])}, PPO {s1(f['ppo']['mean_fleet_s'])}, and the oracle {s1(f['oracle']['mean_fleet_s'])}. "
        "Flights in a field share history, so we pair by field. "
        f"{spoken_saving(share, 'Sharing')}: {verdict(share, 'a clear saving', 'a clear cost')}. "
        f"Relative to greedy, {spoken_saving(expl, 'deliberate exploration')}: {verdict(expl, 'a clear saving', 'a clear cost')}. "
        f"Against PPO, greedy sharing saves {s1(ppo_c['mean_seconds_saved_per_fleet'])} seconds, interval {spoken_ci(ppo_c)}. "
        f"Fixed ground sensors average {s1(f['ground']['mean_fleet_s'])} and inverse-distance sharing {s1(f['idw']['mean_fleet_s'])}. "
        "Independent and wind-agnostic coincide by construction: an empty prior gives the calm-air route every time.”",
        "",
        "### 4:30–5:00 · The claim we can defend",
        "",
        "**Show** Stay on the comparison list.",
        "",
        "**Say** “"
        + (f"On held-out fields, passing wind readings from one aircraft to the next reduced total fleet time, by about {s1(share['mean_seconds_saved_per_fleet'])} seconds per fleet. "
           if share["ci95_low_s"] > 0 else "On held-out fields we could not show that sharing reduced fleet time. ")
        + ("Deliberate exploration also paid for itself. " if expl["ci95_low_s"] > 0 else
           "Deliberate exploration did not pay for itself: it cost time. " if expl["ci95_high_s"] < 0 else
           (f"Exploration built a better map, {gap['mean_mps']:.2f} meters per second less wind error, but no measurable time saving. "
            if gap["ci95"][0] > 0 else "Exploration showed no measurable effect on time. "))
        + ("PPO, under the same sensing rule, was slower than the GP planner. " if ppo_c["ci95_low_s"] > 0 else "")
        + "All of this is a simulated, steady, two-dimensional wind task.”",
        "",
        "### If the instructor asks",
        "",
        (f"- **Did deliberate exploration pay for itself?** Yes: {s1(expl['mean_seconds_saved_per_fleet'])} s saved per fleet versus greedy, "
         f"paired 95% interval {ci(expl)} over {st['fields']} held-out fields." if expl["ci95_low_s"] > 0 else
         f"- **Did deliberate exploration pay for itself?** Not detectably: mean saving {s1(expl['mean_seconds_saved_per_fleet'])} s per fleet versus greedy "
         f"(negative = cost), paired 95% interval {ci(expl)} over {st['fields']} held-out fields; {verdict(expl, 'a reliable benefit', 'a reliable cost')}. "
         f"It did buy a better map: last-flight preflight wind RMSE {gap['mean_mps']:.2f} m/s lower than greedy "
         f"(lower on {gap['optimistic_lower_fields']}/{gap['fields']} fields, paired 95% interval [{gap['ci95'][0]:.2f}, {gap['ci95'][1]:.2f}] m/s)."),
        "- **Where is the machine learning?** The GP learns both wind components and their uncertainty from sparse noisy readings; PPO is the model-free learning baseline. The graph solver turns the learned map into a route.",
        "- **Why is Dijkstra the Bellman solution?** V(i) = min over outgoing edges of c(i,j) + V(j), V(G) = 0. All edge times are positive, so label-setting is exact. The tests check the Bellman residual is zero and cross-check with Bellman–Ford.",
        "- **What makes the oracle fair?** Same directed edges, airspeed, quadrature and hidden wind used for scoring; its only privilege is full wind knowledge before takeoff.",
        f"- **How was β chosen?** From {{0, 0.5, 1, 2}} on development fields 0–7 by lowest mean fleet time, before freezing the protocol. Test fields 100–129 were first run after freezing.",
        f"- **What does PPO know?** Its own fleet's raw readings at takeoff, collected under the same sensing rule as greedy (one reading per visited node per completed flight, matched noise at shared flight/site pairs), but along its own routes, so its sites differ; its current node and the goal; illegal moves are masked; {f['ppo']['timeouts']} timeouts and {f['ppo']['flights_with_loops']} looping flights on the test set.",
        "- **Assumptions.** Steady 2-D wind below 90% of airspeed, linear interpolation along edges, four ground stations that read the flight-altitude field (favours that baseline), GP with the generator's kernel.",
    ]
    return "\n".join(lines) + "\n"


def video(run_dir, st, target, ffmpeg):
    proto = json.loads((run_dir / "protocol.json").read_text(encoding="utf8"))
    replay = json.loads((run_dir / "replay_data.json").read_text(encoding="utf8"))
    html = (run_dir / "demo.html").read_text(encoding="utf8")
    bundle = json.loads(html.split('<script type="application/json" id="bundle">', 1)[1].split("</script>", 1)[0])
    settings = Settings(**proto["settings"])
    frames, n = bundle["frames"], bundle["flights"]
    ctx = f"AE 8803    /    {proto['label']}    /    Field {bundle['seed']}"
    total_ctx = f"AE 8803    /    {proto['label']}    /    {bundle['fieldCount']} paired wind fields"
    mapped = panel_nodes(replay, settings, replay["frames"]["greedy"][0])
    grey = panel_nodes(replay, settings, replay["frames"]["ppo"][0])
    g, o, p = frames["greedy"], frames["optimistic"], frames["ppo"]
    oracle = replay["oracle_s"]
    fmt = lambda v: "Did not arrive" if v is None else f"{v:,.1f} s"
    overview = lambda f: [("Takeoff: earlier readings", str(f["prior_n"])), ("Takeoff: predicted time", fmt(f["predicted_s"])),
                          ("Scored: actual time", fmt(f["actual_s"])), ("Scored: same-field oracle", fmt(oracle))]
    path = lambda key, k: replay["frames"][key][k]["path"]
    k = st["explore_k"] - 1

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        entries, count, total = ["ffconcat version 1.0"], 0, 0

        def segment(screen, seconds, paths=None, layouts=None):
            nonlocal count, total
            steps = seconds * 4 if paths else 1
            layouts = layouts or [mapped, mapped]
            for j in range(steps):
                frame = progress(screen, paths, layouts, j / max(steps - 1, 1)) if paths else screen
                name = f"frame{count:05d}.jpg"
                frame.save(folder / name, quality=93, subsampling=0)
                entries.extend([f"file '{name}'", f"duration {seconds / steps:.4f}"])
                count += 1
            total += seconds

        # 0:00-0:30
        first = field_page(bundle, ctx, "Can one flight shorten the next?", "Eight UAVs repeat the same trip across one unknown, steady wind field.",
                           [("Estimated wind at takeoff", g[0], "estimate"), ("Uncertainty at takeoff", g[0], "uncertainty")],
                           overview(g[0]), "Held-out test field. S and G are fixed. Burgundy marks the route committed at takeoff.")
        segment(first, 12)
        segment(first, 18, [path("greedy", 0)] * 2)
        # 0:30-1:15
        physics = field_page(bundle, ctx, "Direction changes the time of an edge", "Constant airspeed; the UAV crabs into crosswind to hold its track.",
                             [("What the first UAV estimates", g[0], "estimate"), ("True wind and dashed oracle route", g[0], "truth")],
                             [("Edge length", f"{settings.spacing_m:g} m"), ("Airspeed", f"{settings.airspeed_mps:g} m/s"),
                              ("4 m/s tailwind", fmt(settings.spacing_m / (settings.airspeed_mps + 4))),
                              ("4 m/s headwind", fmt(settings.spacing_m / (settings.airspeed_mps - 4)))],
                             "Bellman minimum time on 1,012 directed edges, solved exactly by Dijkstra (all edge times positive).")
        segment(physics, 22)
        scored = field_page(bundle, ctx, "Score the committed route on the true field", "The simulator integrates reciprocal ground speed along each directed edge.",
                            [("Selected route on the estimate", g[0], "estimate"), ("Selected route and oracle on true wind", g[0], "truth")],
                            overview(g[0]), "The oracle minimizes time on the same graph with full wind information.")
        segment(scored, 23, [path("greedy", 0)] * 2)
        # 1:15-2:00
        for kk, dur in ((1, 16), (2, 15), (n - 1, 14)):
            f = g[kk]
            upd = field_page(bundle, ctx, f"Greedy sharing at flight {kk + 1}", "White dots: sites sampled by earlier flights. Nearby readings update both wind components.",
                             [("GP mean and selected route", f, "estimate"), ("Posterior uncertainty", f, "uncertainty")],
                             overview(f), f"{f['visited']} distinct sites sampled earlier. Whole-grid vector RMSE before takeoff {f['rmse']:.2f} m/s.")
            segment(upd, dur, [path("greedy", kk)] * 2)
        # 2:00-2:45
        for kk, dur, sub in ((k, 22, "First flight where the routes differ. Both planners hold identical readings at this takeoff."),
                             (n - 1, 23, "By the last flight each fleet has collected its own history along its earlier routes.")):
            a, b = g[kk], o[kk]
            cmp_page = field_page(bundle, ctx, f"Does exploring pay off?   Flight {kk + 1}", sub,
                                  [("Greedy sharing", a, "estimate"), ("Uncertainty-aware sharing", b, "estimate")],
                                  [("Greedy actual", fmt(a["actual_s"])), ("Uncertainty-aware actual", fmt(b["actual_s"])),
                                   ("Greedy RMSE", f"{a['rmse']:.2f} m/s"), ("Uncertainty-aware RMSE", f"{b['rmse']:.2f} m/s")],
                                  f"β = {settings.beta:g}, chosen on development fields. Exploration is discounted in planning, charged in full when scored.")
            segment(cmp_page, dur, [path("greedy", kk), path("optimistic", kk)])
        # 2:45-3:20
        a, b = g[n - 1], p[n - 1]
        ppo_page = field_page(bundle, ctx, f"Model-free PPO on the same field   Flight {n}",
                              "Same sensing rule as greedy sharing: each fleet reads wind only along its own earlier routes.",
                              [("Greedy sharing (GP + Bellman planner)", a, "estimate"), ("PPO (no wind map)", b, "estimate")],
                              [("Greedy actual", fmt(a["actual_s"])), ("PPO actual", fmt(b["actual_s"])),
                               ("Greedy RMSE", f"{a['rmse']:.2f} m/s"), ("PPO RMSE", "N/A")],
                              f"PPO completed {st['fleet']['ppo']['complete_fields']}/{st['fleet']['ppo']['total_fields']} test fleets. Checkpoint selected after {st['ppo_ckpt_fields']:,} training fields (run total {st['ppo_train_fields']:,}).")
        segment(ppo_page, 35, [path("greedy", n - 1), path("ppo", n - 1)], [mapped, grey])
        # 3:20-4:30
        by = {r["method"]: r for r in bundle["summary"]}
        curve = page(total_ctx, "Follow the whole fleet", "Means over all held-out fields. The cumulative plot charges every exploratory second.")
        curve.paste(from_uri(bundle["curve"]).resize((1182, 386), Image.Resampling.LANCZOS), (49, 147))
        metrics(curve, [(bundle["labels"][m], fmt(by[m]["mean_fleet_s"])) for m in ("independent", "greedy", "optimistic", "ppo", "oracle")], y=545)
        note(curve, "Cards give mean total time per eight-flight fleet.")
        segment(curve, 35)
        table = page(total_ctx, "All five baselines on the same fields", "Seconds per fleet; wind errors in m/s before the last flight.")
        d = ImageDraw.Draw(table)
        d.rounded_rectangle((38, 140, 1242, 590), radius=12, fill=PAPER, outline=RULE)
        xs = (60, 470, 650, 820, 1000)
        for x, name in zip(xs, ("Method", "Fleet time", "Excess", "RMSE before flight 8", "Complete fleets")):
            put(d, x, 156, name, 18, True, TEAL)
        for i, row in enumerate(bundle["summary"]):
            yy = 196 + 48 * i
            d.line((55, yy - 10, 1225, yy - 10), fill=RULE, width=1)
            rm = "N/A" if row["mean_last_preflight_rmse_mps"] is None else f"{row['mean_last_preflight_rmse_mps']:.2f}"
            for x, word in zip(xs, (bundle["labels"][row["method"]], f"{row['mean_fleet_s']:,.1f}", f"{row['mean_fleet_excess_s']:.1f}",
                                    rm, f"{row['complete_fields']}/{row['total_fields']}")):
                put(d, x, yy, word, 21)
        put(d, 39, 600, "Independent and wind-agnostic coincide by construction (empty prior, route fixed at takeoff).", 20, color=MUTED)
        note(table, "Same start, goal, wind and sensor noise for every method.")
        segment(table, 35)
        # 4:30-5:00
        concl = page(total_ctx, "What the paired comparisons show", "Positive seconds favor the second planner. The resampling unit is a whole wind field.")
        d = ImageDraw.Draw(concl)
        shown = [c for c in bundle["comparisons"] if (c["baseline"], c["contender"]) in
                 (("independent", "greedy"), ("greedy", "optimistic"), ("ppo", "greedy"))]
        for i, c in enumerate(shown):
            y = 150 + i * 118
            d.rounded_rectangle((38, y, 1242, y + 104), radius=13, fill=PAPER, outline=RULE)
            put(d, 58, y + 16, bundle["labels"][c["baseline"]] + "  →  " + bundle["labels"][c["contender"]], 23, True)
            put(d, 58, y + 58, "Mean time saved per fleet", 19, color=MUTED)
            put(d, 720, y + 12, f"{c['mean_seconds_saved_per_fleet']:,.1f} s", 34, True, TEAL)
            put(d, 720, y + 64, f"95% paired interval  [{c['ci95_low_s']:.1f}, {c['ci95_high_s']:.1f}] s", 18)
        put(d, 41, 520, "Scope: simulated steady 2-D wind, known noise, GP kernel matched to the generator.", 21, color=MUTED)
        put(d, 41, 556, f"{bundle['fieldCount']} fresh test fields (100–129), protocol frozen before evaluation.", 21, color=MUTED)
        note(concl, "Held-out results. The development pilot is reported separately.")
        segment(concl, 30)

        if total != 300:
            raise AssertionError(f"Storyboard duration was {total} s.")
        entries.append(f"file 'frame{count - 1:05d}.jpg'")
        manifest = folder / "frames.ffconcat"
        manifest.write_text("\n".join(entries) + "\n", encoding="ascii")
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(manifest),
                        "-t", "300", "-vf", "fps=12,format=yuv420p", "-c:v", "libx264", "-threads", "2",
                        "-preset", "veryfast", "-crf", "20", "-an", "-movflags", "+faststart", str(target)], check=True)


def panel_nodes(replay, settings, frame):
    """Node positions as fractions of one cached map image, using that image's own layout.

    Maps with and without a colorbar have different axes boxes, so each panel needs its own
    transform (Codex results review, finding 2).
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.35), dpi=115)
    fig.subplots_adjust(left=.115, bottom=.21, right=.99, top=.99)
    draw_map(ax, replay, frame, "estimate", settings)
    fig.canvas.draw()
    pos = ax.transData.transform(np.asarray(replay["xy"]))
    w, h = fig.canvas.get_width_height()
    pos /= [w, h]
    pos[:, 1] = 1 - pos[:, 1]
    plt.close(fig)
    return pos


def progress(screen, paths, nodes_per_panel, t):
    out = screen.copy()
    d = ImageDraw.Draw(out)
    for x, route, nodes in zip(BOX_X, paths, nodes_per_panel):
        if not route:
            continue
        walk = t * (len(route) - 1)
        i = int(walk)
        a, b = route[i], route[min(i + 1, len(route) - 1)]
        spot = (1 - (walk - i)) * nodes[a] + (walk - i) * nodes[b]
        xx, yy = x + IMG_X + IMG_W * spot[0], IMG_Y + IMG_H * spot[1]
        d.ellipse((xx - 8, yy - 8, xx + 8, yy + 8), fill="#f2ba40", outline=INK, width=3)
    put(d, 1000, 30, "Marker pace is schematic", 15, color=MUTED)
    return out


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    st = build_story(args.input)
    st["run_dir"] = str(args.input).replace("/", "\\")
    meta = json.loads(Path("models/ppo/training_meta.json").read_text(encoding="utf-8"))
    st["ppo_train_fields"] = meta["train_seeds"][1] - meta["train_seeds"][0] + 1
    st["ppo_ckpt_fields"] = meta["selected_checkpoint"]["iteration"] * meta["envs_per_iteration"]
    assert st["greedy"][-1]["prior_sites"] == st["distinct_sites_last"]["greedy"]
    assert st["optimistic"][-1]["prior_sites"] == st["distinct_sites_last"]["optimistic"]
    (args.input / "DEMO_5_MIN.md").write_text(talk(st), encoding="utf-8")
    (args.input / "talk_numbers.json").write_text(json.dumps(
        {k: v for k, v in st.items() if k not in ("greedy", "optimistic")}, indent=2, default=str) + "\n", encoding="utf-8")
    print("wrote", args.input / "DEMO_5_MIN.md")
    if not args.no_video:
        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            parser.error("No ffmpeg: install imageio-ffmpeg or put ffmpeg on PATH.")
        target = args.input / "demo_5min.mp4"
        video(args.input, st, target, ffmpeg)
        print("wrote", target)


if __name__ == "__main__":
    main()
