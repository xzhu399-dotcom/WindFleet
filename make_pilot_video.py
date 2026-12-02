"""Export a five-minute silent backup for live narration, using the saved pilot results."""

import argparse
import base64
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from windfleet.display import draw_map
from windfleet.model import Settings


BG, PAPER, INK, MUTED = "#edf3f0", "#ffffff", "#122e3b", "#4a6268"
TEAL, BERRY, RULE = "#0a7068", "#a63255", "#ccdad5"
SIZE = (1280, 720)
BOX_X = (38, 649)
IMG_X, IMG_Y, IMG_W, IMG_H = 7, 184, 575, 321


@lru_cache(maxsize=64)
def font(size, bold=False):
    props = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(props), size)


def put(d, x, y, value, size, bold=False, color=INK, max_width=None):
    size_limit = 12
    while max_width and d.textlength(value, font=font(size, bold)) > max_width and size > size_limit:
        size -= 1
    d.text((x, y), value, font=font(size, bold), fill=color, anchor="lt")


def from_uri(uri):
    return Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def page(label, title, subtitle):
    screen = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(screen)
    d.rectangle((0, 0, 1280, 8), fill=TEAL)
    put(d, 38, 28, label, 17, True, TEAL)
    put(d, 38, 56, title, 39, True, max_width=1204)
    put(d, 38, 111, subtitle, 21, color=MUTED, max_width=1204)
    return screen


def metrics(screen, items, y=531):
    d = ImageDraw.Draw(screen)
    cell = 1204 // len(items)
    for index, (name, value) in enumerate(items):
        x = 38 + cell * index
        d.rounded_rectangle((x, y, x + cell - 8, y + 85), radius=10, fill="#dbe9e4")
        put(d, x + 14, y + 12, name, 16, color=MUTED, max_width=cell - 31)
        put(d, x + 14, y + 40, value, 29, True, max_width=cell - 31)


def note(screen, text):
    d = ImageDraw.Draw(screen)
    put(d, 38, 646, text, 21, max_width=1202)


def relative_nodes(replay, settings):
    # Match the axes used in the cached PNGs so the route marker lands on actual nodes.
    fig, ax = plt.subplots(figsize=(6.0, 3.35), dpi=115)
    fig.subplots_adjust(left=.115, bottom=.21, right=.99, top=.99)
    draw_map(ax, replay, replay["frames"]["greedy"][0], "estimate", settings)
    fig.canvas.draw()
    positions = ax.transData.transform(np.asarray(replay["xy"]))
    width, height = fig.canvas.get_width_height()
    positions /= [width, height]
    positions[:, 1] = 1 - positions[:, 1]
    plt.close(fig)
    return positions


def field_page(bundle, label, title, subtitle, panels, metric_list, takeaway):
    screen = page(label, title, subtitle)
    d = ImageDraw.Draw(screen)
    for x, (heading, frame, kind) in zip(BOX_X, panels):
        d.rounded_rectangle((x, 148, x + 590, 513), radius=11, fill=PAPER, outline=RULE)
        put(d, x + 16, 158, heading, 18, True, max_width=556)
        image = from_uri(bundle["images"][frame[kind]]).resize((IMG_W, IMG_H), Image.Resampling.LANCZOS)
        screen.paste(image, (x + IMG_X, IMG_Y))
    metrics(screen, metric_list)
    note(screen, takeaway)
    return screen


def flight_progress(screen, paths, nodes, progress):
    result = screen.copy()
    d = ImageDraw.Draw(result)
    for x, path in zip(BOX_X, paths):
        if not path:
            continue
        walk = progress * (len(path) - 1)
        i = int(walk)
        a, b = path[i], path[min(i + 1, len(path) - 1)]
        spot = (1 - (walk - i)) * nodes[a] + (walk - i) * nodes[b]
        xx, yy = x + IMG_X + IMG_W * spot[0], IMG_Y + IMG_H * spot[1]
        d.ellipse((xx-8, yy-8, xx+8, yy+8), fill="#f2ba40", outline=INK, width=3)
    return result


def export(source, destination, ffmpeg):
    proto = json.loads((source / "protocol.json").read_text(encoding="utf8"))
    replay = json.loads((source / "replay_data.json").read_text(encoding="utf8"))
    html = (source / "demo.html").read_text(encoding="utf8")
    payload = html.split('<script type="application/json" id="bundle">', 1)[1].split("</script>", 1)[0]
    bundle = json.loads(payload)
    settings = Settings(**proto["settings"])
    frames = bundle["frames"]
    count = bundle["flights"]
    if count < 3 or any(f["status"] != "complete" for fs in frames.values() for f in fs):
        raise ValueError("This narrated pilot storyboard requires at least three complete replay flights.")
    context = f"AE 8803    /    {proto['label']}    /    Field {bundle['seed']}"
    total_context = f"AE 8803    /    {proto['label']}    /    {bundle['fieldCount']} paired wind fields"
    nodes = relative_nodes(replay, settings)
    g, o = frames["greedy"], frames["optimistic"]
    oracle = replay["oracle_s"]
    fmt = lambda n: f"{n:,.1f} s"
    overview = lambda f: [("Earlier readings", str(f["prior_n"])), ("Predicted time", fmt(f["predicted_s"])),
                          ("Actual time", fmt(f["actual_s"])), ("Same-field oracle", fmt(oracle))]

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        entries = ["ffconcat version 1.0"]
        image_count = 0
        total_time = 0

        def segment(screen, seconds, paths=None):
            nonlocal image_count, total_time
            steps = seconds * 4 if paths else 1
            for j in range(steps):
                frame = flight_progress(screen, paths, nodes, j / max(steps-1, 1)) if paths else screen
                file = f"frame{image_count:05d}.jpg"
                frame.save(folder / file, quality=93, subsampling=0)
                entries.extend([f"file '{file}'", f"duration {seconds / steps:.4f}"])
                image_count += 1
            total_time += seconds

        first = field_page(bundle, context, "Can one flight shorten the next?", "A fleet makes repeated trips across the same unknown, steady wind field.",
                           [("Estimated wind at takeoff", g[0], "estimate"), ("Uncertainty at takeoff", g[0], "uncertainty")],
                           overview(g[0]), "S and G are fixed. Burgundy marks the route committed at takeoff.")
        segment(first, 15)
        p0 = replay["frames"]["greedy"][0]["path"]
        segment(first, 20, [p0, p0])

        physics = field_page(bundle, context, "Direction changes the time of an edge", "The UAV maintains constant airspeed and compensates for crosswind to hold its track.",
                             [("What the first UAV estimates", g[0], "estimate"), ("True wind and dashed oracle route", g[0], "truth")],
                             [("Edge length", f"{settings.spacing_m:g} m"), ("Airspeed", f"{settings.airspeed_mps:g} m/s"),
                              ("4 m/s tailwind", fmt(settings.spacing_m / (settings.airspeed_mps+4))),
                              ("4 m/s headwind", fmt(settings.spacing_m / (settings.airspeed_mps-4)))],
                             "The two example times assume a uniform wind parallel to the edge.")
        segment(physics, 25)
        physics_actual = field_page(bundle, context, "Score the route on the true field", "The simulator integrates reciprocal ground speed along each directed edge.",
                                    [("Selected route on the estimate", g[0], "estimate"), ("Selected route and oracle on true wind", g[0], "truth")],
                                    overview(g[0]), "The oracle minimizes travel time on this same graph with full wind information.")
        segment(physics_actual, 20, [p0, p0])

        for k, duration in ((1, 24), (2, 16), (count-1, 15)):
            f = g[k]
            update = field_page(bundle, context, f"Greedy sharing at flight {k+1}",
                                "White dots mark previously sampled sites. Nearby observations update both wind components.",
                                [("GP mean and selected route", f, "estimate"), ("Posterior uncertainty", f, "uncertainty")],
                                overview(f), f"{f['visited']} distinct sites sampled earlier. Whole-grid vector RMSE before takeoff is {f['rmse']:.2f} m/s.")
            path = replay["frames"]["greedy"][k]["path"]
            segment(update, duration, [path, path])

        for k, duration, sub in ((1, 30, "Both planners receive the same first-flight observations before choosing these routes."),
                                 (count-1, 30, "By the last flight, each fleet has collected its own history along its earlier routes.")):
            a, b = g[k], o[k]
            comparison = field_page(bundle, context, f"Does exploring pay off?   Flight {k+1}", sub,
                                    [("Greedy sharing", a, "estimate"), ("Uncertainty-aware sharing", b, "estimate")],
                                    [("Greedy actual time", fmt(a["actual_s"])), ("Optimistic actual time", fmt(b["actual_s"])),
                                     ("Greedy wind RMSE", f"{a['rmse']:.2f} m/s"), ("Optimistic wind RMSE", f"{b['rmse']:.2f} m/s")],
                                    "The optimistic planner discounts time on uncertain edges. The simulator charges the realized time.")
            paths = [replay["frames"][key][k]["path"] for key in ("greedy", "optimistic")]
            segment(comparison, duration, paths)

        by_method = {r["method"]: r for r in bundle["summary"]}
        curve_page = page(total_context, "Follow the whole fleet", "Both plots average matched wind fields. The cumulative plot charges every exploratory flight.")
        curve_page.paste(from_uri(bundle["curve"]).resize((1182, 386), Image.Resampling.LANCZOS), (49, 147))
        metrics(curve_page, [(bundle["labels"][key], fmt(by_method[key]["mean_fleet_s"]))
                             for key in ("independent", "greedy", "optimistic", "oracle")], y=545)
        note(curve_page, "Cards give mean total time for a complete fleet.")
        segment(curve_page, 37)

        table_page = page(total_context, "Compare every implemented baseline", "Each row uses the same set of fields. Times are in seconds per fleet and errors in m/s.")
        d = ImageDraw.Draw(table_page)
        d.rounded_rectangle((38, 153, 1242, 565), radius=12, fill=PAPER, outline=RULE)
        xs = (65, 493, 682, 862, 1046)
        for x, name in zip(xs, ("Method", "Fleet time", "Excess", "Final RMSE", "Failed flights")):
            put(d, x, 175, name, 18, True, TEAL)
        for i, row in enumerate(bundle["summary"]):
            yy = 219 + 46 * i
            d.line((60, yy-10, 1217, yy-10), fill=RULE, width=1)
            fields = (bundle["labels"][row["method"]], f"{row['mean_fleet_s']:,.1f}", f"{row['mean_fleet_excess_s']:.1f}",
                      f"{row['mean_last_preflight_rmse_mps']:.2f}", str(row["failures"]))
            for x, word in zip(xs, fields):
                put(d, x, yy, word, 21)
        put(d, 39, 594, "Independent and wind-agnostic produce identical routes with an empty preflight prior.", 21, color=MUTED)
        note(table_page, "PPO is the proposed fifth baseline and is pending in this pilot.")
        segment(table_page, 38)

        conclusion = page(total_context, "What do the paired comparisons tell us?", "Positive seconds saved favor the second planner. Each resampling unit is a complete wind field.")
        d = ImageDraw.Draw(conclusion)
        for i, c in enumerate(bundle["comparisons"]):
            y = 165 + i * 130
            d.rounded_rectangle((38, y, 1242, y+110), radius=13, fill=PAPER, outline=RULE)
            title = bundle["labels"][c["baseline"]] + "  →  " + bundle["labels"][c["contender"]]
            put(d, 58, y+18, title, 23, True)
            put(d, 58, y+61, "Mean time saved per fleet", 19, color=MUTED)
            put(d, 720, y+15, fmt(c["mean_seconds_saved_per_fleet"]), 36, True, TEAL)
            interval = "95% interval unavailable" if c["ci95_low_s"] is None else f"95% paired interval  [{c['ci95_low_s']:.1f}, {c['ci95_high_s']:.1f}] s"
            put(d, 720, y+70, interval, 18)
        put(d, 41, 471, "Scope of this pilot", 24, True)
        put(d, 41, 521, "Steady 2-D wind, bounded wind magnitude, fixed GP hyperparameters.", 22, color=MUTED)
        put(d, 41, 569, "Next, freeze the settings, add PPO and evaluate on fresh fields.", 22, color=MUTED)
        note(conclusion, "The timed replay uses development data. The final class claim should use the held-out comparison.")
        segment(conclusion, 30)

        if total_time != 300:
            raise AssertionError(f"Storyboard duration was {total_time} s.")
        entries.append(f"file 'frame{image_count-1:05d}.jpg'")
        manifest = folder / "frames.ffconcat"
        manifest.write_text("\n".join(entries) + "\n", encoding="ascii")
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(manifest),
                        "-t", "300", "-vf", "fps=12,format=yuv420p", "-c:v", "libx264", "-threads", "2",
                        "-preset", "veryfast", "-crf", "20", "-an", "-movflags", "+faststart", str(destination)],
                       check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/pilot"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        parser.error("The video export needs ffmpeg on PATH. The HTML replay can be opened directly.")
    target = args.out or args.input / "pilot_5min.mp4"
    export(args.input, target, encoder)
    print(target.resolve())
