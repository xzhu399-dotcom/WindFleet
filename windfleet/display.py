"""Generate the offline classroom replay and two printable fallback figures."""

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

from .experiment import LABELS, MAIN


INK = "#112e3c"
ROUTE = "#a63255"
PALETTE = {"independent": "#53697c", "greedy": "#007f72", "optimistic": "#96436e", "ppo": "#c27c1a"}
WIND = LinearSegmentedColormap.from_list("wind", ["#37789f", "#a0c6d8", "#f5f3e9", "#e9c293", "#be6c45"])
UNCERTAINTY = LinearSegmentedColormap.from_list("uncertainty", ["#f6f5e9", "#a6d6c8", "#459f93", "#146769"])


def draw_map(ax, replay, frame, mode, s):
    xy = np.array(replay["xy"])
    angles = np.deg2rad(30 + 60 * np.arange(6))
    corners = replay["spacing"] / np.sqrt(3) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if (mode == "uncertainty" and frame.get("sd") is None) or (mode == "estimate" and frame.get("mean") is None):
        return draw_unavailable(ax, replay, frame, mode, xy, corners)
    if mode == "uncertainty":
        values = np.array(frame["sd"])
        cmap, norm = UNCERTAINTY, Normalize(0, replay["prior_sd"])
        color_label = "Posterior SD per wind component (m/s)"
    else:
        vectors = np.array(replay["truth"] if mode == "truth" else frame["mean"])
        values = vectors[:, 0]
        bound = s.airspeed_mps * s.max_wind_fraction
        cmap, norm = WIND, Normalize(-bound, bound)
        color_label = "Eastward wind (m/s)"
    collection = PolyCollection(xy[:, None, :] + corners, array=values, cmap=cmap, norm=norm,
                                linewidths=0.4, edgecolors="#ffffff66")
    ax.add_collection(collection)
    if mode != "uncertainty":
        ids = np.flatnonzero((np.arange(len(xy)) // s.cols % 2 == 0)
                             & (np.arange(len(xy)) % s.cols % 2 == 0)
                             & (np.linalg.norm(vectors, axis=1) > 0.12))
        if len(ids):
            ax.quiver(xy[ids, 0], xy[ids, 1], vectors[ids, 0], vectors[ids, 1],
                      angles="xy", scale_units="xy", scale=0.080, width=0.004, color=INK,
                      alpha=0.85, zorder=2)
    if mode == "truth":
        oracle = xy[replay["oracle_path"]]
        ax.plot(*oracle.T, color=INK, lw=2.2, ls=(0, (3, 2)), zorder=3)
    if frame["path"]:
        path = xy[frame["path"]]
        line, = ax.plot(*path.T, lw=2.6, color=ROUTE, solid_capstyle="round", zorder=4)
        line.set_path_effects([effects.Stroke(linewidth=4, foreground="white"), effects.Normal()])
    if frame["prior_sites"] and mode != "truth":
        sites = xy[frame["prior_sites"]]
        ax.scatter(*sites.T, s=11, facecolors="white", edgecolors=INK, linewidths=0.8, zorder=5)
    for key, label in (("start", "S"), ("goal", "G")):
        x, y = xy[replay[key]]
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=8, weight="bold",
                bbox=dict(boxstyle="circle,pad=0.24", fc=INK, ec="white", lw=0.9), zorder=7)
    ax.set(xlim=(xy[:, 0].min()-60, xy[:, 0].max()+60),
           ylim=(xy[:, 1].min()-60, xy[:, 1].max()+60), aspect="equal")
    ax.set_xlabel("East (m)", fontsize=8)
    ax.set_ylabel("North (m)", fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.tick_params(colors="#546b74", labelsize=7, length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = ax.figure.colorbar(collection, ax=ax, orientation="horizontal", fraction=.065, pad=.18,
                             aspect=38, shrink=.65)
    bar.set_label(color_label, fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7, length=2)
    bar.outline.set_visible(False)


def frame_axes(ax, replay, xy):
    for key, label in (("start", "S"), ("goal", "G")):
        x, y = xy[replay[key]]
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=8, weight="bold",
                bbox=dict(boxstyle="circle,pad=0.24", fc=INK, ec="white", lw=0.9), zorder=7)
    ax.set(xlim=(xy[:, 0].min()-60, xy[:, 0].max()+60),
           ylim=(xy[:, 1].min()-60, xy[:, 1].max()+60), aspect="equal")
    ax.set_xlabel("East (m)", fontsize=8)
    ax.set_ylabel("North (m)", fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.tick_params(colors="#546b74", labelsize=7, length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_unavailable(ax, replay, frame, mode, xy, corners):
    """Grey map for a method that produces no wind estimate or no uncertainty."""
    ax.add_collection(PolyCollection(xy[:, None, :] + corners, facecolors="#eceeed",
                                     linewidths=0.4, edgecolors="#ffffff"))
    if frame["path"]:
        line, = ax.plot(*xy[frame["path"]].T, lw=2.6, color=ROUTE, solid_capstyle="round", zorder=4)
        line.set_path_effects([effects.Stroke(linewidth=4, foreground="white"), effects.Normal()])
    if frame["prior_sites"]:
        ax.scatter(*xy[frame["prior_sites"]].T, s=11, facecolors="white", edgecolors=INK, linewidths=0.8, zorder=5)
    frame_axes(ax, replay, xy)
    message = ("No wind map: the policy maps raw readings directly to moves" if mode == "estimate"
               else "No uncertainty estimate for this method")
    ax.figure.text(0.55, 0.06, message, ha="center", va="center", fontsize=9, color="#4a6268")


def png_uri(buf):
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def map_image(replay, frame, mode, settings):
    fig, ax = plt.subplots(figsize=(6.0, 3.35))
    fig.subplots_adjust(left=.115, bottom=.21, right=.99, top=.99)
    draw_map(ax, replay, frame, mode, settings)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, facecolor="white")
    plt.close(fig)
    return png_uri(buf.getvalue())


def quant_figure(rows, flights, seeds, path):
    """Means over all fields. A failed flight enters at its prespecified recovery charge."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.75), layout="constrained")
    shown = [m for m in (*MAIN, "ppo") if any(r["method"] == m for r in rows)]
    for method in shown:
        mine = [row for row in rows if row["method"] == method]
        means, cumulative = [], []
        for k in range(1, flights + 1):
            means.append(np.mean([r["charged_s"] for r in mine if r["flight"] == k]))
            cumulative.append(np.mean([sum(r["charged_s"] - r["oracle_s"] for r in mine
                                           if r["seed"] == seed and r["flight"] <= k) for seed in seeds]))
        for ax, series in zip(axes, (means, cumulative)):
            ax.plot(range(1, flights+1), series, marker="o", markersize=3.8,
                    lw=2.3, label=LABELS[method], color=PALETTE[method],
                    ls="--" if method == "ppo" else "-")
    oracle_times = [r["actual_s"] for r in rows if r["method"] == "oracle" and r["flight"] == 1]
    axes[0].axhline(np.mean(oracle_times), label="Oracle", color="#697c82", ls="--", lw=1.2)
    for ax, title in zip(axes, ("Actual time per flight", "Cumulative excess over oracle")):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, color=INK)
        ax.set_xlabel("Flight number")
        ax.set_ylabel("Seconds")
        ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, fontsize=9, frameon=False)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def write_display(out, replay, s, seeds, flights, rows, summaries, contrasts, study_label, notes=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": INK, "text.color": INK})
    quant = out / "fleet_curves.png"
    quant_figure(rows, flights, seeds, quant)
    k = min(2, flights - 1)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    fig.subplots_adjust(left=.048, right=.992, top=.80, bottom=.20, wspace=.22)
    for ax, mode, title in zip(axes, ("estimate", "uncertainty", "truth"),
                               ("Preflight wind estimate", "Preflight uncertainty", "True wind and oracle path")):
        draw_map(ax, replay, replay["frames"]["greedy"][k], mode, s)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
    fig.suptitle(f"Greedy sharing   /   Field {replay['seed']}   /   Flight {k+1}",
                 y=.975, fontsize=16, weight="bold")
    fig.supxlabel("Burgundy = selected path     Dots = earlier measurement sites     Dashed = oracle path",
                  fontsize=10, y=.018)
    fig.savefig(out / "flight_map.png", dpi=120, facecolor="white")
    plt.close(fig)

    images, lookup, frames = [], {}, {}
    for method, snapshots in replay["frames"].items():
        frames[method] = []
        for f in snapshots:
            frame = {key: f[key] for key in ("prior_n", "actual_s", "predicted_s", "excess_s", "charged_s", "rmse", "status")}
            frame["visited"] = len(f["prior_sites"])
            frame["edges"] = max(len(f["path"]) - 1, 0)
            frame["has_estimate"], frame["has_sd"] = f["mean"] is not None, f["sd"] is not None
            for mode in ("estimate", "uncertainty", "truth"):
                field = f["mean"] if mode == "estimate" else f["sd"] if mode == "uncertainty" else []
                sites = [] if mode == "truth" else f["prior_sites"]
                cache_key = json.dumps([mode, field, sites, f["path"]], separators=(",", ":"))
                if cache_key not in lookup:
                    lookup[cache_key] = len(images)
                    images.append(map_image(replay, f, mode, s))
                frame[mode] = lookup[cache_key]
            frames[method].append(frame)
    payload = {
        "label": study_label, "seed": replay["seed"], "fieldCount": len(seeds), "flights": flights,
        "labels": LABELS, "frames": frames, "images": images, "oracle": replay["oracle_s"],
        "curve": png_uri(quant.read_bytes()), "summary": summaries, "comparisons": contrasts,
        "beta": s.beta, "seeds": list(seeds), "notes": notes or {},
        "pending": [] if any(r["method"] == "ppo" for r in rows) else ["PPO"],
    }
    template = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (out / "demo.html").write_text(template.replace("__WIND_DATA__", data), encoding="utf-8")
