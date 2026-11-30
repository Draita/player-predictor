"""Build the README figures and animations from Benchmark2 output.

Usage (from the repository root, after running the benchmark):
    python scripts/make_figures.py

Reads  build/<mode>/<observations>/benchmark.json (+ timeline.json)
Writes docs/results.json and docs/*.png|*.gif

Set PP2_FIGURE_PREFIX=pos- to read build/pos-<mode>/<observations> instead (test runs).

Recording file names are replaced by neutral ids (dev-A, holdout-B, ...), so the
committed summary contains only aggregate metrics.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PREFIX = os.environ.get("PP2_FIGURE_PREFIX", "")
FIG = ROOT / "docs"
FIG.mkdir(parents=True, exist_ok=True)

DATASETS = ["development/dense", "development/sparse", "holdout/dense", "holdout/sparse"]
LABEL = {"development/dense": "Dev · dense", "development/sparse": "Dev · sparse",
         "holdout/dense": "Holdout · dense", "holdout/sparse": "Holdout · sparse"}
# Models shown in the figures, with plain names.
ARMS = {"ORIGINAL": "Rule/technique baseline", "BAYES": "Bayesian counts", "JAHMM": "HMM (Jahmm)",
        "MOA": "Hoeffding tree", "FULL": "Tree + HMM + Bayes", "WIDE": "ARF, 22 actions",
        "RARE": "ARF + rare bonus", "FAST": "ARF, fast splits", "PROTECTED": "PP2 (5-tree ARF)"}
HORIZONS = ["5", "15", "30", "60", "120", "300"]

# Reference categorical palette (validated light-mode steps), gray for baselines.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, BASE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a8a7a2"
COLOR = {"PROTECTED": BLUE, "MOA": ORANGE, "JAHMM": AQUA, "ORIGINAL": BASE}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def run_dir(ds):
    return BUILD / (PREFIX + ds)


def load(ds):
    path = run_dir(ds) / "benchmark.json"
    return json.loads(path.read_text()) if path.exists() else None


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def summarize():
    out = {}
    for ds in DATASETS:
        data = load(ds)
        if not data:
            continue
        sessions = list(data["sessions"].values())
        prefix = "dev" if ds.startswith("dev") else "holdout"
        obs = sum(s["observations"] for s in sessions)
        arms = {}
        for arm in ARMS:
            n = hits = guess = actual = tp = 0
            cpu = 0.0
            for s in sessions:
                v = s["scores"]["1"][arm]
                n += v["n"]; hits += v["actionHits"]; guess += v["actionGuess"]
                actual += v["actionActual"]; tp += v["actionTruePositive"]; cpu += s["cpuMs"][arm]
            p, r = (tp / guess if guess else 0.0), (tp / actual if actual else 0.0)
            horizon = {}
            for h in HORIZONS:
                vi = vh = si = sh = ceil = 0
                for s in sessions:
                    v = s["scores"][h][arm]
                    vi += v["visitIssued"]; vh += v["visitHits"]; si += v["sequenceIssued"]
                    sh += v["sequenceHits"]; ceil += v["ceiling"]
                horizon[h] = {"visitIssued": vi, "visitHits": vh, "visitCeiling": ceil,
                              "sequenceIssued": si, "sequenceHits": sh}
            arms[arm] = {"forecasts": n, "accuracy": hits / n, "eventsIssued": guess, "eventsActual": actual,
                         "truePositives": tp, "precision": p, "recall": r, "f1": f1(p, r),
                         "cpuMs": cpu, "cpuMsPerObservation": cpu / obs, "horizons": horizon}
        base = arms["ORIGINAL"]["cpuMsPerObservation"]
        for a in arms.values():
            a["extraMsPerObservation"] = a["cpuMsPerObservation"] - base
        out[ds] = {"sessions": [f"{prefix}-{chr(65 + i)}" for i in range(len(sessions))],
                   "observations": obs, "secondsOfPlay": obs * (1 if ds.endswith("dense") else 5),
                   "observeMeanMs": sum(s["observeMeanUs"] * s["observations"] for s in sessions) / obs / 1000,
                   "majorityAccuracy": 1 - arms["ORIGINAL"]["eventsActual"] / arms["ORIGINAL"]["forecasts"],
                   "arms": arms}
    (FIG / "results.json").write_text(json.dumps(out, indent=2))
    return out


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_f1(summary):
    order = ["ORIGINAL", "JAHMM", "MOA", "FULL", "FAST", "WIDE", "PROTECTED"]
    fig, axes = plt.subplots(1, len(summary), figsize=(13, 3.8), sharey=True)
    for ax, (ds, s) in zip(axes, summary.items()):
        vals = [s["arms"][a]["f1"] for a in order]
        bars = ax.barh(range(len(order)), vals, height=.62,
                       color=[BLUE if a == "PROTECTED" else BASE for a in order], edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(v + .01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9, color=INK2)
        ax.set_title(LABEL[ds], fontsize=11)
        ax.set_xlim(0, .75); ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(order)), [ARMS[a] for a in order])
    axes[0].invert_yaxis()
    fig.supxlabel("F1 on next-second player actions (break / place / attack / use)", color=INK2, fontsize=10)
    fig.suptitle("Next-second action F1 by model",
                 x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "action_f1.png")


OFFSETS = {"FAST": (8, 4), "WIDE": (-100, 4), "RARE": (8, -12), "PROTECTED": (-40, 10), "JAHMM": (-9, -8),
           "ORIGINAL": (9, -30)}


def groups(points, eps=.004):
    """Merge arms that land on the same spot so their labels do not print over each other."""
    out = []
    for arm, xy in points.items():
        for g in out:
            if all(abs(a - b) <= eps for a, b in zip(points[g[0]], xy)):
                g.append(arm); break
        else:
            out.append([arm])
    return out


def fig_pr(summary):
    s = summary.get("holdout/dense") or next(iter(summary.values()))
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for arm in ARMS:
        a = s["arms"][arm]
        hero = arm == "PROTECTED"
        ax.scatter(a["recall"], a["precision"], s=110 if hero else 60, color=BLUE if hero else BASE,
                   edgecolor=SURFACE, linewidth=2, zorder=3)
    issued = {k: (s["arms"][k]["recall"], s["arms"][k]["precision"]) for k in ARMS if s["arms"][k]["eventsIssued"]}
    for g in groups(issued, eps=.012):
        hero = g[0] == "PROTECTED"
        off = OFFSETS.get(g[0], (7, 4))
        ax.annotate("\n".join(ARMS[k] for k in g), issued[g[0]], xytext=off,
                    ha="right" if len(g) > 1 and off[0] < 0 else "left",
                    textcoords="offset points", fontsize=9, color=INK if hero else INK2,
                    fontweight="bold" if hero else None)
    silent = [ARMS[k] for k, a in s["arms"].items() if not a["eventsIssued"]]
    if silent:
        ax.text(.01, .02, "Never predicted an action:\n" + ", ".join(silent), transform=ax.transAxes,
                fontsize=8, color=INK2)
    ax.set_xlim(0, .6); ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (share of real actions caught)"); ax.set_ylabel("Precision (share of predictions right)")
    ax.set_title("Holdout · dense: precision vs recall, next second")
    save(fig, "precision_recall.png")


COST_OFF = {"RARE": (6, -12), "WIDE": (-100, -14), "PROTECTED": (8, 2), "BAYES": (4, -13), "MOA": (6, -13),
            "FULL": (6, -13), "ORIGINAL": (4, 7), "JAHMM": (4, 7), "FAST": (6, 5)}


def fig_cost(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    names = [d for d in summary]
    ax.bar(range(len(names)), [summary[d]["observeMeanMs"] for d in names], width=.55, color=BLUE,
           edgecolor=SURFACE, linewidth=2)
    for i, d in enumerate(names):
        ax.text(i, summary[d]["observeMeanMs"] + .6, f"{summary[d]['observeMeanMs']:.1f} ms", ha="center",
                fontsize=9, color=INK2)
    ax.set_xticks(range(len(names)), [LABEL[d] for d in names], fontsize=9)
    ax.set_ylim(0, max(summary[d]["observeMeanMs"] for d in names) * 1.2)
    ax.set_ylabel("ms per observation"); ax.grid(axis="x", visible=False)
    ax.set_title("Mean update time (benchmark running all 20 models)")
    ax = axes[1]
    s = summary.get("holdout/dense") or next(iter(summary.values()))
    for arm, name in ARMS.items():
        a = s["arms"][arm]
        hero = arm == "PROTECTED"
        ax.scatter(a["extraMsPerObservation"], a["f1"], s=110 if hero else 60, color=BLUE if hero else BASE,
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        if a["f1"] > 0:
            ax.annotate(name, (a["extraMsPerObservation"], a["f1"]), xytext=COST_OFF.get(arm, (6, 4)),
                        textcoords="offset points", fontsize=8.5, color=INK if hero else INK2)
    zero = [ARMS[k] for k, a in s["arms"].items() if a["f1"] == 0]
    if zero:
        ax.annotate("F1 = 0: " + ", ".join(zero), (0, 0), xytext=(4, 12), textcoords="offset points",
                    fontsize=8, color=INK2)
    ax.margins(x=.12, y=.15)
    ax.set_xlabel("Extra CPU over baseline (ms per observation)"); ax.set_ylabel("Next-second F1")
    ax.set_title("Holdout · dense: what each learner costs")
    fig.tight_layout()
    save(fig, "cost.png")


def fig_horizon(summary):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    for c, (ds, s) in zip(colors, summary.items()):
        hz = s["arms"]["PROTECTED"]["horizons"]
        hs = [h for h in HORIZONS if hz[h]["visitIssued"] >= 5]
        ax.plot(hs, [hz[h]["visitHits"] / hz[h]["visitIssued"] for h in hs], marker="o", markersize=8,
                color=c, label=LABEL[ds], markeredgecolor=SURFACE, markeredgewidth=2)
        ax.plot(hs, [hz[h]["visitCeiling"] / hz[h]["visitIssued"] for h in hs], ls=":", lw=1.5, color=c)
    ax.set_ylim(0, 1); ax.set_xlabel("Forecast horizon (seconds)"); ax.set_ylabel("Share of visit forecasts")
    ax.set_title("Place forecasts: share correct (dotted: best possible re-ranking)")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    save(fig, "place_forecasts.png")


LEGACY = ["none", "action:attack", "action:break", "action:place", "action:use"]
COLOR["PERSIST"] = YELLOW
ARMS_T = {"PERSIST": "Persistence (repeat last second)", **ARMS}
CURVE_ARMS = ["PERSIST", "PROTECTED", "MOA", "ORIGINAL"]


def timelines(ds):
    """Per-session contiguous replay segments (the predictor restarts empty at every recording gap)."""
    path = run_dir(ds) / "timeline.json"
    if not path.exists():
        return None
    out = []
    for rows in json.loads(path.read_text()).values():
        ones = sorted((r for r in rows if r["h"] == 1), key=lambda r: r["tick"])
        segs, prev = [], None
        for r in ones:
            if prev is None or r["tick"] - prev["tick"] != 20:
                segs.append([])
            segs[-1].append(r)
            prev = r
        out.append({"segments": segs, "h30": [r for r in rows if r["h"] == 30],
                    "pos": {r["tick"]: (r["x"], r["z"]) for r in ones}})
    return out


def guess(rows, i, arm):
    if arm == "PERSIST":  # action seen during the previous second: observable only with dense observations
        return rows[i - 1]["actual"] if i else "none"
    p = rows[i][arm]
    return LEGACY[max(range(len(p)), key=p.__getitem__)]


def count(c, g, h):
    c[0] += g != "none" and g == h
    c[1] += g != "none" and g != h
    c[2] += h != "none" and g != h


def prf(c):
    tp, fp, fn = c
    p, r = (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0)
    return p, r, f1(p, r)


def persistence(ds):
    """Persistence vs learners on the next-second action, overall and split by burst situation.

    Position is deliberately not compared: "same cell" and PP2's "new cell visited" answer different
    questions, so either metric scores one side 0 by construction.
    """
    tl = timelines(ds)
    if not tl:
        return None
    arms = ["PERSIST", "PROTECTED", "MOA", "JAHMM", "ORIGINAL"]
    c = {a: [0, 0, 0] for a in arms}
    bursts = {k: {"seconds": 0, "PROTECTED": 0, "PERSIST": 0} for k in SITUATIONS}
    for sess in tl:
        for seg in sess["segments"]:
            for i, row in enumerate(seg):
                for a in arms:
                    count(c[a], guess(seg, i, a), row["actual"])
                if i:
                    b = bursts[situation(seg[i - 1]["actual"], row["actual"])]
                    b["seconds"] += 1
                    for a in ("PROTECTED", "PERSIST"):
                        b[a] += guess(seg, i, a) == row["actual"]
    return {"action": {a: dict(zip(["precision", "recall", "f1"], prf(v))) for a, v in c.items()},
            "bursts": {k: {"seconds": v["seconds"], **{a: v[a] / v["seconds"] if v["seconds"] else 0
                                                      for a in ("PROTECTED", "PERSIST")}}
                       for k, v in bursts.items()}}


SITUATIONS = ["continues", "ends", "starts", "switches", "idle"]


def situation(prev, now):
    if prev == "none":
        return "idle" if now == "none" else "starts"
    if now == "none":
        return "ends"
    return "continues" if now == prev else "switches"


def fig_persistence(results):
    arms = ["PERSIST", "PROTECTED", "MOA"]
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(4.4 * (len(results) + 1), 3.9))
    for ax, (ds, res) in zip(axes, results.items()):
        for k, metric in enumerate(["precision", "recall", "f1"]):
            for j, a in enumerate(arms):
                v, x = res["action"][a][metric], k + (j - 1) * .27
                ax.bar(x, v, width=.25, color=COLOR[a], edgecolor=SURFACE, linewidth=2,
                       label=ARMS_T[a] if k == 0 else None)
                ax.text(x, v + .015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(range(3), ["Precision", "Recall", "F1"]); ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{LABEL[ds]}: next-second action", fontsize=11)
    axes[0].legend(loc="upper right", fontsize=7.5)
    ax = axes[-1]
    res = results.get("development/dense") or next(iter(results.values()))
    kinds = ["continues", "ends", "starts"]
    for j, a in enumerate(["PERSIST", "PROTECTED"]):
        vals = [res["bursts"][k][a] for k in kinds]
        xs = [k + (j - .5) * .36 for k in range(len(kinds))]
        ax.bar(xs, vals, width=.34, color=COLOR[a], edgecolor=SURFACE, linewidth=2, label=ARMS_T[a])
        for x, v in zip(xs, vals):
            ax.text(x, v + .015, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(kinds)), [f"Burst {k}\n({res['bursts'][k]['seconds']} s)" for k in kinds], fontsize=9)
    ax.set_ylim(0, 1.12); ax.grid(axis="x", visible=False); ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("Dev · dense: share right, by situation", fontsize=11)
    fig.suptitle("PP2 vs repeating the last second (every second observed)", x=.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "persistence.png")


def act_prob(row, arm):
    p = row.get(arm)
    return 1 - p[0] if p else 0.0


def learning(rows, arm):
    """Cumulative next-second F1, sampled every 30 s, over one cold-start segment."""
    c, minutes, scores = [0, 0, 0], [], []
    for i, row in enumerate(rows):
        count(c, guess(rows, i, arm), row["actual"])
        if i % 30 == 29:
            minutes.append((i + 1) / 60); scores.append(prf(c)[2])
    return minutes, scores


def fig_learning(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for arm in CURVE_ARMS:
        m, s = learning(rows, arm)
        ax.plot(m, s, color=COLOR[arm], label=ARMS_T[arm])
    ax.set_xlabel("Minutes of play seen (model starts empty)"); ax.set_ylabel("Cumulative next-second F1")
    ax.set_ylim(0, .8); ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax.set_title("Online learning from a cold start (one uninterrupted segment)")
    save(fig, "learning_curve.png")


def anim_learning(rows):
    curves = {arm: learning(rows, arm) for arm in CURVE_ARMS}
    total = len(curves["PROTECTED"][0])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.set_xlim(0, curves["PROTECTED"][0][-1]); ax.set_ylim(0, .8)
    ax.set_xlabel("Minutes of play seen (model starts empty)"); ax.set_ylabel("Cumulative next-second F1")
    ax.set_title("Online learning from a cold start")
    lines = {arm: ax.plot([], [], color=COLOR[arm], label=ARMS_T[arm])[0] for arm in curves}
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    steps = list(range(1, total + 1, max(1, total // 90))) + [total] * 15

    def draw(k):
        for arm, (m, s) in curves.items():
            lines[arm].set_data(m[:k], s[:k])
        return list(lines.values())
    FuncAnimation(fig, draw, frames=steps, blit=True).save(FIG / "learning.gif", writer=PillowWriter(fps=15))
    plt.close(fig)


def anim_forecast(rows, h30):
    """Scrolling replay: player path + the 30 s visit forecast (left), next-second action odds (right)."""
    flips = [int((a["actual"] != "none") != (b["actual"] != "none")) for a, b in zip(rows, rows[1:])]
    start = max(range(0, len(rows) - 200, 10), key=lambda k: sum(flips[k:k + 200]))  # most varied window
    window = rows[start:start + 200]
    xs, zs = [r["x"] + 4 for r in rows], [r["z"] + 4 for r in rows]
    visits = {r["tick"]: r for r in h30 if r.get("PROTECTED")}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ax.set_title("Path and 30 s visit forecast", pad=24); ax.set_xlabel("x (blocks)"); ax.set_ylabel("z (blocks)")
    trail, = ax.plot([], [], color=BASE, lw=1.5)
    me = ax.scatter([], [], s=70, color=INK, zorder=4, label="Player (8-block cell)")
    guess = ax.scatter([], [], s=260, marker="s", facecolor="none", edgecolor=BLUE, linewidth=2.5, zorder=3,
                       label="PP2: likely visited within 30 s")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=.9, frameon=True, edgecolor=GRID)
    bx.set_title("Next-second action odds", pad=24); bx.set_ylim(0, 1.12); bx.set_xlabel("seconds")
    bx.set_ylabel("P(an action next second)")
    lp, = bx.plot([], [], color=BLUE, label=ARMS["PROTECTED"])
    lo, = bx.plot([], [], color=ORANGE, label=ARMS["MOA"])
    ev = bx.scatter([], [], marker="|", s=200, color=INK, label="Real action", zorder=4)
    bx.legend(loc="lower left", fontsize=8, ncol=3, bbox_to_anchor=(0, 1.01), borderaxespad=0)
    pad = 24
    fig.subplots_adjust(left=.07, right=.98, top=.83, bottom=.12, wspace=.22)

    def draw(k):
        i = start + k
        lo_i = max(start, i - 60)
        trail.set_data(xs[max(0, i - 120):i + 1], zs[max(0, i - 120):i + 1])
        me.set_offsets([[xs[i], zs[i]]])
        ax.set_xlim(xs[i] - pad, xs[i] + pad); ax.set_ylim(zs[i] - pad, zs[i] + pad)
        last = [v for t, v in visits.items() if t <= rows[i]["tick"]]
        if last:
            d = last[-1]["PROTECTED"]
            guess.set_offsets([[d[0] + 4, d[1] + 4]])
        t = list(range(lo_i - start, k + 1))
        lp.set_data(t, [act_prob(rows[start + j], "PROTECTED") for j in t])
        lo.set_data(t, [act_prob(rows[start + j], "MOA") for j in t])
        hits = [[j, 1.06] for j in t if rows[start + j]["actual"] != "none"]
        ev.set_offsets(hits if hits else [[float("nan"), float("nan")]])
        bx.set_xlim(max(0, k - 60), max(60, k))
        return trail, me, guess, lp, lo, ev
    visit_ticks = sorted(visits)
    visits = {t: visits[t] for t in visit_ticks}
    FuncAnimation(fig, draw, frames=len(window), blit=False).save(
        FIG / "replay.gif", writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)


CAL_ARMS = ["ORIGINAL", "MOA", "JAHMM", "PROTECTED"]
CAL_DATASETS = ["holdout/dense", "development/dense"]
POS_HORIZONS = ["5", "15", "30", "60", "120", "300"]


def calibration(ds):
    """Brier score and expected calibration error (10 equal bins) of P(any action next second) = 1 - P(none)."""
    path = run_dir(ds) / "timeline.json"
    if not path.exists():
        return None
    rows = [r for session in json.loads(path.read_text()).values() for r in session if r["h"] == 1]
    observed = [r["actual"] != "none" for r in rows]
    out = {}
    for arm in CAL_ARMS:
        pred = [1 - r[arm][0] for r in rows]
        bins = [[] for _ in range(10)]
        for p, y in zip(pred, observed):
            bins[min(9, int(p * 10))].append((p, y))
        n = len(rows)
        ece, reliability = 0.0, []
        for b in filter(None, bins):
            mean_p, mean_y = sum(p for p, _ in b) / len(b), sum(y for _, y in b) / len(b)
            ece += len(b) / n * abs(mean_p - mean_y)
            reliability.append([mean_p, mean_y, len(b)])
        out[arm] = {"brier": sum((p - y) ** 2 for p, y in zip(pred, observed)) / n, "ece": ece,
                    "reliability": reliability}
    return out


def position(ds):
    """Share of scored forecasts where the player is inside the predicted 8x4x8 area h seconds later.

    PP2 = top visit forecast of the default model (a missing forecast counts as a miss); stays put = the
    area the player is in now. Coverage = share of forecasts that name an area at all.
    """
    data = load(ds)
    if not data:
        return None
    out = {}
    for h in POS_HORIZONS:
        n = pp2 = issued = stay = 0
        for s in data["sessions"].values():
            v = s["scores"][h]["PROTECTED"]
            n += v["n"]; pp2 += v["endpointHits"]; issued += v["visitIssued"]; stay += v["stayHits"]
        out[h] = {"trials": n, "pp2": pp2 / n, "pp2Coverage": issued / n, "stays": stay / n}
    return out


def fig_calibration(results):
    fig, axes = plt.subplots(1, len(results), figsize=(5.8 * len(results), 4.8), squeeze=False)
    for ax, (ds, res) in zip(axes[0], results.items()):
        ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color=INK2, label="Perfect calibration")
        for arm in CAL_ARMS:
            rel = res[arm]["reliability"]
            ax.plot([r[0] for r in rel], [r[1] for r in rel], marker="o", markersize=6, color=COLOR[arm],
                    markeredgecolor=SURFACE, label=f"{ARMS[arm]}: Brier {res[arm]['brier']:.3f}, ECE {res[arm]['ece']:.3f}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("Predicted chance of an action next second"); ax.set_ylabel("Observed share of seconds with an action")
        ax.set_title(LABEL[ds], fontsize=11)
        ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Calibration: predicted vs observed chance of an action", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "calibration.png")


def fig_position(results):
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results), 4.2), squeeze=False)
    for ax, (ds, pos) in zip(axes[0], results.items()):
        for j, (key, color, name) in enumerate([("pp2", BLUE, "PP2 (top visit forecast)"),
                                                ("stays", BASE, "Staying put (current area)")]):
            vals = [pos[h][key] for h in POS_HORIZONS]
            xs = [i + (j - .5) * .36 for i in range(len(POS_HORIZONS))]
            ax.bar(xs, vals, width=.34, color=color, edgecolor=SURFACE, linewidth=2, label=name)
            for x, v in zip(xs, vals):
                ax.text(x, v + .012, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(range(len(POS_HORIZONS)), [f"{h} s\nPP2 covers {pos[h]['pp2Coverage']:.0%}" for h in POS_HORIZONS],
                      fontsize=8)
        ax.set_ylim(0, 1.12); ax.grid(axis="x", visible=False)
        ax.set_ylabel("Share inside the predicted 8x4x8 area"); ax.set_xlabel("Seconds ahead")
        ax.set_title(f"{LABEL[ds]}: player inside the area", fontsize=11)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Where the player is h seconds later: PP2 vs staying put", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "position.png")


if __name__ == "__main__":
    if not any((run_dir(ds) / "benchmark.json").exists() for ds in DATASETS):
        raise SystemExit("No benchmark output under build/. Run ./run.ps1 first (see README, Reproduce).")
    summary = summarize()
    fig_f1(summary); fig_pr(summary); fig_cost(summary); fig_horizon(summary)
    pers = {ds: r for ds in ["development/dense", "holdout/dense"] if (r := persistence(ds))}
    if pers:
        for ds, r in pers.items():
            summary[ds]["persistence"] = r
        (FIG / "results.json").write_text(json.dumps(summary, indent=2))
        fig_persistence(pers)
    dense = [ds for ds in CAL_DATASETS if ds in summary]
    for ds in dense:
        summary[ds]["calibration"] = calibration(ds)
        summary[ds]["position"] = position(ds)
    (FIG / "results.json").write_text(json.dumps(summary, indent=2))
    fig_calibration({ds: summary[ds]["calibration"] for ds in dense})
    fig_position({ds: summary[ds]["position"] for ds in dense})
    tl = timelines("development/dense")
    if tl:
        sess = max(tl, key=lambda s: max(map(len, s["segments"])))
        longest = max(sess["segments"], key=len)
        fig_learning(longest); anim_learning(longest); anim_forecast(longest, sess["h30"])
    print("wrote", sorted(p.name for p in FIG.iterdir()))
