"""Draw the README figures from results/.

Run: uv run --no-project --with numpy --with matplotlib python figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).parent
ROOT = HERE.parent
for f in (ROOT / "paper").glob("*.otf"):
    font_manager.fontManager.addfont(f)
CREAM, INK, SOFT, LINE = "#F5EBD7", "#222222", "#6B655B", "#DED5C4"
BLUE, ORANGE, GREY = "#00A6C8", "#F04438", "#B9AF9E"
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 13, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "figure.facecolor": CREAM, "axes.facecolor": CREAM})
FIVE = list("ABCDE")


def math(name):
    d = json.loads((ROOT / f"results/{name}.json").read_text())["conditions"]
    return {k: np.array(list(map(int, v["correct"])), float) for k, v in d.items()}


def avg(x, names):
    return np.mean([x[k] for k in names], 0)


def randoms(x):
    return [k for k in x if k.startswith("random_")]


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(HERE / name, dpi=200)
    plt.close(fig)


def idea():
    fig, ax = plt.subplots(figsize=(9, 3.1))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 90); ax.set_ylim(0, 31); ax.axis("off")
    rng = np.random.default_rng(3)
    picked = np.zeros((4, 10), bool)
    for row in picked:
        row[rng.choice(10, 2, replace=False)] = True
    for x0, title, note, kind in ((4, "Earlier model", "better at math", "e"), (34, "Final model", "better at long inputs", "f"), (64, "Edited model", "final model + 1 in 5 earlier units", "m")):
        for r in range(4):
            for c in range(10):
                old = kind == "e" or (kind == "m" and picked[r, c])
                faded = kind == "e" and not picked[r, c]
                ax.add_patch(Rectangle((x0 + c * 2.2, 9 + r * 3.2), 1.8, 2.6, color=ORANGE if old else BLUE, alpha=.28 if faded else 1, lw=0))
        ax.text(x0 + 10.8, 25.4, title, ha="center", weight="bold", fontsize=15)
        ax.text(x0 + 10.8, 4.6, note, ha="center", color=SOFT, fontsize=12)
    ax.text(30, 15, "+", ha="center", va="center", fontsize=24, color=SOFT)
    ax.add_patch(FancyArrowPatch((57.6, 15), (62.6, 15), arrowstyle="-|>", mutation_scale=18, color=SOFT, lw=1.8))
    save(fig, "idea.png")


def recovery():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    fig.subplots_adjust(left=.2, right=.96, top=.84, bottom=.05, wspace=.16)
    for j, (ax, size, name) in enumerate(zip(axs, ("1.4B model", "2.7B model"), ("gsm8k_1.4b_l4", "gsm8k_2.7b_a100"))):
        x = math(name)
        v = [100 * avg(x, k).mean() for k in (["earlier"], ["final"], randoms(x), FIVE)]
        clean(ax)
        ax.barh(range(4), v, height=.62, color=[GREY, GREY, BLUE, ORANGE])
        for i, q in enumerate(v):
            ax.text(q + 1.2, i, f"{q:.1f}%", va="center", weight="bold" if i == 3 else "regular")
        ax.set_ylim(3.55, -.55); ax.set_xlim(0, 88); ax.set_xticks([])
        ax.set_yticks(range(4), ["Earlier model", "Final model", "Random units", "Chosen units"] if j == 0 else [""] * 4)
        ax.tick_params(axis="y", labelsize=13, labelcolor=INK, pad=6)
        ax.set_title(size, loc="left", weight="bold", fontsize=15, pad=8)
    save(fig, "recovery.png")


def exchange():
    x = math("gsm8k_1.4b_l4")
    e, f = x["earlier"], x["final"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.75))
    fig.subplots_adjust(left=.16, right=.96, top=.7, bottom=.06, wspace=.16)
    for j, (ax, title, m, word) in enumerate(zip(axs, ("Lost answers that came back", "New answers that survived"), ((e == 1) & (f == 0), (e == 0) & (f == 1)), ("only the earlier model solved", "only the final model solved"))):
        v = [100 * avg(x, k)[m].mean() for k in (randoms(x), FIVE)]
        clean(ax)
        ax.barh(range(2), [100, 100], height=.56, color=LINE)
        ax.barh(range(2), v, height=.56, color=[BLUE, ORANGE])
        for i, q in enumerate(v):
            ax.text(q - 2, i, f"{q:.0f}%", va="center", ha="right", color="white", weight="bold", fontsize=15)
        ax.set_ylim(1.5, -.5); ax.set_xlim(0, 100); ax.set_xticks([])
        ax.set_yticks(range(2), ["Random units", "Chosen units"] if j == 0 else [""] * 2)
        ax.tick_params(axis="y", labelsize=13, labelcolor=INK, pad=6)
        ax.text(0, 1.27, title, transform=ax.transAxes, weight="bold", fontsize=15)
        ax.text(0, 1.08, f"of {int(m.sum())} problems {word}", transform=ax.transAxes, color=SOFT, fontsize=12)
    save(fig, "exchange.png")


def mixing():
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    fig.subplots_adjust(left=.1, right=.97, top=.89, bottom=.15, wspace=.1)
    shares = [("final", "Final model"), ("mix_10", "10%"), ("mix_25", "25%"), ("mix_40", "40%"), ("mix_50", "50%"), ("earlier", "Earlier model")]
    # label offsets in points, so that neighbouring labels do not collide
    offs = {"1.4b": [(24, 14), (20, 7), (20, 7), (-4, 13), (4, 13), (0, 28)], "2.7b": [(46, 0), (22, 3), (12, 13), (-8, 13), (0, 13), (4, 28)]}
    for ax, size in zip(axs, ("1.4b", "2.7b")):
        x = math(f"gsm8k_{size}_a100")
        s = json.loads((ROOT / f"results/long_{size}.json").read_text())["passkey_math_62k"]["scores"]
        px = [100 * x[k].mean() for k, _ in shares]; py = [100 * np.mean(s[k]) for k, _ in shares]
        sx, sy = 100 * avg(x, FIVE).mean(), 100 * avg({k: np.array(v, float) for k, v in s.items()}, FIVE).mean()
        clean(ax); ax.set_axisbelow(True); ax.grid(color=LINE, lw=.8)
        ax.plot(px[:5], py[:5], color=BLUE, lw=2, alpha=.45)
        ax.plot(px, py, "o", color=BLUE, ms=9, mec=CREAM, mew=1.2, clip_on=False, zorder=3)
        for a, b, (_, t), o in zip(px, py, shares, offs[size]):
            ax.annotate(t, (a, b), o, textcoords="offset points", ha="center", va="center", color="#007C96", fontsize=11.5)
        ax.plot(sx, sy, "D", color=ORANGE, ms=12, mec=CREAM, mew=1.2, zorder=4)
        ax.annotate("Chosen units", (sx, sy), (0, 16), textcoords="offset points", ha="center", weight="bold", color="#C9301F", fontsize=13)
        lo = 48 if size == "1.4b" else 66.5
        ax.set_xlim(lo, lo + (13 if size == "1.4b" else 9)); ax.set_ylim(-4, 106); ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.set_xticks(range(50, 61, 2) if size == "1.4b" else range(68, 75, 2))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_title(size.upper() + " model", loc="left", weight="bold", fontsize=15, pad=10)
        ax.set_xlabel("Math problems solved")
    axs[0].set_ylabel("Codes found in 62,000 tokens")
    save(fig, "mixing.png")


idea(); recovery(); exchange(); mixing()