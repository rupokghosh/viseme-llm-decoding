"""Paper figures (vector PDF, no titles) from results/summary.json.

Usage: ../.venv/bin/python make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#191919", "#555555", "#dddddd"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
ORDER = ["libri", "oasst", "pi"]
NAME = {"libri": "Books", "oasst": "Chat", "pi": "Coding"}
COLOR = {"libri": BLUE, "oasst": ORANGE, "pi": AQUA}
MARK = {"libri": "o", "oasst": "s", "pi": "^"}
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "mathtext.fontset": "stix"})


def style(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.6)


def mapping_figure(d):
    order = ["phoneme39", "fine22", "lee13", "lee12", "jeffers12", "jeffers11", "coarse8"]
    labels = ["39\n(phonemes)", "22", "13\n(L&Y)", "12\n(L&Y)", "12\n(J&B)", "11\n(J&B)", "8"]
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    xs = list(range(len(order)))
    for c in ORDER:
        for lm, ls, lw in (("unigram", (0, (3, 2)), 0.9), ("lm", "-", 1.4)):
            pts = {m["map"]: m["wer"] for m in d["maps"] if m["corpus"] == c and (m["lm"] == "unigram") == (lm == "unigram")}
            ys = [pts[m] for m in order]
            ax.plot(xs, ys, color=COLOR[c], linestyle=ls, linewidth=lw, marker=MARK[c], markersize=3.6,
                    markeredgecolor="white", markeredgewidth=0.5,
                    label=f"{NAME[c]}, {'unigram' if lm == 'unigram' else 'LM'}")
    style(ax)
    ax.set_ylim(0, 62)
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Number of viseme classes")
    ax.set_ylabel("WER (%)")
    ax.legend(frameon=False, ncols=2, fontsize=7, loc="upper left", handlelength=2.6, columnspacing=1.0, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_mappings.pdf"))
    plt.close(fig)


def noise_figure(d):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.2), sharey=True)
    series = (("no_ai", MUTED, "D", (0, (3, 2)), "Channel + unigram"), ("noctx", ORANGE, "s", "-", "LM"),
              ("ctx", AQUA, "^", "-", "LM + context"))
    for ax, c in zip(axes, ("oasst", "pi")):
        rs = sorted((r for r in d["noise"] if r["corpus"] == c), key=lambda r: r["noise"])
        xs = [100 * r["noise"] for r in rs]
        for key, color, mk, ls, name in series:
            ax.plot(xs, [r[key] for r in rs], color=color, linestyle=ls, linewidth=1.3, marker=mk, markersize=3.6,
                    markeredgecolor="white", markeredgewidth=0.5, label=name)
        style(ax)
        ax.set_ylim(0, 60)
        ax.set_xlim(-1.5, 21.5)
        ax.set_xticks([0, 5, 10, 20])
        ax.set_title(f"{NAME[c]} prompts", fontsize=8, pad=3)
        ax.set_xlabel("Viseme substitution rate (%)")
    axes[0].set_ylabel("WER (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.4, labelspacing=0.3)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig_noise.pdf"))
    plt.close(fig)


def pipeline_figure():
    """Method overview for one sentence. The example values come from running the decoder on
    "fix the bug" (lee13 mapping, general lexicon, Qwen2.5-0.5B, beam 24, coding header)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    W, H = 7.16, 2.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    FILL, TINT = "#f4f5f7", "#e6f0fc"

    def box(x, y, w, h, text, face=FILL, edge=MUTED, size=7.5, dashed=False, **kw):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", facecolor=face,
                                    edgecolor=edge, linewidth=0.6, linestyle=(0, (3, 2)) if dashed else "-"))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=size, **kw)

    def arrow(x0, y0, x1, y1, dashed=False):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, linewidth=0.6, color=MUTED,
                                     linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))

    gap = 0.17
    widths = [0.66, 0.86, 0.92, 1.92, 1.06, 0.66]
    xs, x = [], (W - sum(widths) - gap * (len(widths) - 1)) / 2
    for w in widths:
        xs.append(x)
        x += w + gap
    heads = [("Reference text", "one word per row"), ("Phonemes", "CMUdict"), ("Viseme key", "13-class mapping"),
             ("Homophene set", "lexicon of 49,240 words"), ("Language model", "Qwen2.5-0.5B"), ("Output", "one word per key")]
    for (t, sub), x0, w in zip(heads, xs, widths):
        ax.text(x0 + w / 2, 2.03, t, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x0 + w / 2, 1.89, sub, ha="center", va="center", fontsize=7, color=MUTED)
    # the two halves of the experiment
    for a, b, label in ((0, 2, "Simulated error-free visual front end (no video)"), (3, 5, "Decoder")):
        x0, x1 = xs[a], xs[b] + widths[b]
        ax.plot([x0, x0, x1, x1], [2.20, 2.25, 2.25, 2.20], color=MUTED, linewidth=0.6)
        ax.text((x0 + x1) / 2, 2.36, label, ha="center", va="center", fontsize=8, fontstyle="italic")
    rows = [("fix", "f ih k s", "5  7  3  2", r"field, feels, $\mathbf{fix}$, filled, ...  (13)"),
            ("the", "dh ah", "2  10", r"$\mathbf{the}$, to, de, du, ...  (7)"),
            ("bug", "b ah g", "1  10  3", r"been, $\mathbf{bug}$, buck, mug, ...  (14)")]
    ys, bh = [1.58, 1.20, 0.82], 0.28
    for (word, ph, key, hom), y in zip(rows, ys):
        for i, text in enumerate((word, ph, key, hom)):
            box(xs[i], y, widths[i], bh, text)
            if i:
                arrow(xs[i - 1] + widths[i - 1], y, xs[i], y)
        arrow(xs[3] + widths[3], y, xs[4], y)
        arrow(xs[4] + widths[4], y, xs[5], y)
        box(xs[5], y, widths[5], bh, word, face="white", fontweight="bold")
    top, bot = ys[0] + bh / 2, ys[-1] - bh / 2
    box(xs[4], (top + bot) / 2, widths[4], top - bot, "", face=TINT, edge=BLUE)
    for j, line in enumerate(("scores word", "sequences", "by beam search", "(width 24)")):  # even line spacing
        ax.text(xs[4] + widths[4] / 2, (top + bot) / 2 + (1.5 - j) * 0.135, line, ha="center", va="center", fontsize=7.5)
    # inputs and baseline below the main row
    yb = 0.27
    cx = xs[4] + widths[4] / 2
    box(xs[4] - 0.25, yb, widths[4] + widths[5] + gap + 0.25, 0.34,
        "header with three example lines\n+ optional context (previous reply)", size=7, linespacing=1.2)
    arrow(cx, yb + 0.17, cx, bot)
    ux = xs[3] + 0.62
    box(xs[1], yb, xs[3] + 0.38 - xs[1], 0.34, "Unigram baseline: most frequent word of each set\n"
        r"$\rightarrow$  field  the  been", size=7, dashed=True, linespacing=1.2)
    ax.plot([ux, ux], [bot, yb], color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
    arrow(ux, yb, xs[3] + 0.38, yb, dashed=True)
    fig.savefig(os.path.join(OUT, "fig_pipeline.pdf"))
    fig.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=200)  # for the README
    plt.close(fig)


if __name__ == "__main__":
    data = json.load(open(os.path.join(HERE, "..", "results", "summary.json")))
    mapping_figure(data)
    noise_figure(data)
    pipeline_figure()
    print("figures written to", OUT)
