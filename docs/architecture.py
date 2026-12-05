"""Draws docs/architecture.png, the case study's diagram.

    uv run --with matplotlib docs/architecture.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("architecture.png")
W, H = 1340, 745
INK, MUTED, LINE = "#1a1a1a", "#555555", "#c9c7bd"
BLUE_EDGE, BLUE_FILL = "#2f7bd9", "#e8f0fb"
plt.rcParams["font.family"] = ["Noto Sans", "Liberation Sans", "DejaVu Sans"]

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def box(x, y, w, h, title, sub, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14",
                                linewidth=2.2 if accent else 1.6,
                                edgecolor=BLUE_EDGE if accent else LINE,
                                facecolor=BLUE_FILL if accent else "white"))
    ax.text(x + w / 2, y + h * 0.36, title, ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.68, sub, ha="center", va="center", fontsize=12.5, color=MUTED)
    return x, y, w, h


def arrow(points):
    """A line through `points` with an arrowhead at the last one."""
    xs, ys = zip(*points, strict=True)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=LINE, linewidth=1.6, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=LINE, linewidth=1.6))


def label(y, text):
    ax.text(43, y, text, fontsize=13.5, color=MUTED, va="center")


ax.text(43, 50, "Answers come from wiki chunks plus parsed facts, on one local model",
        fontsize=18, fontweight="bold", color=INK, va="center")

# Build once, offline
label(110, "Build once, offline")
row1 = [("Wiki HTML", "4,107 pages, saved"), ("extract.py", "HTML to Markdown"),
        ("chunk.py", "17,256 chunks"), ("index.py, facts.py", "vectors, BM25, facts")]
w1, gap1, y1, h1 = 283, 42, 135, 100
b1 = [box(43 + i * (w1 + gap1), y1, w1, h1, *t) for i, t in enumerate(row1)]
for a, b in zip(b1, b1[1:], strict=False):
    arrow([(a[0] + a[2], y1 + h1 / 2), (b[0], y1 + h1 / 2)])

# Answer a question
label(322, "Answer a question")
row2 = [("Question", "CLI, API or dashboard", False), ("search.py", "hybrid, dedup, boosts", False),
        ("Fact sources", "infobox facts first", True), ("Agent (default)", "what is still missing?", True),
        ("Qwen3.5-9B", "cited answer, Ollama", False)]
w2, y2, h2 = 222, 345, 100
gap2 = (W - 2 * 43 - 5 * w2) / 4
b2 = [box(43 + i * (w2 + gap2), y2, w2, h2, t, s, acc) for i, (t, s, acc) in enumerate(row2)]
for a, b in zip(b2, b2[1:], strict=False):
    arrow([(a[0] + a[2], y2 + h2 / 2), (b[0], y2 + h2 / 2)])
# index -> search and facts
src_x = b1[3][0] + b1[3][2] / 2
mid_y = 282
ax.plot([src_x, src_x], [y1 + h1, mid_y], color=LINE, linewidth=1.6)
xs = [b2[1][0] + w2 / 2, b2[2][0] + w2 / 2]
ax.plot([min(xs), src_x], [mid_y, mid_y], color=LINE, linewidth=1.6)
for x in xs:
    arrow([(x, mid_y), (x, y2)])
# the agent's loop back to search
agent_x, search_x, loop_y = b2[3][0] + w2 / 2, b2[1][0] + w2 / 2, 478
ax.plot([agent_x, agent_x], [y2 + h2, loop_y], color=BLUE_EDGE, linewidth=1.6)
ax.plot([agent_x, search_x], [loop_y, loop_y], color=BLUE_EDGE, linewidth=1.6)
ax.annotate("", xy=(search_x, y2 + h2), xytext=(search_x, loop_y),
            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=BLUE_EDGE, linewidth=1.6))
ax.text((agent_x + search_x) / 2, loop_y + 18,
        "searches again for what's missing, keeps the on-topic excerpts (≤ 10 tool calls)",
        ha="center", va="center", fontsize=11.5, color=BLUE_EDGE)

# Use and measure
label(580, "Use and measure")
y3, h3 = 604, 100
b3 = [box(43, y3, 600, h3, "Answer + support signals",
          "status, cited sources, links to crafting trees, closest pages if not found"),
      box(700, y3, 601, h3, "Evaluation", "eval, judge, citecheck, compare: 141 + 34 multi-hop questions")]
model_x, split_y = b2[4][0] + w2 / 2, 545
ax.plot([model_x, model_x], [y2 + h2, split_y], color=LINE, linewidth=1.6)
tops = [b[0] + b[2] / 2 for b in b3]
ax.plot([min(tops), max(tops + [model_x])], [split_y, split_y], color=LINE, linewidth=1.6)
for x in tops:
    arrow([(x, split_y), (x, y3)])

fig.savefig(OUT, dpi=150, facecolor="white")
print(f"wrote {OUT}")
