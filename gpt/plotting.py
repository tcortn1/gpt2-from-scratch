"""Shared colors, reference values and helpers for the plotting scripts."""

from collections import defaultdict

import matplotlib.pyplot as plt

# categorical colors in a fixed order, so a run keeps its color across plots
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# OpenAI GPT-2 124M reference values (from Karpathy's build-nanogpt, same FineWeb-Edu val shard)
GPT2_VAL_LOSS = 3.2924
GPT2_HELLASWAG = 0.294


def read_log(path):
    """Parse a train_gpt2.py log.txt into {kind: [(step, value), ...]}, kind is train, val, hella or lr."""
    series = defaultdict(list)
    with open(path) as f:
        for line in f:
            step, kind, value = line.split()
            series[kind].append((int(step), float(value)))
    return series


def apply_style():
    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})


def style_axes(ax, title=None):
    """Light horizontal grid, no top and right spines, left-aligned title."""
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
