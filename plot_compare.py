"""Compare several train_gpt2.py runs: val loss and HellaSwag per step, one line per run.

Usage:
    .venv/bin/python plot_compare.py baseline=lambda_out/run_2000/log.txt rope=lambda_out/run_rope_2000/log.txt
    (writes compare.png in the current folder; --out to change)
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt

# categorical slots in fixed order (validated default palette): a run keeps its color across plots
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read_log(path):
    series = defaultdict(list)
    for line in open(path):
        step, kind, value = line.split()
        series[kind].append((int(step), float(value)))
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/log.txt")
    ap.add_argument("--out", default="compare.png")
    ap.add_argument("--val_ylim", type=float, nargs=2, help="val loss y-range, e.g. 3.1 4.5")
    args = ap.parse_args()
    runs = [(r.split("=", 1)[0], read_log(r.split("=", 1)[1])) for r in args.runs]
    assert len(runs) <= len(COLORS), "too many runs for one chart: facet instead"

    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), facecolor="white")
    for (name, s), color in zip(runs, COLORS):
        for ax, kind, fmt in ((ax1, "val", "{:.3f}"), (ax2, "hella", "{:.3f}")):
            xs, ys = zip(*s[kind])
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
            ax.annotate(f"{name} {fmt.format(ys[-1])}", (xs[-1], ys[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=TEXT, fontsize=10)
    lo, hi = args.val_ylim or (ax1.get_ylim()[0], min(6.0, ax1.get_ylim()[1]))  # step 0 (~11) flattens the rest
    ax1.set_ylim(lo, hi)
    ax1.set_title(f"Validation loss (y-axis clipped at {hi:g})", loc="left", fontsize=12, color=TEXT)
    # OpenAI GPT-2 124M reference (same FineWeb-Edu val shard, HellaSwag val)
    for ax, ref in ((ax1, 3.2924), (ax2, 0.294)):
        ax.axhline(ref, color=TEXT_2, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], ref, f"OpenAI GPT-2 {ref:g} ", ha="right", va="bottom", color=TEXT_2, fontsize=9)
    ax2.axhline(0.25, color=TEXT_2, lw=1, ls=":")
    ax2.text(ax2.get_xlim()[0], 0.2505, " random guessing 0.25", va="bottom", color=TEXT_2, fontsize=9)
    ax2.set_title("HellaSwag accuracy", loc="left", fontsize=12, color=TEXT)
    for ax in (ax1, ax2):
        ax.set_xlabel("step")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.12)
    ax1.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
