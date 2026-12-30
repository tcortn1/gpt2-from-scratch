"""Compare train_gpt2.py runs: val loss and HellaSwag per step, one line per run.

Usage:
    python -m analysis.plot_compare baseline=results/logs/wpe_2k.txt rope=results/logs/rope_2k.txt --out compare.png
"""

import argparse

import matplotlib.pyplot as plt

from gpt.plotting import COLORS, GPT2_HELLASWAG, GPT2_VAL_LOSS, TEXT, TEXT_2, apply_style, read_log, style_axes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/log.txt")
    ap.add_argument("--out", default="compare.png")
    ap.add_argument("--val_ylim", type=float, nargs=2, help="val loss y-range, e.g. 3.1 4.5")
    args = ap.parse_args()
    runs = [(name, read_log(path)) for name, path in (r.split("=", 1) for r in args.runs)]
    assert len(runs) <= len(COLORS), "too many runs for one chart: split them over several"

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), facecolor="white")
    for (name, series), color in zip(runs, COLORS):
        for ax, kind in ((ax1, "val"), (ax2, "hella")):
            xs, ys = zip(*series[kind])
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
            ax.annotate(f"{name} {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=TEXT, fontsize=10)

    lo, hi = args.val_ylim or (ax1.get_ylim()[0], min(6.0, ax1.get_ylim()[1]))  # step 0 (~11) flattens the rest
    ax1.set_ylim(lo, hi)
    for ax, ref in ((ax1, GPT2_VAL_LOSS), (ax2, GPT2_HELLASWAG)):
        ax.axhline(ref, color=TEXT_2, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], ref, f"OpenAI GPT-2 {ref:g} ", ha="right", va="bottom", color=TEXT_2, fontsize=9)
    ax2.axhline(0.25, color=TEXT_2, lw=1, ls=":")
    ax2.text(ax2.get_xlim()[0], 0.2505, " random guessing 0.25", va="bottom", color=TEXT_2, fontsize=9)
    style_axes(ax1, f"Validation loss (y-axis clipped at {hi:g})")
    style_axes(ax2, "HellaSwag accuracy")
    for ax in (ax1, ax2):
        ax.set_xlabel("step")
        ax.margins(x=0.12)
    ax1.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
