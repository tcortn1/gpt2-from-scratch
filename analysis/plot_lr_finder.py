"""Plot a learning rate range test (train_gpt2.py with LR_FINDER=1): smoothed loss against learning rate.

Usage:
    python -m analysis.plot_lr_finder results/logs/lr_finder.txt    # writes lr_finder.png next to the log
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gpt.plotting import COLORS, TEXT, TEXT_2, apply_style, read_log, style_axes

BLUE = COLORS[0]


def ema_smooth(values, beta=0.9):
    """Bias-corrected EMA, the same smoothing the run uses to decide when to stop."""
    ema, out = 0.0, []
    for i, v in enumerate(values, 1):
        ema = beta * ema + (1 - beta) * v
        out.append(ema / (1 - beta**i))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="log.txt of an LR_FINDER=1 run")
    args = ap.parse_args()

    series = read_log(args.log)
    lr_by_step, loss_by_step = dict(series["lr"]), dict(series["train"])
    steps = sorted(lr_by_step.keys() & loss_by_step.keys())
    lr = np.array([lr_by_step[s] for s in steps])
    loss = np.array([loss_by_step[s] for s in steps])
    smooth = ema_smooth(loss)

    i_min = int(np.argmin(smooth))
    # steepest descent: most negative slope of the smoothed loss per log10(lr), before the minimum.
    # the first 10% is skipped: there the drop from random init dominates, not the learning rate
    slope = np.gradient(smooth, np.log10(lr))
    skip = len(lr) // 10
    i_steep = skip + int(np.argmin(slope[skip : i_min + 1]))

    print(f"steps: {len(steps)}, lr {lr[0]:.1e} -> {lr[-1]:.1e}")
    print(f"lowest smoothed loss {smooth[i_min]:.3f} at lr {lr[i_min]:.2e}")
    print(f"steepest descent at lr {lr[i_steep]:.2e}")
    print(f"rule of thumb (min / 10 .. min / 3): {lr[i_min] / 10:.1e} .. {lr[i_min] / 3:.1e}")

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    ax.plot(lr, loss, color=BLUE, alpha=0.2, lw=1)
    ax.plot(lr, smooth, color=BLUE, lw=2)
    ax.set_xscale("log")
    top = min(loss.max(), smooth[0] + 1.0)  # a blow-up would flatten everything else
    ax.set_ylim(smooth[i_min] - 0.3, top)
    for x, txt in ((6e-4, "default 6e-4"), (1.8e-3, "3x = 1.8e-3")):
        ax.axvline(x, color=TEXT_2, lw=1, ls="--")
        ax.text(x, top, f" {txt}", va="top", ha="left", color=TEXT_2, fontsize=9, rotation=90)
    for i, text, offset in ((i_min, f"lowest {smooth[i_min]:.2f} @ {lr[i_min]:.1e}", (8, -14)),
                            (i_steep, f"steepest @ {lr[i_steep]:.1e}", (8, 6))):
        ax.plot(lr[i], smooth[i], "o", ms=8, color=BLUE, mec="white", mew=2)
        ax.annotate(text, (lr[i], smooth[i]), xytext=offset, textcoords="offset points", color=TEXT, fontsize=10)
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("train loss")
    style_axes(ax, "LR range test: smoothed train loss vs learning rate (faint line = raw)")
    fig.tight_layout()
    out = Path(args.log).with_name("lr_finder.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
