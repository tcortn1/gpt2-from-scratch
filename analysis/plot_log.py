"""Plot train/val loss and HellaSwag accuracy of one train_gpt2.py run.

Usage:
    python -m analysis.plot_log results/logs/rope_lr3_7k.txt    # writes rope_lr3_7k.png next to the log
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gpt.plotting import COLORS, GPT2_HELLASWAG, GPT2_VAL_LOSS, TEXT, TEXT_2, apply_style, read_log, style_axes

BLUE, ORANGE = COLORS[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="log.txt written by train_gpt2.py")
    ap.add_argument("--smooth", type=int, default=25, help="moving average window for the train loss")
    args = ap.parse_args()

    series = read_log(args.log)
    train, val, hella = (np.array(series[k]) for k in ("train", "val", "hella"))
    w = args.smooth
    train_smooth = np.convolve(train[:, 1], np.ones(w) / w, mode="valid")  # centered moving average
    train_smooth_x = train[w // 2 : w // 2 + len(train_smooth), 0]

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white")

    ax1.plot(train[:, 0], train[:, 1], color=BLUE, alpha=0.18, lw=1)
    ax1.plot(train_smooth_x, train_smooth, color=BLUE, lw=2)
    ax1.plot(val[:, 0], val[:, 1], color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2)
    ax1.axhline(GPT2_VAL_LOSS, color=TEXT_2, lw=1, ls="--")
    ax1.text(train[-1, 0], GPT2_VAL_LOSS - 0.08, f"OpenAI GPT-2 124M  {GPT2_VAL_LOSS:.2f}",
             ha="right", va="top", color=TEXT_2, fontsize=10)
    ax1.annotate(f"train {train_smooth[-1]:.2f}", (train_smooth_x[-1], train_smooth[-1]),
                 xytext=(6, 10), textcoords="offset points", color=TEXT, fontsize=10)
    ax1.annotate(f"val {val[-1, 1]:.3f}", (val[-1, 0], val[-1, 1]),
                 xytext=(6, -14), textcoords="offset points", color=TEXT, fontsize=10)
    ax1.set_ylim(2.9, 7.0)  # step 0 is ~10.9: clip so the interesting part is readable
    ax1.set_xlabel("step")
    ax1.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label=f"train ({w}-step avg)"),
                        plt.Line2D([], [], color=ORANGE, lw=2, marker="o", label="val")],
               frameon=False, loc="upper right")
    style_axes(ax1, "Loss (y-axis clipped at 7)")

    ax2.plot(hella[:, 0], hella[:, 1], color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
    ax2.axhline(GPT2_HELLASWAG, color=TEXT_2, lw=1, ls="--")
    ax2.axhline(0.25, color=TEXT_2, lw=1, ls=":")
    ax2.text(hella[-1, 0], GPT2_HELLASWAG + 0.002, f"OpenAI GPT-2 124M  {GPT2_HELLASWAG}",
             ha="right", va="bottom", color=TEXT_2, fontsize=10)
    ax2.text(hella[-1, 0], 0.25 - 0.002, "random guessing  0.25", ha="right", va="top", color=TEXT_2, fontsize=10)
    for x, y in hella:
        ax2.annotate(f"{y:.3f}", (x, y), xytext=(0, 10), textcoords="offset points", ha="center", color=TEXT, fontsize=10)
    ax2.set_ylim(0.235, 0.31)
    ax2.set_xlabel("step")
    style_axes(ax2, "HellaSwag accuracy")

    fig.suptitle(f"GPT-2 124M, {int(train[-1, 0]) + 1} steps x 0.5M tokens", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    out = Path(args.log).with_suffix(".png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
