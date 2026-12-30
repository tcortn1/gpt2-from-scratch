"""Plot train/val loss and HellaSwag accuracy from a train_gpt2.py log.txt.

Usage:
    .venv/bin/python plot_log.py lambda_out/run_2000/log.txt   # writes log.png next to the log
"""

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# OpenAI GPT-2 124M reference values (from Karpathy's build-nanogpt, same FineWeb-Edu val shard)
GPT2_VAL_LOSS = 3.2924
GPT2_HELLASWAG = 0.294

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

log_path = Path(sys.argv[1] if len(sys.argv) > 1 else "lambda_out/run_2000/log.txt")
series = defaultdict(list)
for line in log_path.read_text().splitlines():
    step, kind, value = line.split()
    series[kind].append((int(step), float(value)))
train, val, hella = (np.array(series[k]) for k in ("train", "val", "hella"))

# smooth the noisy per-step train loss with a centered moving average
w = 25
train_smooth = np.convolve(train[:, 1], np.ones(w) / w, mode="valid")
train_smooth_x = train[w // 2 : w // 2 + len(train_smooth), 0]

plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                     "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white")

# --- loss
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
ax1.set_ylim(2.9, 7.0)  # start is ~10.9; clip so the interesting part is readable
ax1.set_title("Loss (y-axis clipped at 7; step 0 is 10.95)", loc="left", fontsize=12, color=TEXT)
ax1.set_xlabel("step")
ax1.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="train (25-step avg)"),
                    plt.Line2D([], [], color=ORANGE, lw=2, marker="o", label="val")],
           frameon=False, loc="upper right")

# --- hellaswag
ax2.plot(hella[:, 0], hella[:, 1], color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
ax2.axhline(GPT2_HELLASWAG, color=TEXT_2, lw=1, ls="--")
ax2.axhline(0.25, color=TEXT_2, lw=1, ls=":")
ax2.text(hella[-1, 0], GPT2_HELLASWAG + 0.002, f"OpenAI GPT-2 124M  {GPT2_HELLASWAG}", ha="right", va="bottom", color=TEXT_2, fontsize=10)
ax2.text(hella[-1, 0], 0.25 - 0.002, "random guessing  0.25", ha="right", va="top", color=TEXT_2, fontsize=10)
for x, y in hella:
    ax2.annotate(f"{y:.3f}", (x, y), xytext=(0, 10), textcoords="offset points", ha="center", color=TEXT, fontsize=10)
ax2.set_ylim(0.235, 0.31)
ax2.set_title("HellaSwag accuracy", loc="left", fontsize=12, color=TEXT)
ax2.set_xlabel("step")

for ax in (ax1, ax2):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(f"GPT-2 124M, {int(train[-1, 0]) + 1} steps x 0.5M tokens on 8xA100", x=0.01, ha="left", fontsize=13, color=TEXT)
fig.tight_layout()
out = log_path.with_name("log.png")
fig.savefig(out, dpi=150)
print(f"saved {out}")
