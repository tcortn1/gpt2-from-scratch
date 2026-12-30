"""Plot an LR range test (train_gpt2.py with LR_FINDER=1): smoothed loss against learning rate.

Usage:
    .venv/bin/python plot_lr_finder.py lambda_out/lr_finder/log.txt     # writes lr_finder.png next to the log
"""

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#257de0"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

log_path = Path(sys.argv[1] if len(sys.argv) > 1 else "lambda_out/lr_finder/log.txt")
series = defaultdict(dict)
for line in log_path.read_text().splitlines():
    step, kind, value = line.split()
    series[kind][int(step)] = float(value)
steps = sorted(set(series["train"]) & set(series["lr"]))
lr = np.array([series["lr"][s] for s in steps])
loss = np.array([series["train"][s] for s in steps])

# bias-corrected EMA, the same smoothing the run uses to decide when to stop
ema, smooth = 0.0, []
for i, l in enumerate(loss, 1):
    ema = 0.9 * ema + 0.1 * l
    smooth.append(ema / (1 - 0.9**i))
smooth = np.array(smooth)

i_min = int(np.argmin(smooth))
# steepest descent: most negative slope of smoothed loss per log10(lr), before the minimum
slope = np.gradient(smooth, np.log10(lr))
skip = len(lr) // 10  # the first steps are dominated by the drop from random init, not by the LR
i_steep = skip + int(np.argmin(slope[skip : i_min + 1]))

print(f"steps: {len(steps)}, lr {lr[0]:.1e} -> {lr[-1]:.1e}")
print(f"lowest smoothed loss {smooth[i_min]:.3f} at lr {lr[i_min]:.2e}")
print(f"steepest descent at lr {lr[i_steep]:.2e}")
print(f"rule of thumb (min / 3 .. min / 10): {lr[i_min] / 10:.1e} .. {lr[i_min] / 3:.1e}")

plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                     "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
ax.plot(lr, loss, color=BLUE, alpha=0.2, lw=1)
ax.plot(lr, smooth, color=BLUE, lw=2)
ax.set_xscale("log")
top = min(loss.max(), smooth[0] + 1.0)  # the blow-up would flatten everything else
ax.set_ylim(smooth[i_min] - 0.3, top)
for x, txt in ((6e-4, "current 6e-4"), (1.8e-3, "3x = 1.8e-3")):
    ax.axvline(x, color=TEXT_2, lw=1, ls="--")
    ax.text(x, top, f" {txt}", va="top", ha="left", color=TEXT_2, fontsize=9, rotation=90)
ax.plot(lr[i_min], smooth[i_min], "o", ms=8, color=BLUE, mec="white", mew=2)
ax.annotate(f"lowest {smooth[i_min]:.2f} @ {lr[i_min]:.1e}", (lr[i_min], smooth[i_min]),
            xytext=(8, -14), textcoords="offset points", color=TEXT, fontsize=10)
ax.plot(lr[i_steep], smooth[i_steep], "o", ms=8, color=BLUE, mec="white", mew=2)
ax.annotate(f"steepest @ {lr[i_steep]:.1e}", (lr[i_steep], smooth[i_steep]),
            xytext=(8, 6), textcoords="offset points", color=TEXT, fontsize=10)
ax.set_xlabel("learning rate (log scale)")
ax.set_ylabel("train loss")
ax.set_title("LR range test: smoothed train loss vs learning rate (faint line = raw)", loc="left",
             fontsize=12, color=TEXT)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = log_path.with_name("lr_finder.png")
fig.savefig(out, dpi=150)
print(f"saved {out}")
