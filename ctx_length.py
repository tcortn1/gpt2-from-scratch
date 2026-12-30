"""Context length test: how does loss behave beyond the trained context (1024) for RoPE vs learned wpe?

Evaluates held-out FineWeb-Edu tokens (the smoke shards: the first 2000 docs of the dataset, which sit
inside the real val shard, so neither model trained on them).
- mean loss for sequence lengths T = 256 .. 2048
- loss per token position at T = 2048, binned, so you see where it goes wrong

A wpe model has only 1024 position embeddings, so it cannot run past 1024 at all.

Usage:
    .venv/bin/python ctx_length.py wpe=lambda_out/run_2000/model_01999.pt rope=lambda_out/run_rope_2000/model_01999.pt
"""

import argparse
import glob

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from sample_gpt2 import load_checkpoint

COLORS = ["#257de0", "#f47230"]  # categorical slots 1 and 2, same as plot_compare.py
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
TRAIN_T = 1024


@torch.no_grad()
def per_position_loss(model, tokens, T, n_seq, device, stride=None):
    """Mean loss at each position 0..T-1 over n_seq sequences of length T, starting every `stride` tokens."""
    stride = stride or T
    total = torch.zeros(T)
    for i in range(n_seq):
        buf = tokens[i * stride : i * stride + T + 1]
        x, y = buf[:-1][None].to(device), buf[1:][None].to(device)
        logits = model(x)
        total += F.cross_entropy(logits[0].float(), y[0], reduction="none").cpu()
    return total / n_seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=checkpoint.pt")
    ap.add_argument("--n_seq", type=int, default=64, help="sequences per length")
    ap.add_argument("--out", default="lambda_out/ctx_length.png")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    files = sorted(glob.glob("edu_fineweb10B_smoke/*.npy"))
    tokens = torch.tensor(np.concatenate([np.load(f) for f in files]).astype(np.int64))
    max_T = 2048
    assert len(tokens) > args.n_seq * max_T + 1, "not enough held-out tokens"
    print(f"{len(tokens):,} held-out tokens, {args.n_seq} sequences per length, device {device}")

    lengths = [256, 512, 1024, 1536, 2048]
    results = {}
    for name, path in (r.split("=", 1) for r in args.runs):
        model, label = load_checkpoint(path, device)
        model.to(device)  # load_checkpoint builds the model on cpu
        model.eval()
        rope = model.config.use_rope
        print(f"\n{name}: {label} ({'RoPE' if rope else 'learned wpe'})")
        means = {}
        for T in lengths:
            if not rope and T > model.config.block_size:
                means[T] = None
                print(f"  T={T:5d}: n/a (only {model.config.block_size} position embeddings)")
                continue
            pp = per_position_loss(model, tokens, T, args.n_seq, device)
            means[T] = pp.mean().item()
            beyond = f" | positions 0-1023: {pp[:TRAIN_T].mean():.3f}, 1024+: {pp[TRAIN_T:].mean():.3f}" if T > TRAIN_T else ""
            print(f"  T={T:5d}: mean loss {means[T]:.3f}{beyond}")
        # for the plot: the same max_T-long windows for every model (a wpe model sees only their first 1024)
        plot_T = max_T if rope else min(max_T, model.config.block_size)
        results[name] = (per_position_loss(model, tokens, plot_T, args.n_seq, device, stride=max_T), means)

    # --- plot: loss per position (binned), trained length marked
    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    bin_w = 64
    for (name, (pp, _)), color in zip(results.items(), COLORS):
        n = len(pp) // bin_w
        binned = pp[: n * bin_w].view(n, bin_w).mean(1).numpy()
        xs = np.arange(n) * bin_w + bin_w / 2
        ax.plot(xs, binned, color=color, lw=2, label=name)
        ax.annotate(f"{name} {binned[-1]:.2f}", (xs[-1], binned[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=10)
    ax.axvline(TRAIN_T, color=TEXT_2, lw=1, ls="--")
    ax.text(TRAIN_T, ax.get_ylim()[1], " trained context (1024)", va="top", color=TEXT_2, fontsize=9)
    ax.set_xlabel("token position in the sequence")
    ax.set_ylabel(f"loss (mean over {bin_w}-position bins)")
    ax.set_title("Loss per position on held-out text: does the model still work past its trained length?",
                 loc="left", fontsize=12, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center")
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
