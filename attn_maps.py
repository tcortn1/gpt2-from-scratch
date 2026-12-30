"""Plot attention maps of a trained GPT-2 checkpoint for one prompt.

Writes two PNGs next to the checkpoint (or into --out):
  attn_last_token.png  where the LAST token looks, for every layer x head (the "fact retrieval" view)
  attn_head.png        the full T x T attention pattern of one head (default: the head that looks
                       hardest from the last token to --subject)

Usage:
    .venv/bin/python attn_maps.py --ckpt lambda_out/run_7000/model_06999.pt \
        --prompt "The Eiffel Tower is located in the city of" --subject " Tower"
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from sample_gpt2 import load_checkpoint, rope

TEXT, TEXT_2 = "#191919", "#666666"
BLUES = "Blues"  # sequential, one hue light -> dark: attention weight is a magnitude


@torch.no_grad()
def run_with_attention(model, idx):
    """Forward pass that also returns every layer's attention weights: list of (n_head, T, T)."""
    tr = model.transformer
    B, T = idx.shape
    x = tr.wte(idx)
    if not model.config.use_rope:
        x = x + tr.wpe(torch.arange(T, device=idx.device))
    mask = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    atts = []
    for block in tr.h:
        a = block.attn
        h = block.ln_1(x)
        q, k, _ = a.c_attn(h).split(a.n_embd, dim=2)
        hs = a.n_embd // a.n_head
        q, k = (t.view(B, T, a.n_head, hs).transpose(1, 2) for t in (q, k))
        if model.config.use_rope:
            q, k = rope(q), rope(k)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        att = F.softmax(att.masked_fill(~mask, float("-inf")), dim=-1)
        atts.append(att[0].cpu().numpy())
        x = block(x)  # the real block (flash attention) moves the residual stream on
    logits = model.lm_head(tr.ln_f(x))
    return atts, logits[0, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lambda_out/run_7000/model_06999.pt")
    ap.add_argument("--prompt", default="The Eiffel Tower is located in the city of")
    ap.add_argument("--subject", default=" Tower", help="token to rank heads by (last-token attention to it)")
    ap.add_argument("--layer", type=int, help="layer for the T x T plot (with --head)")
    ap.add_argument("--head", type=int)
    ap.add_argument("--out", help="output folder (default: next to the checkpoint)")
    args = ap.parse_args()

    model, label = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    # prepend <|endoftext|>: training docs start with it, and heads use it as a "look nowhere" sink
    ids = [enc.eot_token] + enc.encode(args.prompt)
    toks = ["<eot>"] + [enc.decode([i]) for i in ids[1:]]
    atts, last_logits = run_with_attention(model, torch.tensor([ids]))
    n_layer, n_head, T = len(atts), atts[0].shape[0], len(ids)

    probs = F.softmax(last_logits[:50257], dim=-1)
    top = torch.topk(probs, 5)
    print(label)
    print("next-token prediction:", ", ".join(f"{enc.decode([int(i)])!r} {p:.1%}" for p, i in zip(top.values, top.indices)))

    subj_pos = [i for i, t in enumerate(toks) if t == args.subject]
    if not subj_pos:
        raise SystemExit(f"--subject {args.subject!r} is not a token of the prompt; tokens: {toks}")
    s = subj_pos[-1]
    last = np.stack([a[:, -1, :] for a in atts])  # (layer, head, T): attention FROM the last token
    ranked = sorted(((last[l, h, s], l, h) for l in range(n_layer) for h in range(n_head)), reverse=True)[:5]
    print(f"heads where the last token looks most at {args.subject!r} (pos {s}):")
    for w, l, h in ranked:
        print(f"  layer {l:2d} head {h:2d}: {w:.2f}")

    out = Path(args.out) if args.out else Path(args.ckpt).parent
    labels = [repr(t)[1:-1] for t in toks]

    # --- figure 1: last-token attention, one panel per layer (rows = heads, cols = prompt tokens)
    cols = 4
    fig, axes = plt.subplots(math.ceil(n_layer / cols), cols, figsize=(4.2 * cols, 3.6 * math.ceil(n_layer / cols)),
                             facecolor="white", sharex=True, sharey=True)
    for l, ax in enumerate(axes.flat):
        if l >= n_layer:
            ax.axis("off")
            continue
        im = ax.imshow(last[l], cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"layer {l}", fontsize=10, color=TEXT, loc="left")
        ax.set_xticks(range(T), labels, rotation=60, ha="right", fontsize=8, color=TEXT_2)
        ax.set_yticks(range(0, n_head, 2), [f"h{h}" for h in range(0, n_head, 2)], fontsize=8, color=TEXT_2)
        ax.axvline(s, color="#f47230", lw=1, ls="--")  # subject token marker
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.6, label="attention weight")
    fig.suptitle(f"Where the last token {labels[-1]!r} looks, per layer and head  "
                 f"(dashed = subject {args.subject.strip()!r})\n{args.prompt!r}  ->  model predicts "
                 f"{enc.decode([int(top.indices[0])])!r} ({top.values[0]:.0%})",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    p1 = out / "attn_last_token.png"
    fig.savefig(p1, dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: full T x T pattern of one head
    l, h = (args.layer, args.head) if args.layer is not None and args.head is not None else ranked[0][1:]
    fig, ax = plt.subplots(figsize=(7.5, 6.5), facecolor="white")
    im = ax.imshow(atts[l][h], cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(T), labels, rotation=60, ha="right", fontsize=9, color=TEXT_2)
    ax.set_yticks(range(T), labels, fontsize=9, color=TEXT_2)
    ax.set_xlabel("attends to (key)", color=TEXT_2)
    ax.set_ylabel("token doing the looking (query)", color=TEXT_2)
    for i in range(T):  # label only the strong cells, never every one
        for j in range(i + 1):
            if atts[l][h][i, j] >= 0.3:
                v = atts[l][h][i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="attention weight")
    ax.set_title(f"Layer {l}, head {h}: full attention pattern (causal: upper triangle is masked)",
                 loc="left", fontsize=11, color=TEXT)
    p2 = out / "attn_head.png"
    fig.savefig(p2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {p1}\nsaved {p2}")


if __name__ == "__main__":
    main()
