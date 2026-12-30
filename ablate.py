"""Head ablation: switch off attention heads and see what happens to one next-token probability.

A head is ablated by zeroing its output (its slice of y, before c_proj), at every position.
Then the rest of the network runs as normal.

Usage:
    .venv/bin/python ablate.py --heads 11.5                    # one head
    .venv/bin/python ablate.py --heads 10.7 10.11 11.5 11.7    # several together
    .venv/bin/python ablate.py --sweep                         # every head on its own, ranked
"""

import argparse

import tiktoken
import torch
import torch.nn.functional as F

from sample_gpt2 import load_checkpoint, rope


@torch.no_grad()
def forward_ablated(model, idx, ablate=()):
    """GPT forward pass with the given (layer, head) pairs zeroed. Returns last-position logits."""
    tr = model.transformer
    B, T = idx.shape
    x = tr.wte(idx)
    if not model.config.use_rope:
        x = x + tr.wpe(torch.arange(T, device=idx.device))
    for l, block in enumerate(tr.h):
        a = block.attn
        hs = a.n_embd // a.n_head
        q, k, v = a.c_attn(block.ln_1(x)).split(a.n_embd, dim=2)
        q, k, v = (t.view(B, T, a.n_head, hs).transpose(1, 2) for t in (q, k, v))
        if model.config.use_rope:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, nh, T, hs)
        for al, ah in ablate:
            if al == l:
                y[:, ah] = 0.0
        y = y.transpose(1, 2).contiguous().view(B, T, a.n_embd)
        x = x + a.c_proj(y)
        x = x + block.mlp(block.ln_2(x))
    return model.lm_head(tr.ln_f(x))[0, -1, :50257]


def parse_head(s):
    l, h = s.split(".")
    return int(l), int(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lambda_out/run_7000/model_06999.pt")
    ap.add_argument("--prompt", default="The Eiffel Tower is located in the city of")
    ap.add_argument("--target", default=" Paris")
    ap.add_argument("--heads", nargs="*", default=[], type=parse_head, help="layer.head, e.g. 11.5")
    ap.add_argument("--sweep", action="store_true", help="ablate every head on its own and rank them")
    args = ap.parse_args()

    model, label = load_checkpoint(args.ckpt, "cpu")
    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([[enc.eot_token] + enc.encode(args.prompt)])
    tgt = enc.encode(args.target)
    assert len(tgt) == 1, f"target {args.target!r} is {len(tgt)} tokens; pick a single-token target"
    tgt = tgt[0]

    def report(name, logits):
        p = F.softmax(logits, dim=-1)
        top = torch.topk(p, 4)
        tops = ", ".join(f"{enc.decode([int(i)])!r} {v:.1%}" for v, i in zip(top.values, top.indices))
        rank = int((p > p[tgt]).sum()) + 1
        print(f"{name:<28} P({args.target!r}) = {p[tgt]:6.2%}  rank {rank:<3} | top: {tops}")
        return p[tgt].item()

    print(label)
    print(f"prompt: {args.prompt!r}\n")
    base = report("baseline", forward_ablated(model, idx))
    if args.heads:
        name = "ablate " + " ".join(f"L{l}h{h}" for l, h in args.heads)
        report(name, forward_ablated(model, idx, args.heads))

    if args.sweep:
        cfg = model.config
        results = []
        for l in range(cfg.n_layer):
            for h in range(cfg.n_head):
                p = F.softmax(forward_ablated(model, idx, [(l, h)]), dim=-1)[tgt].item()
                results.append((p - base, l, h, p))
        results.sort()
        print(f"\nsweep: all {len(results)} heads, one at a time. Biggest drops in P({args.target!r}):")
        for d, l, h, p in results[:8]:
            print(f"  L{l:<2}h{h:<2}  {base:.1%} -> {p:.1%}  ({d / base:+.0%})")
        print("biggest increases:")
        for d, l, h, p in results[-3:][::-1]:
            print(f"  L{l:<2}h{h:<2}  {base:.1%} -> {p:.1%}  ({d / base:+.0%})")
        drops = sorted(r[0] for r in results)
        median = drops[len(drops) // 2]
        print(f"median head: {median / base:+.1%}")


if __name__ == "__main__":
    main()
