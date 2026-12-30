"""Head ablation: switch off attention heads and see what happens to one next-token probability.

A head is ablated by zeroing its output (its slice of the attention output, before c_proj) at every position.
The rest of the network runs as normal.

Usage:
    python -m analysis.ablate --ckpt log/model_06999.pt --heads 11.5                    # one head
    python -m analysis.ablate --ckpt log/model_06999.pt --heads 10.7 10.11 11.5 11.7    # several together
    python -m analysis.ablate --ckpt log/model_06999.pt --sweep                         # every head on its own, ranked
"""

import argparse

import tiktoken
import torch
import torch.nn.functional as F

from gpt.model import GPT2_VOCAB, load_checkpoint


@torch.no_grad()
def forward_ablated(model, idx, ablate=()):
    """GPT forward pass with the given (layer, head) pairs zeroed. Returns the last position's logits."""
    x = model.embed(idx)
    for layer, block in enumerate(model.transformer.h):
        attn = block.attn
        y = F.scaled_dot_product_attention(*attn.heads(block.ln_1(x)), is_causal=True)  # (B, n_head, T, hs)
        for ablated_layer, head in ablate:
            if ablated_layer == layer:
                y[:, head] = 0.0
        x = x + attn.merge(y)
        x = x + block.mlp(block.ln_2(x))
    return model.lm_head(model.transformer.ln_f(x))[0, -1, :GPT2_VOCAB]


def parse_head(s):
    layer, head = s.split(".")
    return int(layer), int(head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint from train_gpt2.py")
    ap.add_argument("--prompt", default="The Eiffel Tower is located in the city of")
    ap.add_argument("--target", default=" Paris")
    ap.add_argument("--heads", nargs="*", default=[], type=parse_head, help="layer.head, e.g. 11.5")
    ap.add_argument("--sweep", action="store_true", help="ablate every head on its own and rank them")
    args = ap.parse_args()

    model, label = load_checkpoint(args.ckpt, "cpu")
    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([[enc.eot_token] + enc.encode(args.prompt)])
    target = enc.encode(args.target)
    assert len(target) == 1, f"target {args.target!r} is {len(target)} tokens; pick a single-token target"
    target = target[0]

    def report(name, logits):
        p = F.softmax(logits, dim=-1)
        top = torch.topk(p, 4)
        tops = ", ".join(f"{enc.decode([int(i)])!r} {v:.1%}" for v, i in zip(top.values, top.indices))
        rank = int((p > p[target]).sum()) + 1
        print(f"{name:<28} P({args.target!r}) = {p[target]:6.2%}  rank {rank:<3} | top: {tops}")
        return p[target].item()

    print(label)
    print(f"prompt: {args.prompt!r}\n")
    base = report("baseline", forward_ablated(model, idx))
    if args.heads:
        report("ablate " + " ".join(f"L{l}h{h}" for l, h in args.heads), forward_ablated(model, idx, args.heads))

    if args.sweep:
        results = []
        for layer in range(model.config.n_layer):
            for head in range(model.config.n_head):
                p = F.softmax(forward_ablated(model, idx, [(layer, head)]), dim=-1)[target].item()
                results.append((p - base, layer, head, p))
        results.sort()
        print(f"\nsweep: all {len(results)} heads, one at a time. Biggest drops in P({args.target!r}):")
        for d, layer, head, p in results[:8]:
            print(f"  L{layer:<2}h{head:<2}  {base:.1%} -> {p:.1%}  ({d / base:+.0%})")
        print("biggest increases:")
        for d, layer, head, p in results[-3:][::-1]:
            print(f"  L{layer:<2}h{head:<2}  {base:.1%} -> {p:.1%}  ({d / base:+.0%})")
        print(f"median head: {results[len(results) // 2][0] / base:+.1%}")


if __name__ == "__main__":
    main()
