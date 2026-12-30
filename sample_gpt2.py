"""Generate text from a GPT-2 checkpoint written by train_gpt2.py, independent of the training script.

Usage:
    .venv/bin/python sample_gpt2.py --ckpt lambda_out/model_19072.pt
    .venv/bin/python sample_gpt2.py --ckpt lambda_out/model_19072.pt --prompt "The meaning of life is" --n 100
    .venv/bin/python sample_gpt2.py --hf gpt2                 # OpenAI's GPT-2 124M, for comparison
    .venv/bin/python sample_gpt2.py --ckpt ... --compare      # same prompt and seed: yours vs OpenAI's
"""

import argparse
from dataclasses import dataclass

import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# -----------------------------------------------------------------------------
# Model: the same architecture as train_gpt2.py (copied, because importing train_gpt2 starts training)


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    use_rope: bool = False  # True: rotary positions in attention, no learned wpe


def rope(x, offset=0):
    """Rotary position embedding on (..., T, head_size): rotate each (even, odd) pair by position."""
    T, head_size = x.shape[-2], x.shape[-1]
    pair_speed = 1 / 10000 ** (torch.arange(0, head_size, 2, device=x.device).float() / head_size)
    angles = torch.outer(torch.arange(T, device=x.device).float() + offset, pair_speed)
    c, s = torch.cos(angles), torch.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([c * x_even - s * x_odd, s * x_even + c * x_odd], dim=-1).flatten(start_dim=-2).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.use_rope = config.use_rope

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.use_rope:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        modules = dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        )
        if not config.use_rope:
            modules["wpe"] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

    def forward(self, idx):
        B, T = idx.size()
        x = self.transformer.wte(idx)
        if not self.config.use_rope:
            x = x + self.transformer.wpe(torch.arange(0, T, dtype=torch.long, device=idx.device))
        for block in self.transformer.h:
            x = block(x)
        return self.lm_head(self.transformer.ln_f(x))


def load_checkpoint(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        # checkpoints from before the config was saved as a dict pickle a GPTConfig object;
        # unpickling finds it as __main__.GPTConfig, which this script defines
        ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    config = GPTConfig(**cfg) if isinstance(cfg, dict) else GPTConfig(**vars(cfg))
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    label = f"{path}: step {ckpt.get('step')}, val loss {ckpt.get('val_loss', float('nan')):.4f}"
    return model, label


def load_openai_gpt2(model_type):
    """OpenAI's weights via Hugging Face, copied into the same architecture (as in train_gpt2.py)."""
    from transformers import GPT2LMHeadModel

    shapes = {
        "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
        "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
        "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
        "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),
    }[model_type]
    model = GPT(GPTConfig(vocab_size=50257, block_size=1024, **shapes))
    sd = model.state_dict()
    sd_hf = GPT2LMHeadModel.from_pretrained(model_type).state_dict()
    keys_hf = [k for k in sd_hf if not k.endswith((".attn.masked_bias", ".attn.bias"))]
    assert len(keys_hf) == len(sd), f"mismatched keys: {len(keys_hf)} != {len(sd)}"
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
    with torch.no_grad():
        for k in keys_hf:
            # OpenAI used Conv1D modules: those weights are stored transposed compared to nn.Linear
            sd[k].copy_(sd_hf[k].t() if k.endswith(transposed) else sd_hf[k])
    return model, f"OpenAI {model_type} (Hugging Face weights)"


# -----------------------------------------------------------------------------
# Sampling

GPT2_VOCAB = 50257  # real tokens; train_gpt2.py pads the vocab to 50304, the extra rows are never real tokens


@torch.no_grad()
def generate(model, prompt, enc, n, num, temperature, top_k, device, seed):
    tokens = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device)
    x = tokens.unsqueeze(0).repeat(num, 1)
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(n):
        logits = model(x[:, -model.config.block_size :])[:, -1, :]
        logits = logits[:, :GPT2_VOCAB]  # never sample a padding token: tiktoken can't decode it
        if temperature == 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=rng)
        x = torch.cat((x, nxt), dim=1)
    return [enc.decode(row.tolist()) for row in x]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", help="checkpoint from train_gpt2.py (e.g. lambda_out/model_19072.pt)")
    parser.add_argument("--hf", help="use OpenAI weights instead: gpt2, gpt2-medium, gpt2-large, gpt2-xl")
    parser.add_argument("--compare", action="store_true", help="also sample OpenAI gpt2 with the same prompt and seed")
    parser.add_argument("--prompt", default="Hello, I'm a language model,")
    parser.add_argument("--n", type=int, default=64, help="new tokens per sample")
    parser.add_argument("--num", type=int, default=4, help="number of samples")
    parser.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    parser.add_argument("--top_k", type=int, default=50, help="0 = no top-k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if not (args.ckpt or args.hf):
        parser.error("give --ckpt or --hf")

    enc = tiktoken.get_encoding("gpt2")
    models = []
    if args.ckpt:
        models.append(load_checkpoint(args.ckpt, args.device))
    if args.hf or args.compare:
        models.append(load_openai_gpt2(args.hf or "gpt2"))

    for model, label in models:
        model.to(args.device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {label} ({n_params / 1e6:.0f}M params) ===")
        for i, text in enumerate(
            generate(model, args.prompt, enc, args.n, args.num, args.temperature, args.top_k, args.device, args.seed)
        ):
            print(f"\n[{i}] {text}")


if __name__ == "__main__":
    main()
