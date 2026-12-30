"""GPT-2 model, shared by training, sampling and the analysis scripts.

Based on Karpathy's build-nanogpt, with optional rotary position embeddings (RoPE)
instead of the learned position table.
"""

import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

GPT2_VOCAB = 50257  # real GPT-2 tokens; training pads the vocab to 50304, the extra rows never occur


@dataclass
class GPTConfig:
    block_size: int = 1024  # max sequence length
    vocab_size: int = GPT2_VOCAB  # 50,000 BPE merges + 256 byte tokens + 1 <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    use_rope: bool = False  # True: rotary positions in attention, no learned position table


def rope_tables(T, head_size, device=None):
    """cos and sin of the rotation angle for every position and pair, each of shape (T, head_size / 2)."""
    pair_speed = 1 / 10000 ** (torch.arange(0, head_size, 2, device=device).float() / head_size)
    angles = torch.outer(torch.arange(T, device=device).float(), pair_speed)
    return torch.cos(angles), torch.sin(angles)


def rope(x, cos, sin):
    """Rotary position embedding on x of shape (B, n_head, T, head_size).

    Each (even, odd) pair of numbers is rotated by an angle that grows with the position,
    so the dot product of a query and a key depends only on their distance.
    cos and sin have shape (T, head_size / 2).
    """
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([cos * x_even - sin * x_odd, sin * x_even + cos * x_odd], dim=-1)
    return rotated.flatten(start_dim=-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)  # q, k, v for all heads at once
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.use_rope = config.use_rope
        if self.use_rope:
            # the angles depend only on position and head size: compute them once, not every step.
            # persistent=False keeps them out of checkpoints, and they still move with model.to(device)
            cos, sin = rope_tables(config.block_size, self.head_size)
            self.register_buffer("cos_cached", cos, persistent=False)
            self.register_buffer("sin_cached", sin, persistent=False)

    def heads(self, x):
        """Project x (B, T, C) to queries, keys and values per head, each (B, n_head, T, head_size).

        Queries and keys are rotated by position when RoPE is on. The values carry content, not position.
        """
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.head_size).transpose(1, 2) for t in (q, k, v))
        if self.use_rope:
            if T <= self.cos_cached.size(0):
                cos, sin = self.cos_cached[:T], self.sin_cached[:T]
            else:  # longer than the trained context: only for extrapolation tests (analysis/ctx_length.py)
                cos, sin = rope_tables(T, self.head_size, x.device)
            # cos and sin are float32: cast back so q and k keep the autocast dtype (bf16) of v
            q, k = rope(q, cos, sin).type_as(v), rope(k, cos, sin).type_as(v)
        return q, k, v

    def merge(self, y):
        """Put the head outputs (B, n_head, T, head_size) side by side and project back to (B, T, C)."""
        B, _, T, _ = y.size()
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, self.n_embd))

    def forward(self, x):
        q, k, v = self.heads(x)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # flash attention
        return self.merge(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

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
        if not config.use_rope:  # learned absolute positions; with RoPE the position lives in attention
            modules["wpe"] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5  # residual projections: keep the stream's variance in check
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def embed(self, idx):
        """Token embeddings, plus learned positions when RoPE is off: the start of the residual stream."""
        T = idx.size(1)
        x = self.transformer.wte(idx)
        if not self.config.use_rope:  # the position table has block_size rows; RoPE has no hard limit
            assert T <= self.config.block_size, f"sequence of {T} tokens, block size is {self.config.block_size}"
            x = x + self.transformer.wpe(torch.arange(T, device=idx.device))
        return x

    def forward(self, idx, targets=None):
        x = self.embed(idx)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """OpenAI's GPT-2 weights via Hugging Face, copied into this architecture."""
        from transformers import GPT2LMHeadModel

        shapes = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),  # 124M
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),  # 774M
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M
        }[model_type]
        model = cls(GPTConfig(**shapes))
        sd = model.state_dict()
        sd_hf = GPT2LMHeadModel.from_pretrained(model_type).state_dict()
        keys_hf = [k for k in sd_hf if not k.endswith((".attn.masked_bias", ".attn.bias"))]  # buffers, not weights
        assert len(keys_hf) == len(sd), f"mismatched keys: {len(keys_hf)} != {len(sd)}"
        # OpenAI used Conv1D modules, which store these weights transposed compared to nn.Linear
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        with torch.no_grad():
            for k in keys_hf:
                sd[k].copy_(sd_hf[k].t() if k.endswith(transposed) else sd_hf[k])
        return model

    def configure_optimizers(self, weight_decay, learning_rate, device_type, verbose=True):
        """AdamW with weight decay on the 2D weights (matmuls, embeddings) only, not on biases and LayerNorms."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        use_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
        if verbose:
            print(f"decayed parameter tensors: {len(decay)}, with {sum(p.numel() for p in decay):,} parameters")
            print(f"non-decayed parameter tensors: {len(no_decay)}, with {sum(p.numel() for p in no_decay):,} parameters")
            print(f"using fused AdamW: {use_fused}")
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def load_checkpoint(path, device):
    """Load a checkpoint written by train_gpt2.py. Returns (model on device in eval mode, description)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    label = f"{path}: step {ckpt.get('step')}, val loss {ckpt.get('val_loss', float('nan')):.4f}"
    return model, label


@torch.no_grad()
def generate(model, enc, prompt, n_tokens, num=1, temperature=1.0, top_k=50, seed=42, device="cpu"):
    """Sample num continuations of prompt. temperature 0 is greedy, top_k 0 disables top-k."""
    x = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device).unsqueeze(0).repeat(num, 1)
    rng = torch.Generator(device=device).manual_seed(seed)
    for _ in range(n_tokens):
        logits, _ = model(x[:, -model.config.block_size :])
        logits = logits[:, -1, :GPT2_VOCAB]  # never pick a padding token: tiktoken cannot decode it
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
