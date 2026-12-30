"""Train GPT-2 124M on FineWeb-Edu, based on Karpathy's build-nanogpt.

Launch:
    python train_gpt2.py                                          # one GPU, mps or cpu
    torchrun --standalone --nproc_per_node=8 train_gpt2.py        # 8 GPUs with DDP

Settings come from environment variables, so the same file runs on a laptop and on a GPU cluster:
    DATA_ROOT     folder with the token shards from fineweb.py (default edu_fineweb10B)
    LOG_DIR       where log.txt and checkpoints go (default log)
    B             micro batch size: 64 fits an 80 GB GPU, use 32 on 40 GB
    ROPE=1        rotary position embeddings instead of the learned position table
    LR_MULT       multiplier on the max learning rate of 6e-4 (min LR stays 10% of it)
    MAX_STEPS     run length (default 19073 steps, which is 10B tokens)
    WARMUP_STEPS  linear warmup before the cosine decay (default 715)
    RESUME        checkpoint to continue from. Weights only: the optimizer starts fresh with a new warmup,
                  and the LR schedule runs from the checkpoint's step to MAX_STEPS
    LR_FINDER=1   learning rate range test: the LR grows exponentially from LR_FINDER_MIN to LR_FINDER_MAX
                  over MAX_STEPS, without evals or checkpoints, and stops once the smoothed loss is 4x its best
"""

import math
import os
import time
from dataclasses import asdict

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from gpt.hellaswag import download as download_hellaswag
from gpt.hellaswag import iterate_examples, render_example
from gpt.model import GPT, GPTConfig, generate

# -----------------------------------------------------------------------------
# settings

DATA_ROOT = os.environ.get("DATA_ROOT", "edu_fineweb10B")
LOG_DIR = os.environ.get("LOG_DIR", "log")
B = int(os.environ.get("B", 64))  # micro batch size
T = 1024  # sequence length
TOTAL_BATCH_SIZE = 524288  # 2**19 tokens per optimizer step (~0.5M, as in GPT-3 small)
USE_ROPE = os.environ.get("ROPE") == "1"
MAX_LR = 6e-4 * float(os.environ.get("LR_MULT", 1))
MIN_LR = MAX_LR * 0.1
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", 715))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 19073))
RESUME = os.environ.get("RESUME")
LR_FINDER = os.environ.get("LR_FINDER") == "1"
LR_FINDER_MIN = float(os.environ.get("LR_FINDER_MIN", 1e-5))
LR_FINDER_MAX = float(os.environ.get("LR_FINDER_MAX", 1e-1))

# eval cadence: val loss is cheap (20 batches), HellaSwag (10k examples) and sampling are not
VAL_EVERY = 250
VAL_STEPS = 20
HELLASWAG_EVERY = 1000
SAMPLE_EVERY = 1000
CHECKPOINT_EVERY = 5000

# -----------------------------------------------------------------------------
# distributed setup. torchrun sets RANK, LOCAL_RANK and WORLD_SIZE

ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    assert torch.cuda.is_available(), "DDP needs CUDA"
    init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
else:
    ddp_rank, ddp_local_rank, ddp_world_size = 0, 0, 1
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
master_process = ddp_rank == 0  # this process does the logging and checkpointing
device_type = "cuda" if device.startswith("cuda") else "cpu"  # for torch.autocast
if master_process:
    print(f"using device: {device}, world size {ddp_world_size}")

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)
torch.set_float32_matmul_precision("high")  # TF32 matmuls on Ampere and newer

# -----------------------------------------------------------------------------
# data


def load_tokens(filename):
    return torch.tensor(np.load(filename).astype(np.int32), dtype=torch.long)


class DataLoaderLite:
    """Reads token shards in order. Each rank takes its own B*T slice of every chunk of B*T*world_size tokens."""

    def __init__(self, B, T, process_rank, num_processes, split):
        assert split in {"train", "val"}
        self.B, self.T = B, T
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.shards = sorted(os.path.join(DATA_ROOT, s) for s in os.listdir(DATA_ROOT) if split in s)
        assert self.shards, f"no shards found for split {split} in {DATA_ROOT}"
        if master_process:
            print(f"found {len(self.shards)} shards for split {split}")
        self.reset()

    def reset(self, shard=0):
        """Start over at the given shard (a resumed run skips the shards it already trained on)."""
        self.current_shard = shard % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)  # inputs
        y = buf[1:].view(B, T)  # targets: the next token at every position
        self.current_position += B * T * self.num_processes
        # move to the next shard if the next batch would run past the end of this one
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y


# -----------------------------------------------------------------------------
# evaluation


def get_most_likely_row(tokens, mask, logits):
    """HellaSwag: return the index of the completion with the lowest average loss over its own tokens."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    losses = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction="none")
    losses = losses.view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous()  # shifted, so it starts at the last prompt token
    avg_loss = (losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()


def all_reduce_sum(value):
    """Sum a Python number over all ranks (no-op without DDP)."""
    if not ddp:
        return value
    t = torch.tensor(value, dtype=torch.long, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.item()


@torch.no_grad()
def val_loss():
    model.eval()
    val_loader.reset()
    loss_accum = torch.zeros((), device=device)
    for _ in range(VAL_STEPS):
        x, y = val_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss_accum += loss.detach() / VAL_STEPS
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    return loss_accum.item()


@torch.no_grad()
def hellaswag_accuracy():
    """Accuracy on the 10,042 HellaSwag val examples, each rank takes every world_size-th example."""
    raw_model.eval()
    correct, total = 0, 0
    for i, example in enumerate(iterate_examples("val")):
        if i % ddp_world_size != ddp_rank:
            continue
        _, tokens, mask, label = render_example(example)
        tokens, mask = tokens.to(device), mask.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, _ = raw_model(tokens)
        correct += int(get_most_likely_row(tokens, mask, logits) == label)
        total += 1
    return all_reduce_sum(correct) / all_reduce_sum(total)


def print_samples(prompt="Hello, I'm a language model,", total_tokens=32, num=4):
    raw_model.eval()
    n_new = total_tokens - len(enc.encode(prompt))
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        texts = generate(raw_model, enc, prompt, n_new, num=num, seed=42 + ddp_rank, device=device)
    for i, text in enumerate(texts):
        print(f"rank {ddp_rank} sample {i}: {text}")


def save_checkpoint(step, loss):
    path = os.path.join(LOG_DIR, f"model_{step:05d}.pt")
    # the config is stored as a plain dict, so the checkpoint loads without any of this code's classes.
    # weights only: to resume exactly you would also need optimizer.state_dict() and the rng states
    torch.save({"model": raw_model.state_dict(), "config": asdict(raw_model.config), "step": step, "val_loss": loss}, path)


def log(line):
    with open(log_file, "a") as f:
        f.write(line + "\n")


# -----------------------------------------------------------------------------
# model, data and optimizer

enc = tiktoken.get_encoding("gpt2")

assert TOTAL_BATCH_SIZE % (B * T * ddp_world_size) == 0, "TOTAL_BATCH_SIZE must be divisible by B * T * world size"
grad_accum_steps = TOTAL_BATCH_SIZE // (B * T * ddp_world_size)
if master_process:
    print(f"total batch size: {TOTAL_BATCH_SIZE} tokens => {grad_accum_steps} gradient accumulation steps")

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="train")
val_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="val")

# fetch the HellaSwag val set on one process first, so 8 ranks don't download it at the same time
if master_process:
    download_hellaswag("val")
if ddp:
    dist.barrier()

# vocab 50304 instead of 50257: a multiple of 128 runs faster on the GPU, the extra rows are never used
model = GPT(GPTConfig(vocab_size=50304, use_rope=USE_ROPE))
if master_process:
    print(f"positions: {'RoPE' if USE_ROPE else 'learned wpe'}")

start_step = 0
if RESUME:
    ckpt = torch.load(RESUME, map_location="cpu", weights_only=True)
    ckpt_config = {"use_rope": False, **ckpt["config"]}  # checkpoints from before the flag are wpe models
    assert ckpt_config == asdict(model.config), f"config mismatch: {ckpt_config} vs {asdict(model.config)}"
    model.load_state_dict(ckpt["model"])
    start_step = ckpt["step"] + 1
    # skip the train shards the checkpoint has already seen (all ranks read the same shard)
    tokens_seen = start_step * TOTAL_BATCH_SIZE
    skip_shards = math.ceil(tokens_seen / len(train_loader.tokens))
    train_loader.reset(shard=skip_shards)
    if master_process:
        print(f"resumed from {RESUME}: step {ckpt['step']}, val loss {ckpt['val_loss']:.4f}")
        print(f"=> continuing at step {start_step}, skipping {skip_shards} train shards ({tokens_seen / 1e9:.2f}B tokens seen)")
    del ckpt
assert MAX_STEPS > start_step, f"MAX_STEPS ({MAX_STEPS}) must be beyond the resumed step ({start_step})"

model.to(device)
# raw_model is the plain, uncompiled GPT and shares its weights with the compiled/DDP model. It is used for
# HellaSwag and sampling (varying shapes would make torch.compile recompile over and over), for the optimizer,
# and for checkpoints (a compiled model's state_dict has "_orig_mod." prefixes)
raw_model = model
if device_type == "cuda":
    model = torch.compile(model)  # ~1.5-2x faster training on GPU
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=MAX_LR, device_type=device_type, verbose=master_process)


def get_lr(step):
    """Linear warmup, then cosine decay to MIN_LR. Runs from start_step (0, or the resume point) to MAX_STEPS."""
    if LR_FINDER:  # exponential sweep instead
        return LR_FINDER_MIN * (LR_FINDER_MAX / LR_FINDER_MIN) ** ((step - start_step) / max(1, MAX_STEPS - start_step - 1))
    it, total = step - start_step, MAX_STEPS - start_step
    if it < WARMUP_STEPS:
        return MAX_LR * (it + 1) / WARMUP_STEPS
    if it > total:
        return MIN_LR
    decay_ratio = (it - WARMUP_STEPS) / (total - WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # goes from 1 to 0
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


os.makedirs(LOG_DIR, exist_ok=True)
log_file = os.path.join(LOG_DIR, "log.txt")
if master_process and not start_step:
    open(log_file, "w").close()  # fresh run: start an empty log (a resumed run appends)

# -----------------------------------------------------------------------------
# training loop

lr_finder_ema, lr_finder_best = 0.0, float("inf")
for step in range(start_step, MAX_STEPS):
    t0 = time.time()
    last_step = step == MAX_STEPS - 1

    if not LR_FINDER and (step % VAL_EVERY == 0 or last_step):
        loss = val_loss()
        if master_process:
            print(f"validation loss: {loss:.4f}")
            log(f"{step} val {loss:.4f}")
            if step > 0 and (step % CHECKPOINT_EVERY == 0 or last_step):
                save_checkpoint(step, loss)

    if not LR_FINDER and (step % HELLASWAG_EVERY == 0 or last_step):
        acc = hellaswag_accuracy()
        if master_process:
            print(f"HellaSwag accuracy: {acc:.4f}")
            log(f"{step} hella {acc:.4f}")

    if not LR_FINDER and ((step > 0 and step % SAMPLE_EVERY == 0) or last_step):  # step 0 would be noise
        print_samples()

    # one optimizer step, accumulated over grad_accum_steps micro batches
    model.train()
    optimizer.zero_grad()
    loss_accum = torch.zeros((), device=device)
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        if ddp:  # only sync gradients across ranks on the last micro step
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        # gradients add up over backward() calls, so scale each micro batch to get the mean, not the sum
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        loss.backward()
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()
    if device_type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU, so the timing is real
    dt = time.time() - t0
    tokens_per_sec = B * T * grad_accum_steps * ddp_world_size / dt
    train_loss = loss_accum.item()
    if master_process:
        print(f"step {step:5d} | loss: {train_loss:.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt * 1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}")
        log(f"{step} train {train_loss:.6f}")
        if LR_FINDER:
            log(f"{step} lr {lr:.6e}")

    if LR_FINDER:
        # loss_accum is all-reduced, so every rank sees the same value and stops at the same step
        n = step - start_step + 1
        lr_finder_ema = 0.9 * lr_finder_ema + 0.1 * train_loss
        smoothed = lr_finder_ema / (1 - 0.9**n)  # bias-corrected EMA
        lr_finder_best = min(lr_finder_best, smoothed)
        if n > 10 and (smoothed > 4 * lr_finder_best or not math.isfinite(smoothed)):
            if master_process:
                print(f"LR finder: loss blew up at lr {lr:.3e} (smoothed {smoothed:.3f}, best {lr_finder_best:.3f}), stopping")
            break

if ddp:
    destroy_process_group()
