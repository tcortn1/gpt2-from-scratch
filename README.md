# gpt2-from-scratch

Reproducing GPT-2 (124M) from scratch by following Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt), then improving the recipe with rotary position embeddings (RoPE) and a tuned learning rate. Everything was trained on rented 8×A100 GPUs on Lambda Cloud, for about $80 of GPU time in total.

## Result

The final model beats OpenAI's GPT-2 124M on validation loss and matches it on HellaSwag, after 7,000 steps (3.7B tokens of FineWeb-Edu).

| model | val loss | HellaSwag | tokens |
|---|---|---|---|
| OpenAI GPT-2 124M | 3.292 | 0.294 | ~100B (WebText) |
| build-nanogpt recipe, 7k steps | 3.246 | 0.279 | 3.7B |
| **RoPE + LR 1.8e-3, 7k steps** | **3.138** | **0.294** | 3.7B |

![Validation loss and HellaSwag for the two 7k runs](results/plots/full_runs.png)

The validation loss is measured on the same FineWeb-Edu validation shard for every run. The GPT-2 reference values are the ones Karpathy uses in build-nanogpt. HellaSwag uses all 10,042 validation examples, so differences below about 0.004 are noise.

## What I added on top of build-nanogpt

1. **Rotary position embeddings** (`ROPE=1`), replacing the learned position table `wpe`.
2. **A learning rate range test** (`LR_FINDER=1`) and a multiplier for the LR schedule (`LR_MULT`).
3. **Resuming from a checkpoint** (`RESUME=...`), including skipping the data shards that were already seen.
4. **Cost guards for Lambda Cloud**: a launch script with a hard time limit and a watchdog on the instance that terminates it when training stops, hangs or never starts.
5. **Interpretability tools**: attention maps, head ablation and a context length test.

## Experiments at 2,000 steps

Each change was first tested in a short run (2,000 steps, 1B tokens, about $12 each) against the same baseline, one change at a time.

| run | val loss | HellaSwag | change vs baseline |
|---|---|---|---|
| baseline (learned `wpe`, LR 6e-4) | 3.674 | 0.257 | |
| RoPE, LR 6e-4 | 3.569 | 0.262 | −0.106 |
| RoPE, LR 1.8e-3 | 3.419 | 0.270 | −0.255 |

![Validation loss and HellaSwag for the three 2k runs](results/plots/rope_lr_2k.png)

The two improvements stack. With both, a 2,000-step run reaches the validation loss that the baseline recipe only reached after about 4,250 steps.

## What I learned implementing RoPE

**The idea.** RoPE splits each query and key vector into pairs of numbers and rotates every pair by an angle that grows with the token's position. Each pair rotates at its own speed. The dot product between a rotated query and a rotated key then depends only on how far apart the two tokens are, not on where they are. I checked this directly: a query at position 5 and a key at position 2 give exactly the same score as a query at position 8 and a key at position 5.

**Mistakes I made along the way**, which are easy to make:

- Applying it to the full embedding of shape (B, T, 768). RoPE belongs inside attention, per head, after the reshape to (B, heads, T, 64). Otherwise the frequencies are computed for a dimension of 768 instead of 64.
- Rotating the values as well. Only queries and keys need positions, because the values carry content.
- Keeping the learned position table next to RoPE. Then the model gets positions twice and the comparison is no longer clean. Removing it also saves 786k parameters.
- Forgetting the dtype under bf16 autocast. `torch.cos` and `torch.sin` return float32, so the rotated queries and keys silently became float32 while the values stayed bf16. Casting back with `.type_as(x)` fixes it.
- Broadcasting the cos and sin table with the wrong shape. A table of shape (T, 1, 32) lines up the sequence length against the number of heads. It happened to work only because both were 12 in my first test.

**Speed.** RoPE made each step 11% slower (374 ms against 336 ms) because cos and sin were recomputed in every layer on every step. They depend only on position and head size, so I now compute them once at init and store them in a non-persistent buffer. That brought the step time down to 358 ms. Most of the remaining overhead comes from the strided even/odd indexing, and the "rotate half" layout that Llama uses would avoid it.

**Longer contexts.** The learned position table simply cannot run past the 1,024 positions it was trained on. RoPE can, but only for a while: the loss stays normal up to about 1,300 tokens and then climbs steadily, reaching 4.65 at position 2,048. The slow-rotating pairs reach angles they never saw during training. Position interpolation (squeezing the positions back into the trained range) is the standard fix.

![Loss per position for RoPE and learned positions](results/plots/ctx_length.png)

## Finding the learning rate

build-nanogpt uses 6e-4, the value from the GPT-3 paper for a model of this size. To check it without paying for many full runs, I ran a learning rate range test: 300 steps on a single A100 at the real batch size of 0.5M tokens, raising the learning rate exponentially from 1e-5 to 1e-1. It cost about $1.

![Learning rate range test](results/plots/lr_finder.png)

What I learned from it:

- **The loss never blew up**, even at 0.1. Gradient clipping at 1.0 caps every update, so the usual "find the point where it explodes" rule has no clear end point.
- **There is a long flat plateau** from about 6e-4 to 1e-2. Every learning rate in that range trains. 6e-4 sits at the very bottom of it.
- **The rule of thumb** (pick one third to one tenth of the learning rate with the lowest loss) suggested 1.2e-3 to 4e-3.
- **A range test gives bounds, not the answer.** A real 2,000-step run at 1.8e-3 (three times the default) confirmed it: validation loss dropped by another 0.15, more than RoPE gave.

## A look inside the model

Using attention maps and head ablation on the prompt "The Eiffel Tower is located in the city of", where the model predicts "Paris" with 20% probability:

- A few heads in the last layers attend from the final token back to "el", the last token of "Eiffel", and not to "Tower". "Eiffel" is the token that identifies the subject.
- Switching off a single one of those heads lowers P(Paris) only a little. Switching off four of them together halves it, and London overtakes Paris. The retrieval is spread over several heads that back each other up.
- The heads that matter most sit in layer 0 and attend to "city". Without them P(Paris) drops from 20% to 3.6%: the model needs to know that a place name is being asked for.

![Attention of one late head](results/plots/attn_head.png)

## Running it

```bash
pip install -r requirements.txt

# 1. tokenize FineWeb-Edu sample-10BT into 100 shards (~19 GB)
python fineweb.py

# 2. train on 8 GPUs
ROPE=1 LR_MULT=3 MAX_STEPS=7000 WARMUP_STEPS=250 \
  torchrun --standalone --nproc_per_node=8 train_gpt2.py

# 3. sample, optionally next to OpenAI's GPT-2
python sample_gpt2.py --ckpt log/model_06999.pt --prompt "In 1969, astronauts" --compare
```

Training settings are read from environment variables:

| variable | default | meaning |
|---|---|---|
| `ROPE` | off | `1` for rotary positions instead of the learned table |
| `LR_MULT` | 1 | multiplier on the max learning rate of 6e-4 |
| `MAX_STEPS` | 19073 | total steps (19,073 steps is 10B tokens) |
| `WARMUP_STEPS` | 715 | linear warmup before cosine decay |
| `B` | 64 | micro batch size (use 32 on 40 GB GPUs) |
| `RESUME` | | checkpoint to continue from |
| `LR_FINDER` | off | `1` for the learning rate range test |
| `DATA_ROOT` | `edu_fineweb10B` | folder with the token shards |
| `LOG_DIR` | `log` | folder for `log.txt` and checkpoints |

The analysis scripts run as modules from the repo root, for example:

```bash
python -m analysis.ablate --ckpt log/model_06999.pt --sweep
python -m analysis.plot_compare wpe=results/logs/wpe_2k.txt rope=results/logs/rope_2k.txt
```

The logit lens is a notebook: [`notebooks/logit_lens.ipynb`](notebooks/logit_lens.ipynb). It reads the checkpoint paths from `CKPT` and `OLD_CKPT`.

## Project structure

```
train_gpt2.py        training: DDP, LR schedule, evals, checkpoints, resume, LR finder
sample_gpt2.py       generate text from a checkpoint or from OpenAI's GPT-2
fineweb.py           download and tokenize FineWeb-Edu into token shards
gpt/
  model.py           the GPT-2 model (learned positions or RoPE), checkpoint loading, sampling
  hellaswag.py       HellaSwag download and rendering
  plotting.py        shared plot style, GPT-2 reference values, log parsing
analysis/            plots, attention maps, head ablation, context length test
notebooks/           logit lens
cloud/               Lambda Cloud launcher, instance guard and setup script
results/             logs and plots of every run
```

Every script imports the model from `gpt/model.py`, so training, sampling and the analysis all run the same code.

## Lambda Cloud tooling

`cloud/lambda.sh` wraps the Lambda Cloud API: list GPU types, launch an instance with a persistent filesystem, push code, open a shell and terminate. Two guards keep a forgotten run from getting expensive:

- `up --max-hours N` starts a watchdog on your own machine that terminates the instance after N hours, whatever happens.
- `guard` starts a watchdog on the instance itself. It terminates the instance when training has stopped for 10 minutes, when the log has not changed for 20 minutes, when training never started within 30 minutes, or at a hard deadline.

```bash
cloud/lambda.sh up gpu_8x_a100_80gb_sxm4 --fs data --max-hours 1.5
cloud/lambda.sh push
cloud/lambda.sh guard 1.25 train_gpt2.py /lambda/nfs/data/log/train.out
cloud/lambda.sh down
```

The API key is read from `LAMBDA_API_KEY` or `~/.config/lambda/api_key` and is never stored in the scripts.

## Cost

| run | GPUs | cost |
|---|---|---|
| tokenizing FineWeb-Edu | 1×A10 | $1.40 |
| baseline, 2k steps | 8×A100 | $12 |
| baseline resumed to 7k | 8×A100 | $16 |
| RoPE, 2k steps | 8×A100 | $12 |
| learning rate range test | 1×A100 | $1 |
| RoPE + LR 1.8e-3, 2k steps | 8×A100 | $12 |
| RoPE + LR 1.8e-3, 7k steps | 8×A100 | $23 |

Throughput was 1.56M tokens per second on 8×A100 (80 GB SXM), against about 2,450 on a MacBook.

## Credits

- [build-nanogpt](https://github.com/karpathy/build-nanogpt) by Andrej Karpathy, MIT license. `train_gpt2.py`, `fineweb.py` and `hellaswag.py` start from his code.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) by Hugging Face.
- [HellaSwag](https://rowanzellers.com/hellaswag/) by Zellers et al., loaded from `Rowan/hellaswag` on Hugging Face.
- RoPE: Su et al., *RoFormer*, 2021. Range test: Smith, *Cyclical Learning Rates*, 2017.
