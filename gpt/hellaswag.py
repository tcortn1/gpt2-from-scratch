"""
HellaSwag eval helpers (after Karpathy's build-nanogpt hellaswag.py).
Data: the Rowan/hellaswag dataset on Hugging Face. The original GitHub download URLs
(rowanz/hellaswag) no longer work: that repository is blocked.

Each example has a context and 4 possible endings; the model should give the
correct ending the lowest average loss.

The val split is downloaded once to HELLASWAG_DIR (default: ./hellaswag next to
this file). Call download("val") on one process before many processes read it.
"""

import json
import os

import tiktoken
import torch

DATA_CACHE_DIR = os.environ.get(
    "HELLASWAG_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hellaswag")
)

HF_DATASET = "Rowan/hellaswag"
HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}  # test has no labels

enc = tiktoken.get_encoding("gpt2")


def download(split):
    """Download the split to DATA_CACHE_DIR if it is not there yet."""
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    fname = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if os.path.exists(fname):
        return fname
    from datasets import load_dataset  # pip install datasets

    print(f"downloading {HF_DATASET} [{HF_SPLITS[split]}] to {fname}")
    ds = load_dataset(HF_DATASET, split=HF_SPLITS[split])
    tmp = fname + ".tmp"
    with open(tmp, "w") as f:
        for ex in ds:
            # same jsonl layout as the original files; HF stores label as a string
            row = {"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])}
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, fname)  # atomic: readers never see a half-written file
    return fname


def render_example(example):
    """
    Given the example as a dictionary, render it as three torch tensors:
    - tokens (the tokens of context + completion, of size 4xN, as there are always 4 candidates)
    - mask (is 1 in the region of the candidate completion, where we evaluate likelihoods)
    - label (the index of the correct completion, which we hope has the highest likelihood)
    """
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    data = {"label": label, "ctx_tokens": None, "ending_tokens": []}

    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens
    tok_rows = []
    mask_rows = []
    for end in endings:
        end_tokens = enc.encode(" " + end)  # prepend " " because GPT-2 tokenizer
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
        data["ending_tokens"].append(end_tokens)

    # have to be careful during the collation because the number of tokens in each row can differ
    max_len = max(len(row) for row in tok_rows)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, : len(tok_row)] = torch.tensor(tok_row)
        mask[i, : len(mask_row)] = torch.tensor(mask_row)

    return data, tokens, mask, label


def iterate_examples(split):
    # there are 10,042 examples in total in val
    fname = download(split)
    with open(fname, "r") as f:
        for line in f:
            yield json.loads(line)
