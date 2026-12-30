"""Generate text from a checkpoint written by train_gpt2.py, or from OpenAI's GPT-2.

Usage:
    python sample_gpt2.py --ckpt log/model_06999.pt
    python sample_gpt2.py --ckpt log/model_06999.pt --prompt "The meaning of life is" --n 100
    python sample_gpt2.py --hf gpt2                      # OpenAI's GPT-2 124M
    python sample_gpt2.py --ckpt ... --compare           # same prompt and seed: yours next to OpenAI's
"""

import argparse

import tiktoken
import torch

from gpt.model import GPT, generate, load_checkpoint


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", help="checkpoint from train_gpt2.py")
    parser.add_argument("--hf", help="use OpenAI weights instead: gpt2, gpt2-medium, gpt2-large, gpt2-xl")
    parser.add_argument("--compare", action="store_true", help="also sample OpenAI gpt2 with the same prompt and seed")
    parser.add_argument("--prompt", default="Hello, I'm a language model,")
    parser.add_argument("--n", type=int, default=64, help="new tokens per sample")
    parser.add_argument("--num", type=int, default=4, help="number of samples")
    parser.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    parser.add_argument("--top_k", type=int, default=50, help="0 = no top-k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    if not (args.ckpt or args.hf):
        parser.error("give --ckpt or --hf")

    models = []
    if args.ckpt:
        models.append(load_checkpoint(args.ckpt, args.device))
    if args.hf or args.compare:
        name = args.hf or "gpt2"
        models.append((GPT.from_pretrained(name).to(args.device).eval(), f"OpenAI {name} (Hugging Face weights)"))

    enc = tiktoken.get_encoding("gpt2")
    for model, label in models:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {label} ({n_params / 1e6:.0f}M params) ===")
        texts = generate(model, enc, args.prompt, args.n, args.num, args.temperature, args.top_k, args.seed, args.device)
        for i, text in enumerate(texts):
            print(f"\n[{i}] {text}")


if __name__ == "__main__":
    main()
