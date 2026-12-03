"""
Downloads and evaluates HellaSwag in Python (from Karpathy's build-nanogpt).

Reference:
  gpt2 (124M):
    - eleuther harness reports acc 28.92%, acc_norm 31.14%
    - this script reports acc 28.59%, acc_norm 29.55%

Usage:
  python -m eval.hellaswag -m gpt2 -d cuda
"""

import json
import os
import requests
import tiktoken
import torch
from torch.nn import functional as F
from tqdm import tqdm

DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "hellaswag_cache")

hellaswags = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}

_ENC = None


def _get_encoder():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("gpt2")
    return _ENC


def download_file(url: str, fname: str, chunk_size: int = 1024):
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(fname, "wb") as file, tqdm(
        desc=os.path.basename(fname),
        total=total,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in resp.iter_content(chunk_size=chunk_size):
            size = file.write(data)
            bar.update(size)


def download(split: str, cache_dir: str = DATA_CACHE_DIR) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    data_url = hellaswags[split]
    data_filename = os.path.join(cache_dir, f"hellaswag_{split}.jsonl")
    if not os.path.exists(data_filename):
        print(f"Downloading {data_url} to {data_filename}...")
        download_file(data_url, data_filename)
    return data_filename


def render_example(example: dict):
    """
    Given the example as a dictionary, render it as three torch tensors:
    - tokens (the tokens of context + completion, of size 4xN)
    - mask (1 in the region of the candidate completion, where we evaluate likelihoods)
    - label (the index of the correct completion, 0..3)
    """
    enc = _get_encoder()
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    data = {
        "label": label,
        "ctx_tokens": None,
        "ending_tokens": [],
    }

    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens
    tok_rows = []
    mask_rows = []
    for end in endings:
        end_tokens = enc.encode(" " + end)  # prepend space for GPT-2 BPE
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
        data["ending_tokens"].append(end_tokens)

    max_len = max(len(row) for row in tok_rows)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, : len(tok_row)] = torch.tensor(tok_row)
        mask[i, : len(mask_row)] = torch.tensor(mask_row)

    return data, tokens, mask, label


def iterate_examples(split: str, cache_dir: str = DATA_CACHE_DIR):
    data_filename = download(split, cache_dir=cache_dir)
    with open(data_filename, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def get_most_likely_row(tokens: torch.Tensor, mask: torch.Tensor, logits: torch.Tensor) -> int:
    """Return index of completion with lowest average cross-entropy loss (length-normalized)."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction="none")
    shift_losses = shift_losses.view(tokens.size(0), -1)

    shift_mask = mask[..., 1:].contiguous()
    masked_shift_losses = shift_losses * shift_mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()


@torch.no_grad()
def evaluate_hellaswag(
    model,
    device: str,
    device_type: str | None = None,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
    cache_dir: str = DATA_CACHE_DIR,
    max_examples: int | None = None,
    use_autocast: bool = True,
    amp_dtype: torch.dtype | None = None,
):
    """
    Evaluate model on HellaSwag validation set (supports DDP sharding across ranks).
    Returns (num_correct_norm, num_total, acc_norm).
    """
    if device_type is None:
        device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if (device_type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    was_training = model.training
    model.eval()

    num_correct_norm = 0
    num_total = 0

    for i, example in enumerate(iterate_examples("val", cache_dir=cache_dir)):
        if max_examples is not None and i >= max_examples:
            break
        if i % ddp_world_size != ddp_rank:
            continue
        _, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)

        if use_autocast and device_type == "cuda":
            with torch.autocast(device_type=device_type, dtype=amp_dtype):
                logits, _ = model(tokens)
        else:
            logits, _ = model(tokens)

        pred_norm = get_most_likely_row(tokens, mask, logits)
        num_total += 1
        num_correct_norm += int(pred_norm == label)

    if ddp_world_size > 1:
        import torch.distributed as dist

        stats = torch.tensor(
            [num_total, num_correct_norm], dtype=torch.long, device=device
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        num_total = int(stats[0].item())
        num_correct_norm = int(stats[1].item())

    if was_training:
        model.train()

    acc_norm = num_correct_norm / max(1, num_total)
    return num_correct_norm, num_total, acc_norm


@torch.no_grad()
def evaluate_hf(model_type: str, device: str):
    from transformers import GPT2LMHeadModel

    torch.set_float32_matmul_precision("high")
    model = GPT2LMHeadModel.from_pretrained(model_type)
    model.eval()
    model.to(device)

    num_correct = 0
    num_correct_norm = 0
    num_total = 0

    for example in iterate_examples("val"):
        data, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)
        logits = model(tokens).logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_tokens = tokens[..., 1:].contiguous()
        shift_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_tokens.view(-1),
            reduction="none",
        ).view(tokens.size(0), -1)
        shift_mask = mask[..., 1:].contiguous()
        masked_shift_losses = shift_losses * shift_mask
        sum_loss = masked_shift_losses.sum(dim=1)
        avg_loss = sum_loss / shift_mask.sum(dim=1)

        pred = sum_loss.argmin().item()
        pred_norm = avg_loss.argmin().item()
        num_total += 1
        num_correct += int(pred == label)
        num_correct_norm += int(pred_norm == label)

    print(
        f"{model_type} | acc: {num_correct}/{num_total}={num_correct/num_total:.4f} | "
        f"acc_norm: {num_correct_norm}/{num_total}={num_correct_norm/num_total:.4f}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", type=str, default="gpt2")
    parser.add_argument(
        "-d", "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    evaluate_hf(args.model_type, args.device)
