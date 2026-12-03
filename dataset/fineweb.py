"""
FineWeb-Edu dataset downloader and tokenizer for GPT-2 pretraining.

Downloads HuggingFaceFW/fineweb-edu (sample-10BT by default), tokenizes documents
with the GPT-2 tiktoken BPE tokenizer using multiprocessing, and saves shards as
uint16 .npy files:
  - edufineweb_val_000000.npy (first shard)
  - edufineweb_train_000001.npy, ...

Usage:
  python dataset/fineweb.py
  python dataset/fineweb.py --output-dir /data/edu_fineweb10B --max-shards 10
"""

import argparse
import multiprocessing as mp
import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

_ENC = None
_EOT = None


def _init_worker():
    global _ENC, _EOT
    _ENC = tiktoken.get_encoding("gpt2")
    _EOT = _ENC.eot_token  # 50256 (<|endoftext|>)


def tokenize(doc):
    """Tokenize a single document into a uint16 numpy array prefixed by EOT."""
    tokens = [_EOT]
    tokens.extend(_ENC.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (
        tokens_np < 2**16
    ).all(), "token dictionary too large for uint16"
    return tokens_np.astype(np.uint16)


def write_datafile(filename: str, tokens_np: np.ndarray):
    np.save(filename, tokens_np)


def prepare_fineweb(
    output_dir: str,
    remote_name: str = "sample-10BT",
    shard_size: int = int(1e8),
    num_proc: int | None = None,
    max_shards: int | None = None,
    streaming: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)

    print(
        f"Loading HuggingFaceFW/fineweb-edu ({remote_name}) "
        f"[streaming={streaming}] -> {output_dir}"
    )
    fw = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=remote_name,
        split="train",
        streaming=streaming,
    )

    nprocs = num_proc or max(1, (os.cpu_count() or 2) // 2)
    print(f"Tokenizing with {nprocs} worker process(es), shard_size={shard_size:,} tokens")

    shard_index = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
    token_count = 0
    progress_bar = None

    with mp.Pool(nprocs, initializer=_init_worker) as pool:
        for tokens in pool.imap(tokenize, fw, chunksize=16):
            if token_count + len(tokens) < shard_size:
                all_tokens_np[token_count : token_count + len(tokens)] = tokens
                token_count += len(tokens)
                if progress_bar is None:
                    progress_bar = tqdm(
                        total=shard_size, unit="tokens", desc=f"Shard {shard_index}"
                    )
                progress_bar.update(len(tokens))
            else:
                split = "val" if shard_index == 0 else "train"
                filename = os.path.join(
                    output_dir, f"edufineweb_{split}_{shard_index:06d}.npy"
                )
                remainder = shard_size - token_count
                if progress_bar is not None:
                    progress_bar.update(remainder)
                    progress_bar.close()
                    progress_bar = None

                all_tokens_np[token_count : token_count + remainder] = tokens[:remainder]
                write_datafile(filename, all_tokens_np)
                print(f"Wrote {filename} ({shard_size:,} tokens)")
                shard_index += 1

                if max_shards is not None and shard_index >= max_shards:
                    print(f"Reached max_shards={max_shards}; stopping early.")
                    return

                # start next shard with leftover tokens
                leftover = len(tokens) - remainder
                all_tokens_np[0:leftover] = tokens[remainder:]
                token_count = leftover

        # write final partial shard if we haven't hit max_shards
        if token_count != 0 and (max_shards is None or shard_index < max_shards):
            split = "val" if shard_index == 0 else "train"
            filename = os.path.join(
                output_dir, f"edufineweb_{split}_{shard_index:06d}.npy"
            )
            if progress_bar is not None:
                progress_bar.close()
            write_datafile(filename, all_tokens_np[:token_count])
            print(f"Wrote {filename} ({token_count:,} tokens)")


def parse_args():
    parser = argparse.ArgumentParser(description="Download and tokenize FineWeb-Edu")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "edu_fineweb10B"),
        help="Directory to write .npy shards into",
    )
    parser.add_argument(
        "--remote-name",
        type=str,
        default="sample-10BT",
        help="HuggingFaceFW/fineweb-edu subset name (e.g. sample-10BT, sample-100BT)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=int(1e8),
        help="Number of tokens per shard (default: 100,000,000)",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Number of worker processes (default: half of CPU cores)",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help="Optional cap on total shards (useful for fast budget runs, e.g. 10 shards = 1B tokens)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream dataset instead of downloading full parquet files up front (great when using --max-shards)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_fineweb(
        output_dir=args.output_dir,
        remote_name=args.remote_name,
        shard_size=args.shard_size,
        num_proc=args.num_proc,
        max_shards=args.max_shards,
        streaming=args.streaming,
    )
