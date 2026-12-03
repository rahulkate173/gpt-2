"""
GPT-2 (124M) Pretraining Script (Single GPU, Multi-GPU DDP, or CPU smoke test).

Examples:
  # Quick local smoke test on Tiny Shakespeare:
  python train_gpt2.py --dataset shakespeare --max-steps 20 --batch-size 4 --seq-len 128 --total-batch-size 512 --no-compile --hellaswag-interval 0 --val-interval 10 --sample-interval 10 --save-interval 20

  # Full FineWeb-Edu 10B token pretraining with 8 GPUs (DDP):
  torchrun --standalone --nproc_per_node=8 train_gpt2.py --data-dir dataset/edu_fineweb10B --log-dir log --resume
"""

import argparse
from contextlib import nullcontext
import math
import os
import signal
import time

from dotenv import load_dotenv
import tiktoken
import torch
import torch.distributed as dist
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from dataset.dataloader import DataLoaderLite
from eval.hellaswag import evaluate_hellaswag
from model import GPT, GPTConfig

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain GPT-2")
    # Dataset & logging
    parser.add_argument(
        "--dataset",
        type=str,
        default="fineweb",
        choices=["fineweb", "shakespeare"],
        help="Dataset preset ('fineweb' for sharded .npy, 'shakespeare' for toy-dataset-shakespeare/input.txt)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to .npy shard directory or text file (overrides --dataset default path)",
    )
    parser.add_argument("--log-dir", type=str, default="log", help="Directory for logs and checkpoints")
    parser.add_argument(
        "--hellaswag-cache",
        type=str,
        default=os.path.join("eval", "hellaswag_cache"),
        help="Cache directory for HellaSwag validation jsonl",
    )

    # Model architecture
    parser.add_argument("--seq-len", type=int, default=1024, help="Context length T (block_size)")
    parser.add_argument("--vocab-size", type=int, default=50304, help="Vocabulary size (padded to multiple of 128)")
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embed", type=int, default=768)
    parser.add_argument("--dropout", type=float, default=0.0)

    # Optimization & batching
    parser.add_argument("--total-batch-size", type=int, default=524288, help="Global tokens per optimizer step (~0.5M)")
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size B per GPU")
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=715, help="715 steps * 524288 = ~375M warmup tokens")
    parser.add_argument("--max-steps", type=int, default=19073, help="19073 steps * 524288 = ~10B tokens")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Evaluation & checkpointing
    parser.add_argument("--val-interval", type=int, default=250)
    parser.add_argument("--val-steps", type=int, default=20)
    parser.add_argument("--hellaswag-interval", type=int, default=250, help="0 disables HellaSwag eval")
    parser.add_argument("--sample-interval", type=int, default=250, help="0 disables text sampling")
    parser.add_argument("--save-interval", type=int, default=2000, help="Checkpoint save frequency in steps")
    parser.add_argument(
        "--keep-last-checkpoints",
        type=int,
        default=2,
        help="Keep only N latest model_XXXXX.pt files (plus latest.pt); 0 keeps all",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in --log-dir or --hf-repo")
    parser.add_argument("--hf-repo", type=str, default=None, help="HuggingFace Hub repo ID (e.g. username/gpt2-ckpts)")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token (defaults to HF_TOKEN env var)")
    parser.add_argument("--hf-public", action="store_true", help="Make auto-created HF checkpoint repo public (default private)")
    parser.add_argument("--seed", type=int, default=1337)

    # Runtime
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Precision ('auto' selects bfloat16 on Ampere+/H100, float16 on T4/P100, float32 on CPU)",
    )
    parser.add_argument(
        "--compile",
        dest="use_compile",
        action="store_true",
        default=None,
        help="Force enable torch.compile",
    )
    parser.add_argument(
        "--no-compile",
        dest="use_compile",
        action="store_false",
        help="Disable torch.compile",
    )
    return parser.parse_args()


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    assert 0.0 <= decay_ratio <= 1.0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Strip DDP and torch.compile wrappers so state_dict keys are clean."""
    m = model.module if hasattr(model, "module") else model
    m = m._orig_mod if hasattr(m, "_orig_mod") else m
    return m


def find_latest_checkpoint(log_dir: str) -> str | None:
    latest_path = os.path.join(log_dir, "latest.pt")
    if os.path.isfile(latest_path):
        return latest_path
    if not os.path.isdir(log_dir):
        return None
    ckpts = sorted(
        f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")
    )
    if not ckpts:
        return None
    return os.path.join(log_dir, ckpts[-1])


def prune_old_checkpoints(log_dir: str, keep_last: int):
    if keep_last <= 0 or not os.path.isdir(log_dir):
        return
    ckpts = sorted(
        f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt")
    )
    for old_ckpt in ckpts[:-keep_last]:
        try:
            os.remove(os.path.join(log_dir, old_ckpt))
        except OSError:
            pass


def upload_checkpoint_to_hf(
    log_dir: str,
    hf_repo: str,
    hf_token: str | None = None,
    private: bool = True,
):
    """Upload latest.pt and log.txt to a HuggingFace Hub repository."""
    try:
        from huggingface_hub import HfApi

        token = hf_token or os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(repo_id=hf_repo, repo_type="model", private=private, exist_ok=True)
        for fname in ("latest.pt", "log.txt"):
            fpath = os.path.join(log_dir, fname)
            if os.path.isfile(fpath):
                api.upload_file(
                    path_or_fileobj=fpath,
                    path_in_repo=fname,
                    repo_id=hf_repo,
                    repo_type="model",
                )
        print(f"Uploaded checkpoint & log -> https://huggingface.co/{hf_repo}")
    except Exception as exc:
        print(f"[HF upload warning] Failed to upload to {hf_repo}: {exc}")


def download_checkpoint_from_hf(
    log_dir: str,
    hf_repo: str,
    hf_token: str | None = None,
) -> str | None:
    """Download latest.pt (and log.txt if present) from HuggingFace Hub into log_dir."""
    try:
        from huggingface_hub import hf_hub_download

        token = hf_token or os.environ.get("HF_TOKEN") or None
        os.makedirs(log_dir, exist_ok=True)
        ckpt_path = hf_hub_download(
            repo_id=hf_repo,
            filename="latest.pt",
            repo_type="model",
            local_dir=log_dir,
            token=token,
        )
        try:
            hf_hub_download(
                repo_id=hf_repo,
                filename="log.txt",
                repo_type="model",
                local_dir=log_dir,
                token=token,
            )
        except Exception:
            pass
        print(f"Downloaded checkpoint from HF Hub ({hf_repo}) -> {ckpt_path}")
        return ckpt_path
    except Exception as exc:
        print(f"No existing checkpoint downloaded from HF Hub ({hf_repo}): {exc}")
        return None


def save_checkpoint(
    log_dir: str,
    step: int,
    raw_model: GPT,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoaderLite,
    val_loss: float | None,
    scaler: torch.amp.GradScaler | None = None,
    keep_last: int = 2,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    hf_public: bool = False,
):
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": raw_model.config,
        "step": step,
        "val_loss": val_loss,
        "train_loader": train_loader.state_dict(),
    }
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler"] = scaler.state_dict()
    step_path = os.path.join(log_dir, f"model_{step:05d}.pt")
    latest_path = os.path.join(log_dir, "latest.pt")
    torch.save(checkpoint, step_path)
    torch.save(checkpoint, latest_path)
    prune_old_checkpoints(log_dir, keep_last)
    print(f"Saved checkpoint -> {step_path}")
    if hf_repo:
        upload_checkpoint_to_hf(
            log_dir=log_dir,
            hf_repo=hf_repo,
            hf_token=hf_token,
            private=not hf_public,
        )


def main():
    args = parse_args()

    # Resolve data path
    if args.data_dir is not None:
        data_root = args.data_dir
    elif args.dataset == "shakespeare":
        data_root = os.path.join("toy-dataset-shakespeare", "input.txt")
    else:
        data_root = os.path.join("dataset", "edu_fineweb10B")

    # DDP setup
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        assert torch.cuda.is_available(), "CUDA is required for DDP"
        init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        print(f"Using device: {device}")

    device_type = "cuda" if device.startswith("cuda") else "cpu"
    if args.dtype == "auto":
        if device_type == "cuda":
            ptdtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            ptdtype = torch.float32
    else:
        ptdtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[args.dtype]

    use_amp = device_type == "cuda" and ptdtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(device_type == "cuda" and ptdtype == torch.float16))
    if master_process:
        print(f"Precision: {ptdtype} (amp={use_amp}, grad_scaler={scaler.is_enabled()})")

    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")

    B = args.batch_size
    T = args.seq_len
    assert (
        args.total_batch_size % (B * T * ddp_world_size) == 0
    ), f"total_batch_size ({args.total_batch_size}) must be divisible by B*T*world_size ({B * T * ddp_world_size})"
    grad_accum_steps = args.total_batch_size // (B * T * ddp_world_size)

    if master_process:
        print(
            f"total_batch_size={args.total_batch_size:,} | B={B} | T={T} | "
            f"world_size={ddp_world_size} | grad_accum_steps={grad_accum_steps}"
        )

    train_loader = DataLoaderLite(
        B=B,
        T=T,
        process_rank=ddp_rank,
        num_processes=ddp_world_size,
        split="train",
        data_root=data_root,
        master_process=master_process,
    )
    val_loader = DataLoaderLite(
        B=B,
        T=T,
        process_rank=ddp_rank,
        num_processes=ddp_world_size,
        split="val",
        data_root=data_root,
        master_process=master_process,
    )

    config = GPTConfig(
        block_size=T,
        vocab_size=args.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embed=args.n_embed,
        embd_pdrop=args.dropout,
    )
    model = GPT(config)
    model.to(device)

    if master_process:
        print(f"Model parameters: {model.get_num_params(non_embedding=True):,} (non-embedding)")

    # torch.compile works best on Linux Ampere+ GPUs; disable by default on Windows/CPU/older GPUs (T4/P100)
    use_compile = args.use_compile
    if use_compile is None:
        if device_type == "cuda" and os.name != "nt":
            major, _ = torch.cuda.get_device_capability()
            use_compile = major >= 8
        else:
            use_compile = False

    if use_compile:
        if master_process:
            print("Compiling model with torch.compile()...")
        model = torch.compile(model)

    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    raw_model = unwrap_model(model)
    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.max_lr,
        device_type=device_type,
        verbose=master_process,
    )

    os.makedirs(args.log_dir, exist_ok=True)
    log_file = os.path.join(args.log_dir, "log.txt")

    start_step = 0
    last_val_loss = None
    if args.resume:
        ckpt_path = find_latest_checkpoint(args.log_dir)
        if ckpt_path is None and args.hf_repo:
            if master_process:
                download_checkpoint_from_hf(args.log_dir, args.hf_repo, args.hf_token)
            if ddp:
                dist.barrier()
            ckpt_path = find_latest_checkpoint(args.log_dir)
        if ckpt_path is not None:
            if master_process:
                print(f"Resuming from checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"]) + 1
            last_val_loss = ckpt.get("val_loss")
            if "train_loader" in ckpt:
                train_loader.load_state_dict(ckpt["train_loader"])
            if "scaler" in ckpt and scaler.is_enabled():
                scaler.load_state_dict(ckpt["scaler"])
        elif master_process:
            print(f"--resume set, but no checkpoint found in {args.log_dir}; starting fresh.")

    if master_process and start_step == 0:
        with open(log_file, "w", encoding="utf-8") as f:
            pass

    stop_requested = False

    def _handle_stop_signal(signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            if master_process:
                print(
                    f"\n[Signal {signum}] Graceful stop requested — finishing current step, "
                    "saving checkpoint, and uploading (if --hf-repo is set)..."
                )
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    enc = tiktoken.get_encoding("gpt2")

    for step in range(start_step, args.max_steps):
        t0 = time.time()
        last_step = step == args.max_steps - 1

        # 1. Validation loss evaluation
        if args.val_interval > 0 and (step % args.val_interval == 0 or last_step):
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                for _ in range(args.val_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    autocast_ctx = (
                        torch.autocast(device_type=device_type, dtype=ptdtype)
                        if use_amp
                        else nullcontext()
                    )
                    with autocast_ctx:
                        _, loss = model(x, y)
                    val_loss_accum += (loss / args.val_steps).detach()
            if ddp:
                dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
            last_val_loss = float(val_loss_accum.item())
            if master_process:
                print(f"validation loss: {last_val_loss:.4f}")
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"{step} val {last_val_loss:.4f}\n")

        # 2. HellaSwag evaluation
        if args.hellaswag_interval > 0 and (step % args.hellaswag_interval == 0 or last_step):
            num_correct, num_total, acc_norm = evaluate_hellaswag(
                raw_model,
                device=device,
                device_type=device_type,
                ddp_rank=ddp_rank,
                ddp_world_size=ddp_world_size,
                cache_dir=args.hellaswag_cache,
                use_autocast=use_amp,
                amp_dtype=ptdtype,
            )
            if master_process:
                print(f"HellaSwag accuracy: {num_correct}/{num_total}={acc_norm:.4f}")
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"{step} hella {acc_norm:.4f}\n")

        # 3. Sample text generation
        if args.sample_interval > 0 and ((step > 0 and step % args.sample_interval == 0) or last_step):
            if master_process:
                raw_model.eval()
                prompt = "Hello, I'm a language model,"
                tokens = enc.encode(prompt)
                x_gen = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0).repeat(4, 1)
                gen_out = raw_model.generate(x_gen, max_new_tokens=24, temperature=1.0, top_k=50)
                for i in range(gen_out.size(0)):
                    decoded = enc.decode(gen_out[i].tolist())
                    print(f"rank {ddp_rank} sample {i}: {decoded}")
            if ddp:
                dist.barrier()

        # 4. Single optimization step with gradient accumulation
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros(1, device=device)

        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            sync_ctx = (
                model.no_sync()
                if (ddp and micro_step < grad_accum_steps - 1)
                else nullcontext()
            )
            autocast_ctx = (
                torch.autocast(device_type=device_type, dtype=ptdtype)
                if use_amp
                else nullcontext()
            )
            with sync_ctx:
                with autocast_ctx:
                    _, loss = model(x, y)
                loss = loss / grad_accum_steps
                loss_accum += loss.detach()
                scaler.scale(loss).backward()

        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        scaler.step(optimizer)
        scaler.update()

        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        tokens_processed = B * T * grad_accum_steps * ddp_world_size
        tokens_per_sec = tokens_processed / dt if dt > 0 else 0.0

        if master_process:
            loss_val = float(loss_accum.item())
            print(
                f"step {step:5d} | loss: {loss_val:.6f} | lr {lr:.4e} | "
                f"norm: {norm:.4f} | dt: {dt * 1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}"
            )
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{step} train {loss_val:.6f}\n")

        # Check if any rank received SIGINT/SIGTERM so all DDP ranks exit cleanly together
        should_stop = stop_requested
        if ddp:
            stop_tensor = torch.tensor(int(stop_requested), dtype=torch.int, device=device)
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
            should_stop = bool(stop_tensor.item())

        # 5. Checkpoint saving (after completing the step, or on graceful stop)
        if master_process and (
            (args.save_interval > 0 and step > 0 and step % args.save_interval == 0)
            or last_step
            or should_stop
        ):
            save_checkpoint(
                log_dir=args.log_dir,
                step=step,
                raw_model=raw_model,
                optimizer=optimizer,
                train_loader=train_loader,
                val_loss=last_val_loss,
                scaler=scaler,
                keep_last=args.keep_last_checkpoints,
                hf_repo=args.hf_repo,
                hf_token=args.hf_token,
                hf_public=args.hf_public,
            )

        if should_stop:
            if ddp:
                dist.barrier()
            if master_process:
                print(f"Gracefully stopped after completing step {step}.")
            break

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
