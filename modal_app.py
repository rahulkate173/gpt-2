"""
Modal cloud runner for GPT-2 dataset preparation, distributed GPU training, and inference.

Setup on your machine:
  pip install modal
  python -m modal setup   # (or python3 -m modal setup)

Common terminal commands:
  # 1. Quick 2-minute smoke test on Tiny Shakespeare (~$0.10):
  modal run modal_app.py::train_1xh100 --dataset shakespeare --max-steps 50 --batch-size 8 --seq-len 256 --total-batch-size 4096 --hellaswag-interval 0 --val-interval 25 --sample-interval 25 --save-interval 50

  # 2. Prepare a fast 1B-token FineWeb-Edu subset (10 shards) on Modal CPU:
  modal run modal_app.py::prepare_dataset --max-shards 10 --streaming

  # 3. Prepare full 10B-token FineWeb-Edu dataset (~100 shards) on Modal CPU:
  modal run modal_app.py::prepare_dataset

  # 4. Train GPT-2 (124M) on 4x H100 (~3.5 hrs, ~$55 of $100 credits):
  modal run modal_app.py::train_4xh100 --run-name gpt2_124m_10b

  # 5. Or train on 8x H100 (~1.8 hrs, ~$57 of $100 credits):
  modal run modal_app.py::train_8xh100 --run-name gpt2_124m_10b

  # 6. Generate text from a saved Modal checkpoint:
  modal run modal_app.py::generate --run-name gpt2_124m_10b --prompt "Artificial intelligence will"

  # 7. Check dataset shards & checkpoints stored on Modal Volumes:
  modal run modal_app.py::status

  # 8. Download checkpoints to your local machine:
  modal volume get gpt2-checkpoints gpt2_124m_10b/latest.pt ./log/latest.pt
"""

import os
import subprocess
import sys
import threading
import time
import modal

APP_NAME = "gpt2-pretraining"
REMOTE_DIR = "/root/gpt2"
DATA_MOUNT = "/data"
CKPT_MOUNT = "/checkpoints"

app = modal.App(APP_NAME)

dataset_vol = modal.Volume.from_name("gpt2-dataset", create_if_missing=True)
checkpoint_vol = modal.Volume.from_name("gpt2-checkpoints", create_if_missing=True)

# Optional HF_TOKEN forwarding without requiring a pre-created Modal Secret
_hf_token = os.environ.get("HF_TOKEN", "").strip()
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_token})] if _hf_token else []

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "tiktoken",
        "datasets",
        "numpy",
        "tqdm",
        "requests",
        "python-dotenv",
        "rich",
        "transformers",
        "hf_transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        ".",
        remote_path=REMOTE_DIR,
        ignore=[
            ".venv",
            ".git",
            "__pycache__",
            "*/__pycache__",
            "models",
            "log",
            "dataset/edu_fineweb10B",
            "eval/hellaswag_cache",
            "train-notebooks",
            "tests",
            ".env",
        ],
    )
)


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    volumes={DATA_MOUNT: dataset_vol},
    secrets=_secrets,
    timeout=60 * 60 * 8,  # up to 8 hours for full 10B dataset prep
)
def prepare_dataset(
    remote_name: str = "sample-10BT",
    subdir: str = "edu_fineweb10B",
    shard_size: int = 100_000_000,
    max_shards: int = 0,
    streaming: bool = False,
    num_proc: int = 12,
):
    """Download and tokenize FineWeb-Edu directly onto the Modal dataset volume."""
    os.chdir(REMOTE_DIR)
    output_dir = os.path.join(DATA_MOUNT, subdir)
    cmd = [
        sys.executable,
        "dataset/fineweb.py",
        "--output-dir",
        output_dir,
        "--remote-name",
        remote_name,
        "--shard-size",
        str(shard_size),
        "--num-proc",
        str(num_proc),
    ]
    if max_shards > 0:
        cmd.extend(["--max-shards", str(max_shards)])
    if streaming:
        cmd.append("--streaming")

    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    finally:
        print("Committing dataset volume...")
        dataset_vol.commit()
    print(f"Dataset ready in Modal Volume '{DATA_MOUNT}/{subdir}'")


def _run_training(
    run_name: str = "gpt2_124m_10b",
    dataset: str = "fineweb",
    data_subdir: str = "edu_fineweb10B",
    batch_size: int = 32,
    seq_len: int = 1024,
    total_batch_size: int = 524288,
    max_steps: int = 19073,
    warmup_steps: int = 715,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    val_interval: int = 250,
    hellaswag_interval: int = 250,
    sample_interval: int = 250,
    save_interval: int = 2000,
    resume: bool = True,
    compile_model: bool = True,
):
    import torch

    os.chdir(REMOTE_DIR)
    nproc = max(1, torch.cuda.device_count())
    log_dir = os.path.join(CKPT_MOUNT, run_name)
    os.makedirs(log_dir, exist_ok=True)

    if dataset == "shakespeare":
        data_dir = os.path.join(REMOTE_DIR, "toy-dataset-shakespeare", "input.txt")
    else:
        data_dir = os.path.join(DATA_MOUNT, data_subdir)

    hellaswag_cache = os.path.join(DATA_MOUNT, "hellaswag_cache")

    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc}",
        "train_gpt2.py",
        "--dataset",
        dataset,
        "--data-dir",
        data_dir,
        "--log-dir",
        log_dir,
        "--hellaswag-cache",
        hellaswag_cache,
        "--batch-size",
        str(batch_size),
        "--seq-len",
        str(seq_len),
        "--total-batch-size",
        str(total_batch_size),
        "--max-steps",
        str(max_steps),
        "--warmup-steps",
        str(warmup_steps),
        "--max-lr",
        str(max_lr),
        "--min-lr",
        str(min_lr),
        "--val-interval",
        str(val_interval),
        "--hellaswag-interval",
        str(hellaswag_interval),
        "--sample-interval",
        str(sample_interval),
        "--save-interval",
        str(save_interval),
    ]
    if resume:
        cmd.append("--resume")
    cmd.append("--compile" if compile_model else "--no-compile")

    print(f"Detected {nproc} GPU(s). Launching:\n  {' '.join(cmd)}")

    stop_committer = threading.Event()

    def periodic_commit():
        while not stop_committer.wait(300):  # flush every 5 minutes
            try:
                checkpoint_vol.commit()
                dataset_vol.commit()
            except Exception as exc:
                print(f"[periodic_commit warning] {exc}")

    committer_thread = threading.Thread(target=periodic_commit, daemon=True)
    committer_thread.start()

    try:
        subprocess.run(cmd, check=True)
    finally:
        stop_committer.set()
        committer_thread.join(timeout=5)
        print("Committing Modal volumes...")
        checkpoint_vol.commit()
        dataset_vol.commit()


_COMMON_TRAIN_KWARGS = dict(
    image=image,
    volumes={DATA_MOUNT: dataset_vol, CKPT_MOUNT: checkpoint_vol},
    secrets=_secrets,
    timeout=60 * 60 * 12,  # 12h safety cap
)


@app.function(gpu="H100", **_COMMON_TRAIN_KWARGS)
def train_1xh100(
    run_name: str = "gpt2_124m_1xh100",
    dataset: str = "fineweb",
    data_subdir: str = "edu_fineweb10B",
    batch_size: int = 32,
    seq_len: int = 1024,
    total_batch_size: int = 524288,
    max_steps: int = 19073,
    warmup_steps: int = 715,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    val_interval: int = 250,
    hellaswag_interval: int = 250,
    sample_interval: int = 250,
    save_interval: int = 2000,
    resume: bool = True,
    compile_model: bool = True,
):
    """Train on 1x H100 (~$3.95/hr). Ideal for smoke tests or 1B-token subset runs."""
    _run_training(
        run_name=run_name,
        dataset=dataset,
        data_subdir=data_subdir,
        batch_size=batch_size,
        seq_len=seq_len,
        total_batch_size=total_batch_size,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        max_lr=max_lr,
        min_lr=min_lr,
        val_interval=val_interval,
        hellaswag_interval=hellaswag_interval,
        sample_interval=sample_interval,
        save_interval=save_interval,
        resume=resume,
        compile_model=compile_model,
    )


@app.function(gpu="H100:4", **_COMMON_TRAIN_KWARGS)
def train_4xh100(
    run_name: str = "gpt2_124m_10b",
    dataset: str = "fineweb",
    data_subdir: str = "edu_fineweb10B",
    batch_size: int = 32,
    seq_len: int = 1024,
    total_batch_size: int = 524288,
    max_steps: int = 19073,
    warmup_steps: int = 715,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    val_interval: int = 250,
    hellaswag_interval: int = 250,
    sample_interval: int = 250,
    save_interval: int = 2000,
    resume: bool = True,
    compile_model: bool = True,
):
    """Train on 4x H100 (~$15.80/hr). Great balance for $100 credits (~3.5h full 10B run)."""
    _run_training(
        run_name=run_name,
        dataset=dataset,
        data_subdir=data_subdir,
        batch_size=batch_size,
        seq_len=seq_len,
        total_batch_size=total_batch_size,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        max_lr=max_lr,
        min_lr=min_lr,
        val_interval=val_interval,
        hellaswag_interval=hellaswag_interval,
        sample_interval=sample_interval,
        save_interval=save_interval,
        resume=resume,
        compile_model=compile_model,
    )


@app.function(gpu="H100:8", **_COMMON_TRAIN_KWARGS)
def train_8xh100(
    run_name: str = "gpt2_124m_10b",
    dataset: str = "fineweb",
    data_subdir: str = "edu_fineweb10B",
    batch_size: int = 32,
    seq_len: int = 1024,
    total_batch_size: int = 524288,
    max_steps: int = 19073,
    warmup_steps: int = 715,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    val_interval: int = 250,
    hellaswag_interval: int = 250,
    sample_interval: int = 250,
    save_interval: int = 2000,
    resume: bool = True,
    compile_model: bool = True,
):
    """Train on 8x H100 (~$31.60/hr). Fastest full 10B run (~1.8h)."""
    _run_training(
        run_name=run_name,
        dataset=dataset,
        data_subdir=data_subdir,
        batch_size=batch_size,
        seq_len=seq_len,
        total_batch_size=total_batch_size,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        max_lr=max_lr,
        min_lr=min_lr,
        val_interval=val_interval,
        hellaswag_interval=hellaswag_interval,
        sample_interval=sample_interval,
        save_interval=save_interval,
        resume=resume,
        compile_model=compile_model,
    )


@app.function(gpu="A100-80GB:4", **_COMMON_TRAIN_KWARGS)
def train_4xa100(
    run_name: str = "gpt2_124m_10b",
    dataset: str = "fineweb",
    data_subdir: str = "edu_fineweb10B",
    batch_size: int = 32,
    seq_len: int = 1024,
    total_batch_size: int = 524288,
    max_steps: int = 19073,
    warmup_steps: int = 715,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    val_interval: int = 250,
    hellaswag_interval: int = 250,
    sample_interval: int = 250,
    save_interval: int = 2000,
    resume: bool = True,
    compile_model: bool = True,
):
    """Train on 4x A100-80GB (~$10/hr). Lower hourly burn if H100s are busy."""
    _run_training(
        run_name=run_name,
        dataset=dataset,
        data_subdir=data_subdir,
        batch_size=batch_size,
        seq_len=seq_len,
        total_batch_size=total_batch_size,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        max_lr=max_lr,
        min_lr=min_lr,
        val_interval=val_interval,
        hellaswag_interval=hellaswag_interval,
        sample_interval=sample_interval,
        save_interval=save_interval,
        resume=resume,
        compile_model=compile_model,
    )


@app.function(
    image=image,
    gpu="L4",
    volumes={CKPT_MOUNT: checkpoint_vol},
    timeout=60 * 10,
)
def generate(
    run_name: str = "gpt2_124m_10b",
    checkpoint_file: str = "latest.pt",
    prompt: str = "Hello, I'm a language model,",
    max_new_tokens: int = 64,
    num_samples: int = 4,
    temperature: float = 0.8,
    top_k: int = 50,
):
    """Run text generation on Modal using a checkpoint stored in gpt2-checkpoints."""
    os.chdir(REMOTE_DIR)
    ckpt_path = os.path.join(CKPT_MOUNT, run_name, checkpoint_file)
    cmd = [
        sys.executable,
        "inference_gpt2.py",
        "--checkpoint",
        ckpt_path,
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(max_new_tokens),
        "--num-samples",
        str(num_samples),
        "--temperature",
        str(temperature),
        "--top-k",
        str(top_k),
    ]
    subprocess.run(cmd, check=True)


@app.function(
    image=image,
    volumes={DATA_MOUNT: dataset_vol, CKPT_MOUNT: checkpoint_vol},
    timeout=60 * 5,
)
def status():
    """Inspect dataset shards and saved checkpoints on Modal Volumes."""
    print("=== Dataset Volume (/data) ===")
    for root, _, files in os.walk(DATA_MOUNT):
        npy_files = sorted(f for f in files if f.endswith(".npy"))
        other_files = sorted(f for f in files if not f.endswith(".npy"))
        if npy_files:
            print(f"  {root}: {len(npy_files)} .npy shard(s) ({npy_files[0]} .. {npy_files[-1]})")
        for f in other_files:
            size_mb = os.path.getsize(os.path.join(root, f)) / (1024 * 1024)
            print(f"  {os.path.join(root, f)} ({size_mb:.2f} MB)")

    print("\n=== Checkpoints Volume (/checkpoints) ===")
    for root, _, files in os.walk(CKPT_MOUNT):
        for f in sorted(files):
            full = os.path.join(root, f)
            size_mb = os.path.getsize(full) / (1024 * 1024)
            print(f"  {full} ({size_mb:.2f} MB)")
