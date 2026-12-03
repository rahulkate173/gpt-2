# GPT-2 (124M) Pretraining — Local, Kaggle & Modal

Clean, complete implementation of GPT-2 (124M) pretraining on **FineWeb-Edu** with HellaSwag evaluation, distributed training (`DDP`), automatic mixed precision (`bfloat16` on Ampere+/H100, `float16` + `GradScaler` on Kaggle `T4`/`P100`), checkpoint resuming, local inference, **Kaggle Notebook** workflow, and **Modal** cloud GPU training.

## Project Structure

```text
gpt-2/
├── model.py                  # GPT, GPTConfig, CausalSelfAttention (FlashAttention SDPA), MLP, Block
├── train_gpt2.py             # Pretraining script (DDP, bf16/fp16 autocast, grad accum, val, HellaSwag, ckpts)
├── inference_gpt2.py         # Text generation from local checkpoints or HuggingFace GPT-2 weights
├── modal_app.py              # Modal cloud runner (dataset prep, multi-GPU training, inference, volumes)
├── notebooks/
│   └── kaggle_gpt2_train.ipynb  # Ready-to-run Kaggle Notebook (GPU T4 x2 / P100)
├── dataset/
│   ├── __init__.py
│   ├── dataloader.py         # DataLoaderLite (supports sharded .npy files & plain .txt files)
│   └── fineweb.py            # FineWeb-Edu downloader & multiprocessing tiktoken uint16 sharder
├── eval/
│   ├── __init__.py
│   └── hellaswag.py          # HellaSwag downloader & normalized accuracy evaluator
├── tokenizer/                # Custom BPE / Regex / GPT-4 tokenizers
├── toy-dataset-shakespeare/  # Tiny Shakespeare dataset for quick local smoke tests
├── train_tokenizer.py        # Tokenizer training script
└── requirements.txt
```

---

## 1. Local Setup

Install dependencies (including `modal` and `tiktoken`):

```powershell
pip install -r requirements.txt
```

Quick local smoke test on Tiny Shakespeare (runs on CPU or GPU):

```powershell
python train_gpt2.py --dataset shakespeare --max-steps 10 --batch-size 2 --seq-len 64 --total-batch-size 256 --no-compile --hellaswag-interval 0 --val-interval 5 --sample-interval 5 --save-interval 10
```

Run local inference on the saved checkpoint:

```powershell
python inference_gpt2.py --checkpoint log/latest.pt --prompt "First Citizen:" --max-new-tokens 64
```

Or load HuggingFace pretrained GPT-2 weights:

```powershell
python inference_gpt2.py --hf-model gpt2 --prompt "Hello, I'm a language model,"
```

---

## 2. Kaggle Notebook Training (Free GPU T4 x2 / P100, No Card Required)

You can import [`notebooks/kaggle_gpt2_train.ipynb`](notebooks/kaggle_gpt2_train.ipynb) directly into Kaggle (via **File → Import Notebook** or GitHub URL), or paste these commands into a Kaggle notebook with **Accelerator: GPU T4 x2**, **Internet: ON**, and your HuggingFace write token added under **Add-ons → Secrets** as `HF_TOKEN`:

```python
import os, torch
from kaggle_secrets import UserSecretsClient

!git clone https://github.com/rahulkate173/gpt-2.git /kaggle/working/gpt-2
%cd /kaggle/working/gpt-2
!pip install -q tiktoken datasets huggingface_hub

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
HF_REPO = "your-username/gpt2-124m-checkpoints"  # auto-created as a private HF model repo

# 1. Prepare a ~1B-token FineWeb-Edu subset (~2 GB disk, fits Kaggle's 20 GB limit)
!python dataset/fineweb.py --output-dir dataset/edu_fineweb_kaggle --max-shards 10 --streaming --num-proc 2

# 2. Train across both T4 GPUs (automatically selects float16 + GradScaler & syncs to HF)
NGPU = max(1, torch.cuda.device_count())
!torchrun --standalone --nproc_per_node={NGPU} train_gpt2.py \
  --dataset fineweb \
  --data-dir dataset/edu_fineweb_kaggle \
  --log-dir log \
  --batch-size 8 \
  --seq-len 1024 \
  --total-batch-size 524288 \
  --max-steps 2000 \
  --warmup-steps 200 \
  --val-interval 100 \
  --hellaswag-interval 250 \
  --sample-interval 250 \
  --save-interval 100 \
  --keep-last-checkpoints 2 \
  --dtype auto \
  --resume \
  --hf-repo {HF_REPO}

# 3. Generate text from the saved checkpoint
!python inference_gpt2.py --checkpoint log/latest.pt --prompt "In a shocking finding, scientists discovered"
```

### How to Stop Early (e.g., After 2 Hours) & Resume Tomorrow via HuggingFace

Because Kaggle wipes `/kaggle/working` when a session closes, `--hf-repo` automatically syncs `latest.pt` and `log.txt` to a **private HuggingFace repo**:

1. **Stopping cleanly (recommended):** Click Kaggle's **Stop / Cancel** button on the training cell **once** (or press `Ctrl+C` once in a terminal). `train_gpt2.py` catches the signal, finishes the current step (~15s on T4 x2), saves `log/latest.pt` + `log/log.txt`, and uploads both to your HuggingFace repo before exiting.
2. **Manual backup (if the cell was force-killed):** Run this before closing the Kaggle session to upload the last saved checkpoint:
   ```python
   import os
   from huggingface_hub import HfApi

   api = HfApi(token=os.environ["HF_TOKEN"])
   api.create_repo(repo_id=HF_REPO, repo_type="model", private=True, exist_ok=True)
   for fname in ("latest.pt", "log.txt"):
       if os.path.isfile(f"log/{fname}"):
           api.upload_file(path_or_fileobj=f"log/{fname}", path_in_repo=fname, repo_id=HF_REPO, repo_type="model")
   ```
3. **Resuming tomorrow in a new Kaggle session:** Run the same clone, `HF_TOKEN`, dataset prep (keep `--max-shards 10` identical), and `torchrun ... --resume --hf-repo {HF_REPO}` cell. It automatically downloads `latest.pt` and `log.txt` from HuggingFace into `log/` and continues from the exact step, optimizer state, and dataset shard position.
4. **Disk safety:** `--keep-last-checkpoints 2` removes older `model_XXXXX.pt` files while keeping `latest.pt` + the newest 2 step checkpoints so you stay well under Kaggle's 20 GB disk limit.

---

## 3. Modal Cloud Training Setup ($100 Credits Guide)

### Step 1: Install & Authenticate Modal

On Windows PowerShell / Terminal:

```powershell
pip install modal
python -m modal setup
```

*(On Linux/macOS: `python3 -m modal setup`)*

### Step 2: Run a 2-Minute Cloud Smoke Test (~$0.10)

Verify your Modal setup and GPU pipeline end-to-end before spending credits on a big run:

```powershell
modal run modal_app.py::train_1xh100 --dataset shakespeare --run-name smoke_test --max-steps 50 --batch-size 8 --seq-len 256 --total-batch-size 4096 --hellaswag-interval 0 --val-interval 25 --sample-interval 25 --save-interval 50
```

### Step 3: Prepare FineWeb-Edu Dataset on Modal Volume

Download and tokenize FineWeb-Edu directly inside Modal's cloud network (persisted to Modal Volume `gpt2-dataset` at `/data/edu_fineweb10B`):

* **Budget 1B-token subset (10 shards, fast streaming, great for ~$3–$6 experiments):**

  ```powershell
  modal run modal_app.py::prepare_dataset --max-shards 10 --streaming
  ```

* **Full 10B-token FineWeb-Edu (`sample-10BT`, ~100 shards):**

  ```powershell
  modal run modal_app.py::prepare_dataset
  ```

Check what is stored in your Modal Volumes at any time:

```powershell
modal run modal_app.py::status
```

### Step 4: Launch Distributed GPU Training

Checkpoints and `log.txt` are persisted to Modal Volume `gpt2-checkpoints` every `--save-interval` steps (and flushed every 5 minutes + on exit). Re-running with `--resume` (enabled by default) automatically picks up from `latest.pt`.

* **Option A — 4x H100 (Recommended for $100 credits: ~$15.80/hr, ~3.5h for 10B tokens ≈ $55):**

  ```powershell
  modal run modal_app.py::train_4xh100 --run-name gpt2_124m_10b
  ```

* **Option B — 8x H100 (Fastest: ~$31.60/hr, ~1.8h for 10B tokens ≈ $57):**

  ```powershell
  modal run modal_app.py::train_8xh100 --run-name gpt2_124m_10b
  ```

* **Option C — 4x A100-80GB (~$10/hr, good if H100s are queued):**

  ```powershell
  modal run modal_app.py::train_4xa100 --run-name gpt2_124m_10b
  ```

* **Option D — 1x H100 budget 1B-token run (~1,907 steps, ~$2–$3):**

  ```powershell
  modal run modal_app.py::train_1xh100 --run-name gpt2_124m_1b --max-steps 1907 --warmup-steps 100 --save-interval 500
  ```

> **Tip for long runs:** Pass `--detach` (`modal run --detach modal_app.py::train_4xh100 ...`) so training keeps running on Modal even if you close your laptop or terminal!

### Step 5: Generate Text & Download Checkpoints

Run inference directly on Modal:

```powershell
modal run modal_app.py::generate --run-name gpt2_124m_10b --prompt "In a shocking finding, scientists discovered"
```

Download your trained checkpoint and training log to your local machine:

```powershell
modal volume get gpt2-checkpoints gpt2_124m_10b/latest.pt ./log/latest.pt
modal volume get gpt2-checkpoints gpt2_124m_10b/log.txt ./log/log.txt
```
