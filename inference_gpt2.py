"""
Inference & text generation script for GPT-2.

Supports both:
  1. Trained checkpoints from train_gpt2.py (e.g. log/latest.pt)
  2. Official OpenAI/HuggingFace GPT-2 weights (gpt2, gpt2-medium, gpt2-large, gpt2-xl)

Examples:
  python inference_gpt2.py --checkpoint log/latest.pt --prompt "The meaning of life is"
  python inference_gpt2.py --hf-model gpt2 --prompt "Hello, I'm a language model,"
  python inference_gpt2.py --checkpoint log/latest.pt --interactive
"""

import argparse
from contextlib import nullcontext
import os
import tiktoken
import torch

from model import GPT, GPTConfig


def load_model(
    checkpoint: str | None = None,
    hf_model: str | None = None,
    device: str = "cpu",
) -> GPT:
    if checkpoint is not None:
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        print(f"Loading checkpoint from {checkpoint}...")
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        config = ckpt.get("config", GPTConfig())
        model = GPT(config)
        state_dict = ckpt["model"]

        # Strip _orig_mod. prefix if saved from a torch.compile()-wrapped model
        cleaned_state = {}
        for k, v in state_dict.items():
            cleaned_k = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
            cleaned_state[cleaned_k] = v

        model.load_state_dict(cleaned_state)
        step = ckpt.get("step", "?")
        val_loss = ckpt.get("val_loss", None)
        print(f"Loaded step={step}, val_loss={val_loss}")
    else:
        model_name = hf_model or "gpt2"
        model = GPT.from_pretrained(model_name)

    model.eval()
    model.to(device)
    return model


def generate_text(
    model: GPT,
    enc: tiktoken.Encoding,
    prompt: str,
    max_new_tokens: int,
    num_samples: int,
    temperature: float,
    top_k: int,
    device: str,
):
    tokens = enc.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0).repeat(num_samples, 1)

    device_type = "cuda" if device.startswith("cuda") else "cpu"
    if device_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast(device_type=device_type, dtype=amp_dtype)
    else:
        autocast_ctx = nullcontext()

    with torch.no_grad(), autocast_ctx:
        y = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if top_k > 0 else None,
        )

    outputs = []
    for i in range(num_samples):
        outputs.append(enc.decode(y[i].tolist()))
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description="Generate text with GPT-2")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to local .pt checkpoint")
    parser.add_argument(
        "--hf-model",
        type=str,
        default=None,
        choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
        help="HuggingFace GPT-2 model name (used if --checkpoint is not given)",
    )
    parser.add_argument("--prompt", type=str, default="Hello, I'm a language model,")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive prompt loop")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed(args.seed)

    model = load_model(checkpoint=args.checkpoint, hf_model=args.hf_model, device=args.device)
    enc = tiktoken.get_encoding("gpt2")

    if args.interactive:
        print("Interactive GPT-2 generation (type 'exit' or Ctrl+C to quit)")
        while True:
            try:
                prompt = input("\nPrompt> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt.strip().lower() in {"exit", "quit"}:
                break
            if not prompt:
                continue
            samples = generate_text(
                model,
                enc,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                num_samples=args.num_samples,
                temperature=args.temperature,
                top_k=args.top_k,
                device=args.device,
            )
            for idx, text in enumerate(samples):
                print(f"\n--- Sample {idx + 1} ---\n{text}")
    else:
        samples = generate_text(
            model,
            enc,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
        )
        for idx, text in enumerate(samples):
            print(f"\n--- Sample {idx + 1} ---\n{text}")


if __name__ == "__main__":
    main()
