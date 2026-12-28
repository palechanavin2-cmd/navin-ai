"""Step 6: Pre-training NavinGPT from scratch (auto CPU / CUDA GPU)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    CHECKPOINT_DIR,
    CPU_MINI_CONFIG,
    DATA_CLEAN_DIR,
    EVAL_DIR,
    GPU_STANDARD_CONFIG,
    TOKENIZER_DIR,
)
from model.navin_gpt import NavinGPT, NavinGPTConfig
from tokenizer.bpe_tokenizer import NavinBPETokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    max_start = max(1, len(data) - block_size - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters, device):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = float(losses.mean())
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser(description="Pretrain NavinGPT from scratch")
    parser.add_argument("--preset", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.preset == "gpu" or (args.preset == "auto" and device.type == "cuda"):
        cfg_dict = dict(GPU_STANDARD_CONFIG)
    else:
        cfg_dict = dict(CPU_MINI_CONFIG)

    if args.iters is not None:
        cfg_dict["max_iters"] = args.iters
    if args.batch_size is not None:
        cfg_dict["batch_size"] = args.batch_size

    tok_path = TOKENIZER_DIR / "navin_bpe.json"
    tokenizer = NavinBPETokenizer.load(tok_path)

    train_text = (DATA_CLEAN_DIR / "train.txt").read_text(encoding="utf-8")
    val_text = (DATA_CLEAN_DIR / "val.txt").read_text(encoding="utf-8")

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    if len(val_ids) <= cfg_dict["block_size"] + 2:
        val_ids = train_ids[: max(cfg_dict["block_size"] * 3, len(train_ids) // 5)]

    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)

    model_cfg = NavinGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg_dict["block_size"],
        n_layer=cfg_dict["n_layer"],
        n_head=cfg_dict["n_head"],
        n_embd=cfg_dict["n_embd"],
        dropout=cfg_dict["dropout"],
        bias=cfg_dict["bias"],
    )
    model = NavinGPT(model_cfg).to(device)
    param_count = model.count_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg_dict["learning_rate"], weight_decay=0.01)

    print(
        f"[Navin AI Pretrain] device={device} | preset={cfg_dict['preset_name']} "
        f"| params={param_count:,} | vocab={tokenizer.vocab_size} "
        f"| train_tokens={len(train_data):,} | val_tokens={len(val_data):,}"
    )

    history = []
    t0 = time.time()
    max_iters = cfg_dict["max_iters"]
    eval_interval = max(1, cfg_dict["eval_interval"])
    base_lr = cfg_dict["learning_rate"]
    warmup = max(5, max_iters // 15)

    for step in range(max_iters + 1):
        # Cosine LR decay with linear warmup
        if step < warmup:
            lr = base_lr * (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, max_iters - warmup)
            lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % eval_interval == 0 or step == max_iters:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                model_cfg.block_size,
                cfg_dict["batch_size"],
                cfg_dict["eval_iters"],
                device,
            )
            elapsed = round(time.time() - t0, 2)
            row = {
                "step": step,
                "train_loss": round(losses["train"], 4),
                "val_loss": round(losses["val"], 4),
                "lr": round(lr, 6),
                "elapsed_sec": elapsed,
            }
            history.append(row)
            print(
                f"step {step:4d}/{max_iters} | train_loss {row['train_loss']:.4f} "
                f"| val_loss {row['val_loss']:.4f} | elapsed {elapsed}s"
            )

        if step == max_iters:
            break

        xb, yb = get_batch(train_data, model_cfg.block_size, cfg_dict["batch_size"], device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    ckpt_path = CHECKPOINT_DIR / "navin_base.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.__dict__,
            "preset": cfg_dict["preset_name"],
            "param_count": param_count,
            "history": history,
            "stage": "pretrain",
        },
        ckpt_path,
    )

    log_payload = {
        "stage": "pretrain",
        "device": str(device),
        "preset": cfg_dict["preset_name"],
        "param_count": param_count,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_data),
        "val_tokens": len(val_data),
        "history": history,
        "checkpoint": str(ckpt_path),
    }
    (EVAL_DIR / "pretrain_log.json").write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print(f"Saved pretrained checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
