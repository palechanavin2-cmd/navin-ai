"""Step 7: Supervised Fine-Tuning (SFT) for NavinGPT on Hindi/English/Hinglish chat pairs."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CHECKPOINT_DIR, CPU_MINI_CONFIG, DATA_CLEAN_DIR, EVAL_DIR, TOKENIZER_DIR
from model.navin_gpt import NavinGPT, NavinGPTConfig
from tokenizer.bpe_tokenizer import NavinBPETokenizer


def build_sft_tokens(sft_path: Path, tokenizer: NavinBPETokenizer) -> torch.Tensor:
    all_ids = []
    bos_id = tokenizer.special_to_id["<BOS>"]
    eos_id = tokenizer.special_to_id["<EOS>"]
    with sft_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = f"User: {row['instruction']}\nNavin: {row['response']}\n"
            ids = [bos_id] + tokenizer.encode(prompt) + [eos_id]
            all_ids.extend(ids)
    return torch.tensor(all_ids, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune NavinGPT on instruction pairs")
    parser.add_argument("--iters", type=int, default=CPU_MINI_CONFIG["sft_iters"])
    parser.add_argument("--lr", type=float, default=CPU_MINI_CONFIG["sft_lr"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NavinBPETokenizer.load(TOKENIZER_DIR / "navin_bpe.json")
    base_ckpt_path = CHECKPOINT_DIR / "navin_base.pt"
    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)

    model_cfg = NavinGPTConfig(**ckpt["model_config"])
    model = NavinGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    sft_data = build_sft_tokens(DATA_CLEAN_DIR / "sft_data.jsonl", tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    block_size = model_cfg.block_size
    batch_size = min(16, CPU_MINI_CONFIG["batch_size"])
    max_start = max(1, len(sft_data) - block_size - 1)

    print(
        f"[Navin AI SFT Fine-tune] device={device} | sft_tokens={len(sft_data):,} | iters={args.iters}"
    )

    history = []
    t0 = time.time()
    for step in range(args.iters + 1):
        ix = torch.randint(0, max_start, (batch_size,))
        xb = torch.stack([sft_data[i : i + block_size] for i in ix]).to(device)
        yb = torch.stack([sft_data[i + 1 : i + block_size + 1] for i in ix]).to(device)

        if step % max(1, args.iters // 5) == 0 or step == args.iters:
            model.eval()
            with torch.no_grad():
                _, loss = model(xb, yb)
            row = {
                "step": step,
                "sft_loss": round(float(loss.item()), 4),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            history.append(row)
            print(f"sft step {step:4d}/{args.iters} | loss {row['sft_loss']:.4f}")
            model.train()

        if step == args.iters:
            break

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    out_path = CHECKPOINT_DIR / "navin_sft.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.__dict__,
            "preset": ckpt.get("preset", "navin-mini-cpu"),
            "param_count": model.count_parameters(),
            "sft_history": history,
            "stage": "sft",
        },
        out_path,
    )
    (EVAL_DIR / "sft_log.json").write_text(
        json.dumps({"stage": "sft", "history": history, "checkpoint": str(out_path)}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved fine-tuned checkpoint to {out_path}")


if __name__ == "__main__":
    main()
