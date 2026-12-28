"""Step 8: Evaluation & Testing Report for NavinGPT."""

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CHECKPOINT_DIR, DATA_CLEAN_DIR, EVAL_DIR, TOKENIZER_DIR
from model.navin_gpt import NavinGPT, NavinGPTConfig
from tokenizer.bpe_tokenizer import NavinBPETokenizer


TEST_PROMPTS = [
    ("hinglish", "User: Tumhara naam kya hai?\nNavin:"),
    ("english", "User: What is a Transformer?\nNavin:"),
    ("hindi", "User: आप कौन हैं?\nNavin:"),
    ("hinglish", "User: API mein token limit hai kya?\nNavin:"),
]


@torch.no_grad()
def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NavinBPETokenizer.load(TOKENIZER_DIR / "navin_bpe.json")
    sft_path = CHECKPOINT_DIR / "navin_sft.pt"
    ckpt_path = sft_path if sft_path.exists() else CHECKPOINT_DIR / "navin_base.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_cfg = NavinGPTConfig(**ckpt["model_config"])
    model = NavinGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_text = (DATA_CLEAN_DIR / "val.txt").read_text(encoding="utf-8")
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    block = model_cfg.block_size
    losses = []
    for start in range(0, max(1, len(val_ids) - block - 1), block):
        chunk = val_ids[start : start + block + 1]
        if len(chunk) < 4:
            continue
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].unsqueeze(0).to(device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
        if len(losses) >= 20:
            break

    val_loss = round(sum(losses) / max(1, len(losses)), 4)
    perplexity = round(math.exp(min(val_loss, 20.0)), 2)

    samples = []
    for lang, prompt in TEST_PROMPTS:
        ids = tokenizer.encode(prompt, add_bos=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            inp,
            max_new_tokens=60,
            temperature=0.6,
            top_k=25,
            top_p=0.9,
            eos_token_id=tokenizer.special_to_id.get("<EOS>"),
        )
        full_text = tokenizer.decode(out[0].tolist())
        if "Navin:" in full_text:
            completion = full_text.split("Navin:", 1)[1].strip()
        else:
            completion = full_text[len(prompt) :].strip()
        completion = completion.split("\nUser:")[0].split("\n")[0].strip()
        samples.append({"lang": lang, "prompt": prompt, "completion": completion})

    report = {
        "checkpoint_evaluated": ckpt_path.name,
        "stage": ckpt.get("stage", "unknown"),
        "preset": ckpt.get("preset", "navin-mini-cpu"),
        "device": str(device),
        "param_count": model.count_parameters(),
        "vocab_size": model_cfg.vocab_size,
        "n_layer": model_cfg.n_layer,
        "n_head": model_cfg.n_head,
        "n_embd": model_cfg.n_embd,
        "block_size": model_cfg.block_size,
        "val_loss": val_loss,
        "perplexity": perplexity,
        "sample_generations": samples,
    }
    (EVAL_DIR / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    evaluate()
