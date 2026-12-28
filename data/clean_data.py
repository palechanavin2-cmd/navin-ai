"""Step 3: Data Cleaning, Normalization, Deduplication & Train/Val Split."""

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_CLEAN_DIR, DATA_RAW_DIR


def clean_text(text: str) -> str:
    # Normalize Unicode (important for Devanagari Hindi characters)
    text = unicodedata.normalize("NFC", text)
    # Remove control chars except newline and tab
    text = "".join(ch for ch in text if ch in ("\n", "\t") or ord(ch) >= 32)
    # Collapse excessive spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def run_cleaning(seed: int = 42) -> dict:
    random.seed(seed)
    all_docs = []
    raw_chars = 0
    files_read = []

    for txt_file in sorted(DATA_RAW_DIR.glob("*.txt")):
        raw = txt_file.read_text(encoding="utf-8", errors="ignore")
        raw_chars += len(raw)
        files_read.append(txt_file.name)
        for chunk in raw.split("\n"):
            c = clean_text(chunk)
            if len(c) >= 6:
                all_docs.append(c)

    # Filter extreme duplicates only beyond gentle oversampling cap (keep balanced variety)
    unique_set = set()
    freq = {}
    balanced_docs = []
    for line in all_docs:
        unique_set.add(line)
        freq[line] = freq.get(line, 0) + 1
        if freq[line] <= 6:
            balanced_docs.append(line)

    random.shuffle(balanced_docs)
    split_idx = max(1, int(len(balanced_docs) * 0.9))
    train_docs = balanced_docs[:split_idx]
    val_docs = balanced_docs[split_idx:] or balanced_docs[:max(1, len(balanced_docs) // 10)]

    train_text = "\n".join(train_docs) + "\n"
    val_text = "\n".join(val_docs) + "\n"

    (DATA_CLEAN_DIR / "train.txt").write_text(train_text, encoding="utf-8")
    (DATA_CLEAN_DIR / "val.txt").write_text(val_text, encoding="utf-8")

    # Clean SFT JSONL files
    sft_rows = []
    for jf in sorted(DATA_RAW_DIR.glob("*.jsonl")):
        files_read.append(jf.name)
        with jf.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst = clean_text(str(row.get("instruction", "")))
                resp = clean_text(str(row.get("response", "")))
                lang = str(row.get("lang", "auto"))
                if inst and resp:
                    sft_rows.append({"lang": lang, "instruction": inst, "response": resp})

    sft_clean_path = DATA_CLEAN_DIR / "sft_data.jsonl"
    with sft_clean_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    devanagari_chars = sum(1 for ch in train_text if "\u0900" <= ch <= "\u097f")
    stats = {
        "files_read": files_read,
        "raw_chars": raw_chars,
        "total_lines_before_cap": len(all_docs),
        "unique_lines": len(unique_set),
        "cleaned_train_lines": len(train_docs),
        "cleaned_val_lines": len(val_docs),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "devanagari_hindi_chars": devanagari_chars,
        "sft_pairs_cleaned": len(sft_rows),
    }
    (DATA_CLEAN_DIR / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    run_cleaning()
