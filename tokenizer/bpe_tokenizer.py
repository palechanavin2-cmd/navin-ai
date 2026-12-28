"""Step 3b: Custom Multilingual Byte-Level BPE Tokenizer built from scratch.

Handles English, Hinglish, and Hindi (Devanagari UTF-8) with zero external libraries.
Every possible Unicode character is encoded cleanly via UTF-8 bytes + learned merges.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_CLEAN_DIR, TOKENIZER_DIR

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<USER>", "<NAVIN>"]


class NavinBPETokenizer:
    def __init__(self, vocab_size: int = 1024):
        self.vocab_size = vocab_size
        self.special_tokens = SPECIAL_TOKENS
        self.special_to_id = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_special = {idx: tok for tok, idx in self.special_to_id.items()}
        self.byte_offset = len(self.special_tokens)
        self.merges: List[Tuple[int, int, int]] = []  # (a, b, new_id)
        self.vocab: Dict[int, bytes] = {}
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        self.vocab = {}
        for i in range(256):
            self.vocab[self.byte_offset + i] = bytes([i])

    def _get_stats(self, ids: List[int]) -> Counter:
        counts = Counter()
        for i in range(len(ids) - 1):
            counts[(ids[i], ids[i + 1])] += 1
        return counts

    def _merge(self, ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, target_vocab_size: int = 1024, min_freq: int = 2) -> dict:
        self.vocab_size = target_vocab_size
        self._init_base_vocab()
        self.merges = []

        base_limit = self.byte_offset + 256
        num_merges = max(0, target_vocab_size - base_limit)

        raw_bytes = text.encode("utf-8")
        ids = [b + self.byte_offset for b in raw_bytes]
        initial_len = len(ids)

        for step in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break
            pair, count = stats.most_common(1)[0]
            if count < min_freq:
                break
            new_id = base_limit + len(self.merges)
            ids = self._merge(ids, pair, new_id)
            self.merges.append((pair[0], pair[1], new_id))
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

        actual_vocab_size = base_limit + len(self.merges)
        self.vocab_size = actual_vocab_size
        ratio = round(initial_len / max(1, len(ids)), 2)
        return {
            "vocab_size": actual_vocab_size,
            "learned_merges": len(self.merges),
            "initial_bytes": initial_len,
            "compressed_tokens": len(ids),
            "compression_ratio": ratio,
            "special_tokens": self.special_tokens,
        }

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [b + self.byte_offset for b in text.encode("utf-8")]
        for a, b, new_id in self.merges:
            if len(ids) < 2:
                break
            ids = self._merge(ids, (a, b), new_id)
        if add_bos:
            ids = [self.special_to_id["<BOS>"]] + ids
        if add_eos:
            ids = ids + [self.special_to_id["<EOS>"]]
        return ids

    def decode(self, ids: List[int]) -> str:
        byte_chunks = bytearray()
        for tid in ids:
            if tid in self.id_to_special:
                continue
            b = self.vocab.get(tid)
            if b is not None:
                byte_chunks.extend(b)
        return byte_chunks.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        payload = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": self.merges,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NavinBPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(vocab_size=data["vocab_size"])
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._init_base_vocab()
        for a, b, new_id in tok.merges:
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok


if __name__ == "__main__":
    train_path = DATA_CLEAN_DIR / "train.txt"
    if not train_path.exists():
        raise FileNotFoundError("Run data/clean_data.py first.")
    text = train_path.read_text(encoding="utf-8")
    tokenizer = NavinBPETokenizer(vocab_size=1024)
    # Train on a representative slice so CPU training stays super fast
    stats = tokenizer.train(text[:45000], target_vocab_size=768, min_freq=3)
    save_path = TOKENIZER_DIR / "navin_bpe.json"
    tokenizer.save(save_path)
    sample = "Namaste! Navin AI हिंदी और English dono samajhta hai."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)
    assert decoded == sample, f"Roundtrip mismatch: {decoded!r}"
    stats["roundtrip_test"] = "PASS"
    stats["sample_tokens"] = len(encoded)
    (TOKENIZER_DIR / "tokenizer_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
