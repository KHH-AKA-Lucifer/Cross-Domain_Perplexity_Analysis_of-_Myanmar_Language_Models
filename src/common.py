"""
common.py — Shared utilities for the pipeline
=============================================================
Pipeline script အားလုံး အသုံးပြုတဲ့ shared code တွေ:
  * Folder path constants (ROOT, DATA, CLEANED, ...)
  * Domain keyword mapping (file name -> domain ပြောင်းတဲ့ logic)
  * Myanmar syllable regex (sylbreak တုပထားတဲ့ pattern)
  * AddKTrigramLM class (KenLM မရှိရင် fallback model)
  * Bar chart utilities (matplotlib သို့ pure-Python PNG fallback)
"""
from __future__ import annotations

import csv
import math
import pickle
import random
import re
import shutil
import subprocess
import zlib
from collections import Counter, defaultdict
from pathlib import Path


# ============ Folder paths ============
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLEANED = DATA / "cleaned"                      # ရှင်းလင်းပြီးသား input corpus
TOKENIZED = DATA / "tokenized"                  # syllable ဖြတ်ပြီးသား data
DOMAIN_TOKENIZED = TOKENIZED / "domains"        # ဒိုမိန်းအလိုက် ပေါင်းထားတဲ့ data
TRAIN = DATA / "train"                          # training corpus
TEST = DATA / "test"                            # 200-token test set ၃ ခု
MODELS = ROOT / "models"                        # train ပြီးတဲ့ LM .pkl/.binary
RESULTS = ROOT / "results"                      # CSV ရလဒ်တွေ + bar chart

# ============ Domain mapping ============
# File name keyword -> domain \u1021\u1019\u100A\u103A (\u1025\u1015\u1019\u102C "bible_cleaned.txt" -> "religious")
DOMAIN_KEYWORDS = {
    "news": ("news",),
    "religious": ("quran", "quaran", "koran", "bible", "religion", "religious", "buddhist"),
    "proverb": ("proverb", "proverbs"),
    "literary": ("literary", "literature", "novel"),
    "social_media": ("facebook", "social", "comment"),
    "medical": ("medical", "health"),
    "legal": ("legal", "law"),
    "wiki": ("wiki", "mmwiki", "wikipedia"),
    "mypos": ("mypos",),
    "nlt": ("nlt",),
}

# Test set \u1043 \u1001\u102F \u101B\u103D\u1031\u1038\u1010\u1032\u1037\u1021\u1001\u102B \u1026\u1038\u1005\u102C\u1038\u1015\u1031\u1038\u1010\u1032\u1037 \u1012\u102D\u102F\u1019\u102D\u1014\u103A\u1038\u1010\u103D\u1031
PREFERRED_TEST_DOMAINS = ("news", "religious", "proverb")

# \u1019\u103C\u1014\u103A\u1019\u102C syllable \u1016\u1019\u103A\u1038\u1010\u1032\u1037 regex (sylbreak \u101B\u1032\u1037 logic \u1000\u102D\u102F Unicode range \u1014\u1032\u1037 \u1010\u102F\u1015\u1011\u102C\u1038):
#   * \u1015\u1011\u1019 alternative: \u1041\u1040\u1044\u1040-\u1041\u1040\u1044\u1049 \u1002\u100F\u1014\u103A\u1038\u1010\u103D\u1031
#   * \u1012\u102F\u1010\u102D\u101A alternative: \u1017\u103B\u100A\u103A\u1038\u1010\u1005\u103A\u101C\u102F\u1036\u1038 + \u1014\u1031\u102C\u1000\u103A\u1000 \u1006\u103D\u1032/\u101E\u1010\u103A/\u1005\u101E\u100A\u103A \u1006\u1000\u103A\u1014\u102D\u102F\u1004\u103A\u1010\u1032\u1037 \u1005\u102C\u101C\u102F\u1036\u1038\u1010\u103D\u1031
MYANMAR_TOKEN_RE = re.compile(
    r"[\u1040-\u1049]+|"
    r"[\u1000-\u102A\u103F-\u1049\u1050-\u1055\uA9E0-\uA9FF\uAA60-\uAA7F]"
    r"[\u102B-\u103E\u1056-\u105F\u1060-\u109F]*"
)


def ensure_dirs() -> None:
    for path in [CLEANED, TOKENIZED, DOMAIN_TOKENIZED, TRAIN, TEST, MODELS, RESULTS, ROOT / "src", ROOT / "notebook", ROOT / "report"]:
        path.mkdir(parents=True, exist_ok=True)


def infer_domain(filename: str) -> str:
    name = filename.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(keyword in name for keyword in keywords):
            return domain
    return Path(filename).stem.lower().replace("_cleaned", "").replace("_syllable", "")


def read_tokens(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split()


def write_tokens_as_lines(tokens: list[str], path: Path, tokens_per_line: int = 20) -> None:
    lines = [" ".join(tokens[i : i + tokens_per_line]) for i in range(0, len(tokens), tokens_per_line)]
    path.write_text("\n".join(lines), encoding="utf-8")


def iter_tokens(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            for token in line.split():
                yield token


def count_tokens(path: Path) -> int:
    return sum(1 for _ in iter_tokens(path))


def syllable_tokenize_line(text: str) -> list[str]:
    return [match.group(0) for match in MYANMAR_TOKEN_RE.finditer(text)]


def available_kenlm() -> bool:
    return shutil.which("lmplz") is not None and shutil.which("build_binary") is not None


def run_command(args: list[str]) -> None:
    print("Running:", " ".join(args))
    subprocess.run(args, check=True)


class AddKTrigramLM:
    """
    KenLM မရှိရင် သုံးတဲ့ pure-Python add-k smoothed trigram LM။
    P(w | prev2, prev1) = (count(prev2, prev1, w) + k) / (count(prev2, prev1) + k * |V|)

    Memory မပိုစေဖို့ training token အရေအတွက်ကို max_train_tokens (default 2M) ထိ cap ထားတယ်။
    """

    def __init__(self, k: float = 0.1, max_train_tokens: int = 2_000_000):
        self.k = k
        self.max_train_tokens = max_train_tokens
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.trigram_counts: Counter[tuple[str, str, str]] = Counter()
        self.context_counts: Counter[tuple[str, str]] = Counter()
        self.vocab: set[str] = set()
        self.total_seen_tokens = 0
        self.trained_tokens = 0

    def train(self, corpus_path: Path) -> None:
        history = ["<s>", "<s>"]
        self.vocab.update(["<s>", "</s>", "<unk>"])
        for token in iter_tokens(corpus_path):
            if self.trained_tokens >= self.max_train_tokens:
                break
            self._observe_token(token, history)
        self._observe_token("</s>", history)
        self.vocab.add("<unk>")

        # Count total available tokens separately for transparent reporting.
        self.total_seen_tokens = count_tokens(corpus_path)

    def _observe_token(self, token: str, history: list[str]) -> None:
        prev2, prev1 = history[-2], history[-1]
        self.vocab.add(token)
        self.unigram_counts[token] += 1
        self.bigram_counts[(prev1, token)] += 1
        self.trigram_counts[(prev2, prev1, token)] += 1
        self.context_counts[(prev2, prev1)] += 1
        history.append(token)
        self.trained_tokens += 1

    def token_log_prob(self, prev2: str, prev1: str, token: str) -> float:
        token = token if token in self.vocab else "<unk>"
        vocab_size = max(len(self.vocab), 1)
        numerator = self.trigram_counts[(prev2, prev1, token)] + self.k
        denominator = self.context_counts[(prev2, prev1)] + self.k * vocab_size
        return math.log(numerator / denominator)

    def perplexity(self, tokens: list[str]) -> float:
        history = ["<s>", "<s>"]
        log_prob_sum = 0.0
        eval_tokens = tokens + ["</s>"]
        for token in eval_tokens:
            log_prob_sum += self.token_log_prob(history[-2], history[-1], token)
            history.append(token if token in self.vocab else "<unk>")
        return math.exp(-log_prob_sum / max(len(eval_tokens), 1))


def save_pickle(obj, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def print_table(rows: list[dict], columns: list[str]) -> None:
    widths = {col: max(len(col), *(len(str(row.get(col, ""))) for row in rows)) for col in columns}
    print(" | ".join(col.ljust(widths[col]) for col in columns))
    print("-+-".join("-" * widths[col] for col in columns))
    for row in rows:
        print(" | ".join(str(row.get(col, "")).ljust(widths[col]) for col in columns))


def simple_bar_chart_png(path: Path, labels: list[str], values: list[float], title: str, ylabel: str) -> None:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(labels, values, color="#4C78A8")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Domain")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return
    except Exception as exc:
        print(f"matplotlib unavailable, writing fallback PNG chart: {exc}")

    # Minimal valid PNG fallback. Draws plain RGB bars without text labels.
    width, height = 900, 500
    margin_left, margin_bottom, margin_top, margin_right = 70, 70, 50, 30
    pixels = bytearray([255, 255, 255] * width * height)

    def set_pixel(x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            idx = (y * width + x) * 3
            pixels[idx : idx + 3] = bytes(color)

    def rect(x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        for y in range(max(0, y0), min(height, y1)):
            for x in range(max(0, x0), min(width, x1)):
                set_pixel(x, y, color)

    # axes
    for x in range(margin_left, width - margin_right):
        set_pixel(x, height - margin_bottom, (0, 0, 0))
    for y in range(margin_top, height - margin_bottom):
        set_pixel(margin_left, y, (0, 0, 0))

    max_value = max(values) if values else 1.0
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    n = max(len(values), 1)
    slot = chart_width / n
    for i, value in enumerate(values):
        bar_height = int((value / max_value) * (chart_height - 10))
        x0 = int(margin_left + i * slot + slot * 0.2)
        x1 = int(margin_left + (i + 1) * slot - slot * 0.2)
        y0 = height - margin_bottom - bar_height
        y1 = height - margin_bottom
        rect(x0, y0, x1, y1, (76, 120, 168))

    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        return (
            len(data).to_bytes(4, "big")
            + chunk_type
            + data
            + zlib.crc32(chunk_type + data).to_bytes(4, "big")
        )

    raw = b"".join(b"\x00" + pixels[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00")
        + png_chunk(b"IDAT", zlib.compress(raw, 9))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def grouped_bar_chart_png(path: Path, labels: list[str], base_values: list[float], adapted_values: list[float]) -> None:
    try:
        import matplotlib.pyplot as plt

        x = list(range(len(labels)))
        width = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar([i - width / 2 for i in x], base_values, width, label="Base", color="#4C78A8")
        ax.bar([i + width / 2 for i in x], adapted_values, width, label="Adapted", color="#F58518")
        ax.set_title("Base vs Adapted Myanmar LM Perplexity by Domain")
        ax.set_ylabel("Perplexity")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend()
        plt.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"matplotlib unavailable, writing fallback grouped PNG chart: {exc}")
        simple_bar_chart_png(path, labels, adapted_values, "Base vs Adapted Myanmar LM Perplexity by Domain", "Perplexity")
