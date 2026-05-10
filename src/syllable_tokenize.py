"""
Step 1: Syllable Tokenization (syllable အလိုက် ဖြတ်ခြင်း)
=============================================================
ရှင်းလင်းပြီးသား data/cleaned/*.txt ဖိုင်တွေကို ယူပြီး
မြန်မာစာကို syllable (သက္ကရာဇ် တစ်လုံးချင်း) အလိုက် ဖြတ်ပါတယ်။

ဥပမာ: "မင်္ဂလာပါ" -> ["မင်္ဂ", "လာ", "ပါ"]

Output: data/tokenized/<name>_syllable.txt
        (token တွေကို space ခြားပြီး ထည့်ထားတယ်)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from common import CLEANED, TOKENIZED, ensure_dirs, syllable_tokenize_line


def detect_tokenizer_backend() -> str:
    # Tokenizer library ရှိရင် သုံးနိုင်ပေမယ့်၊ reproducibility အတွက် regex fallback ကိုပဲ သုံးပါတယ်။
    # (ဘယ် machine မှာမဆို တူညီတဲ့ ရလဒ် ထွက်အောင်)
    for module_name in ("myanmartools", "python_myanmar", "sylbreak"):
        if importlib.util.find_spec(module_name) is not None:
            return f"available library detected: {module_name}; using regex fallback for reproducibility"
    return "regex fallback"


def main() -> None:
    ensure_dirs()
    # data/cleaned/ ထဲက ရှင်းလင်းပြီး corpus ဖိုင်တွေ အားလုံးကို ရှာပါ
    files = sorted(CLEANED.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No cleaned .txt files found in {CLEANED}")

    print("Step 1/2: Syllable tokenization")
    print(f"Tokenizer backend: {detect_tokenizer_backend()}")
    print("Detected cleaned files:")
    for file_path in files:
        print(f"  - {file_path.name}")

    # Corpus တိုင်းကို syllable အလိုက် ဖြတ်ပြီး data/tokenized/ ထဲ သိမ်းပါ
    for file_path in files:
        out_path = TOKENIZED / f"{file_path.stem}_syllable.txt"
        token_count = 0
        with file_path.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
            for line in src:
                # လိုင်းတစ်ခုစီကို syllable token list အဖြစ် ပြောင်းပါ
                tokens = syllable_tokenize_line(line)
                if not tokens:
                    continue  # အလွတ်လိုင်းတွေကို ကျော်ပါ
                token_count += len(tokens)
                # Token တွေကို space ခြားပြီး တစ်လိုင်းချင်း ရေးပါ
                dst.write(" ".join(tokens) + "\n")
        print(f"Saved {out_path}: {token_count} syllable tokens")


if __name__ == "__main__":
    main()
