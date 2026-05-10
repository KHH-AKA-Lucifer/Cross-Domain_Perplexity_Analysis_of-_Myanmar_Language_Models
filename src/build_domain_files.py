"""
Step 2: Domain အလိုက် စုစည်းခြင်း (Build domain-level files)
=============================================================
Tokenize ပြီးသား ဖိုင်တွေကို file name ကို ကြည့်ပြီး
ဒိုမိန်း (news, religious, literary စသည်) အလိုက် စုပါတယ်။

ဥပမာ: bible_cleaned_syllable.txt + nlt_cleaned_syllable.txt + quaran_cleaned_syllable.txt
      -> data/tokenized/domains/religious.txt

ဒိုမိန်း mapping ကို common.py ထဲက DOMAIN_KEYWORDS မှာ သတ်မှတ်ထားပါတယ်။
"""
from __future__ import annotations

from collections import defaultdict

from common import DOMAIN_TOKENIZED, TOKENIZED, ensure_dirs, infer_domain


def main() -> None:
    ensure_dirs()
    DOMAIN_TOKENIZED.mkdir(parents=True, exist_ok=True)
    # Step 1 က ထုတ်ပေးထားတဲ့ syllable-tokenize ပြီးသား ဖိုင်တွေ ရှာပါ
    files = sorted(TOKENIZED.glob("*_syllable.txt"))
    if not files:
        raise FileNotFoundError(f"No tokenized files found in {TOKENIZED}. Run src/syllable_tokenize.py first.")

    # File name ကြည့်ပြီး ဒိုမိန်း ခွဲ (ဥပမာ "bible" -> religious)
    grouped = defaultdict(list)
    print("Step 3: Building domain-level tokenized files")
    for file_path in files:
        domain = infer_domain(file_path.name)
        grouped[domain].append(file_path)
        print(f"  {file_path.name} -> {domain}")

    # ဒိုမိန်းတစ်ခုချင်းအတွက် ဒိုမိန်းထဲက ဖိုင်အားလုံးကို ပေါင်းထုတ်ပါ
    for domain, paths in sorted(grouped.items()):
        out_path = DOMAIN_TOKENIZED / f"{domain}.txt"
        token_count = 0
        with out_path.open("w", encoding="utf-8") as dst:
            for path in paths:
                with path.open("r", encoding="utf-8") as src:
                    for line in src:
                        tokens = line.split()
                        if not tokens:
                            continue
                        token_count += len(tokens)
                        dst.write(" ".join(tokens) + "\n")
        print(f"Saved {out_path}: {token_count} tokens from {len(paths)} file(s)")


if __name__ == "__main__":
    main()
