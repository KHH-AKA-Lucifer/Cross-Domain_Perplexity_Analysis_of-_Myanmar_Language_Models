"""
Step 3: Train/Test set ပြင်ဆင်ခြင်း (Fair split)
=============================================================
Assignment ရဲ့ အရေးကြီးဆုံး အပိုင်း — fair comparison လုပ်နိုင်ဖို့:
  * Test set တိုင်းမှာ syllable token အရေအတွက် တူရမယ် (200 လုံး)
  * စာကြောင်းရေတိုင်းမှာ syllable 20 လုံး စီ (10 lines × 20 = 200)
  * Test data က train data နဲ့ မထပ်ရဘူး (held-out)

အလုပ်လုပ်ပုံ:
  1. ဒိုမိန်းတိုင်းကို စစ်ပြီး token အရေအတွက် 300 အောက်ဆို ကျော်လိုက်
  2. ဒိုမိန်း ၃ ခု ရွေး (news, religious, proverb ကို ဦးစားပေး)
  3. ရွေးထားတဲ့ ဒိုမိန်းတွေကနေ random index 200 ကို test အဖြစ်ထုတ်
  4. ကျန် token အားလုံးက train ဖြစ်တယ်
  5. ဒိုမိန်းအားလုံးရဲ့ train data ကို ပေါင်းပြီး general_train_corpus.txt ဆောက်တယ်
"""
from __future__ import annotations

import random

from common import DOMAIN_TOKENIZED, PREFERRED_TEST_DOMAINS, TEST, TRAIN, count_tokens, ensure_dirs, iter_tokens, write_tokens_as_lines


TEST_TOKENS = 200          # Test set တစ်ခုစီမှာ syllable 200 လုံး (assignment လိုအပ်ချက်)
TOKENS_PER_LINE = 20       # တစ်လိုင်းမှာ syllable 20 လုံး -> စုစုပေါင်း 10 လိုင်း
MIN_DOMAIN_TOKENS = 300    # ဒိုမိန်းတစ်ခု အသုံးပြုဖို့ အနည်းဆုံးလိုအပ်တဲ့ token အရေအတွက်
SEED = 42                  # Reproducibility အတွက် random seed


def main() -> None:
    ensure_dirs()
    domain_files = sorted(DOMAIN_TOKENIZED.glob("*.txt"))
    if not domain_files:
        raise FileNotFoundError(f"No domain files found in {DOMAIN_TOKENIZED}. Run src/build_domain_files.py first.")

    # ဒိုမိန်းတိုင်းရဲ့ token အရေအတွက်ကို ရေတွက်၊ နည်းတဲ့ ဒိုမိန်းတွေ ကျော်ပါ
    domain_counts = {}
    for path in domain_files:
        token_count = count_tokens(path)
        if token_count < MIN_DOMAIN_TOKENS:
            print(f"WARNING: skipping {path.stem}; only {token_count} tokens (< {MIN_DOMAIN_TOKENS})")
            continue
        domain_counts[path.stem] = token_count

    # Test အတွက် ဒိုမိန်း ၃ ခု ရွေးပါ (news, religious, proverb ဦးစားပေး)
    selected = [domain for domain in PREFERRED_TEST_DOMAINS if domain in domain_counts]
    for domain in sorted(domain_counts):
        if len(selected) >= 3:
            break
        if domain not in selected:
            selected.append(domain)

    if len(selected) < 3:
        raise ValueError(f"Need at least 3 domains with >= {MIN_DOMAIN_TOKENS} tokens; found {selected}")

    print("Step 4: Preparing fair train/test split")
    print("Selected test domains:", ", ".join(selected))

    total_train = 0
    domain_train_paths = []

    # ဒိုမိန်းတစ်ခုချင်းအတွက် train/test ခွဲထုတ်ပါ
    for domain, token_count in sorted(domain_counts.items()):
        domain_path = DOMAIN_TOKENIZED / f"{domain}.txt"

        # Test အတွက် ရွေးထားတဲ့ ဒိုမိန်းဆို random index 200 ထုတ်ပါ
        test_indices = set()
        if domain in selected:
            rng = random.Random(f"{SEED}-{domain}")  # Domain အလိုက် seed တူအောင်
            test_indices = set(rng.sample(range(token_count), TEST_TOKENS))

        test_pairs = []
        train_buffer = []
        train_count = 0
        train_path = TRAIN / f"{domain}_train.txt"
        with train_path.open("w", encoding="utf-8") as train_out:
            # Token တိုင်းကို လှည့်ပါ — test_indices ထဲကဆို test, မဟုတ်ရင် train
            for idx, token in enumerate(iter_tokens(domain_path)):
                if idx in test_indices:
                    test_pairs.append((idx, token))
                    continue
                train_buffer.append(token)
                train_count += 1
                # Buffer ၁၀၀ ပြည့်ရင် တစ်လိုင်း ရေး (ဖိုင်ရဲ့ memory မပိုစေဖို့)
                if len(train_buffer) == 100:
                    train_out.write(" ".join(train_buffer) + "\n")
                    train_buffer = []
            if train_buffer:
                train_out.write(" ".join(train_buffer) + "\n")

        if domain in selected:
            # Test token တွေကို မူရင်း index အတိုင်း စဉ်ပါ — order က deterministic ဖြစ်အောင်
            ordered_test_tokens = [token for _, token in sorted(test_pairs, key=lambda item: item[0])]
            # တစ်လိုင်း 20 token စီနဲ့ 10 လိုင်း ရေးပါ (assignment သတ်မှတ်ချက်)
            write_tokens_as_lines(ordered_test_tokens, TEST / f"{domain}_test.txt", TOKENS_PER_LINE)
            print(f"  test {domain}: {len(ordered_test_tokens)} tokens -> {TEST / f'{domain}_test.txt'}")

        domain_train_paths.append(train_path)
        total_train += train_count
        print(f"  train {domain}: {train_count} tokens")

    # ဒိုမိန်းအားလုံးရဲ့ train data ကို ပေါင်းပြီး general corpus တစ်ခု ဆောက်ပါ
    # ဒါက base LM ကို သင်ပေးဖို့ အသုံးပြုမယ်
    general_path = TRAIN / "general_train_corpus.txt"
    with general_path.open("w", encoding="utf-8") as general_out:
        for train_path in domain_train_paths:
            with train_path.open("r", encoding="utf-8") as src:
                for line in src:
                    general_out.write(line)

    print(f"Total training token count: {total_train}")


if __name__ == "__main__":
    main()
