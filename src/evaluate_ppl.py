"""
Step 5: Perplexity (PPL) တိုင်းတာခြင်း
=============================================================
Base LM ကို ဒိုမိန်း ၃ ခုရဲ့ test set တစ်ခုစီနဲ့ စမ်းပြီး
PPL ကို တိုင်းပါတယ်။

Perplexity ဆိုတာ ဘာလဲ?
  * Model က test data ကို ဘယ်လောက် ထူးဆန်းတယ်လို့ ထင်လဲဆိုတာ တိုင်းတဲ့ ကိန်း
  * PPL နည်းရင် model က ဒိုမိန်းကို ပိုနားလည်ပါတယ် (ပိုကောင်းပါတယ်)
  * PPL များရင် model က ဒိုမိန်းနဲ့ ကိုက်မှု နည်းပါတယ် (ပိုခက်ပါတယ်)
  * Formula: PPL = exp(- (1/N) * Σ log P(token))

Output: results/base_ppl_results.csv
"""
from __future__ import annotations

import math
import subprocess

from common import MODELS, RESULTS, TEST, ensure_dirs, load_pickle, print_table, read_tokens, write_csv


def evaluate_fallback(model_path, test_path) -> float:
    """Pure-Python LM နဲ့ PPL တိုင်း"""
    lm = load_pickle(model_path)
    return lm.perplexity(read_tokens(test_path))


def evaluate_kenlm(binary_path, test_path) -> float:
    """KenLM query command နဲ့ PPL တိုင်း — output ထဲက 'Perplexity including OOVs' ကို ဖမ်း"""
    result = subprocess.run(["query", str(binary_path)], input=test_path.read_text(encoding="utf-8"), text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        if "Perplexity including OOVs" in line:
            return float(line.split()[-1])
    raise RuntimeError("Could not parse KenLM query output")


def main() -> None:
    ensure_dirs()
    # Step 4 မှာ သုံးခဲ့တဲ့ backend ဖတ်ပါ (kenlm သို့ fallback)
    backend = (MODELS / "base_backend.txt").read_text(encoding="utf-8").strip()
    test_files = sorted(TEST.glob("*_test.txt"))
    if not test_files:
        raise FileNotFoundError(f"No test files found in {TEST}. Run src/prepare_train_test.py first.")

    rows = []
    print("Step 6: Computing base perplexity")
    for test_path in test_files:
        domain = test_path.stem.replace("_test", "")
        tokens = read_tokens(test_path)
        # Sanity check — assignment က fair comparison အတွက် 200 token ပဲ တိတိ လိုအပ်တယ်
        if len(tokens) != 200:
            print(f"WARNING: {test_path.name} has {len(tokens)} tokens, expected 200.")

        # Backend အလိုက် PPL တွက်ပါ
        if backend == "kenlm":
            ppl = evaluate_kenlm(MODELS / "base_3gram.binary", test_path)
        else:
            ppl = evaluate_fallback(MODELS / "base_3gram_fallback.pkl", test_path)

        rows.append({"domain": domain, "ppl": f"{ppl:.4f}", "token_count": len(tokens), "backend": backend})

    # ရလဒ်တွေကို CSV သိမ်းပြီး စားပွဲပုံစံ ပြသပါ
    write_csv(RESULTS / "base_ppl_results.csv", rows, ["domain", "ppl", "token_count", "backend"])
    print_table(rows, ["domain", "ppl", "token_count", "backend"])
    print(f"Saved {RESULTS / 'base_ppl_results.csv'}")


if __name__ == "__main__":
    main()
