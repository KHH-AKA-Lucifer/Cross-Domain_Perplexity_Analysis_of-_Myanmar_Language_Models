"""
Step 4: Base Language Model train ခြင်း (3-gram LM)
=============================================================
General corpus ကို သုံးပြီး trigram language model တစ်ခုကို train ပါတယ်။

Backend နှစ်ခု ရှိ:
  1. KenLM (lmplz + build_binary command tool) — ပိုမြန်တယ်၊ industry standard
  2. Fallback (Python add-k trigram) — KenLM မရှိရင် auto-fallback

Trigram = ရှေ့က token ၂ လုံးကို ကြည့်ပြီး နောက်ထပ် token ဘာဖြစ်နိုင်လဲ ခန့်မှန်းတဲ့ model
P(w_n | w_{n-2}, w_{n-1})

Add-k smoothing = မြင်ဖူးခြင်းမရှိတဲ့ trigram တွေအတွက် probability သုညမဖြစ်အောင်
                  count တိုင်းမှာ k=0.1 ထပ်ပေါင်းပေးတဲ့ နည်းလမ်း
"""
from __future__ import annotations

from common import MODELS, TRAIN, AddKTrigramLM, available_kenlm, ensure_dirs, run_command, save_pickle


def main() -> None:
    ensure_dirs()
    # Step 3 က ဆောက်ထားတဲ့ general corpus ကို ယူပါ
    corpus = TRAIN / "general_train_corpus.txt"
    if not corpus.exists():
        raise FileNotFoundError(f"Missing training corpus: {corpus}. Run src/prepare_train_test.py first.")

    print("Step 5: Training base language model")
    if available_kenlm():
        # KenLM ရှိရင် — production-grade tool သုံးပါ
        print("LM backend: KenLM")
        arpa = MODELS / "base_3gram.arpa"          # လူဖတ်လို့ရတဲ့ ARPA format
        binary = MODELS / "base_3gram.binary"      # မြန်ဆန်တဲ့ binary format
        run_command(["lmplz", "-o", "3", "--text", str(corpus), "--arpa", str(arpa)])
        run_command(["build_binary", str(arpa), str(binary)])
        (MODELS / "base_backend.txt").write_text("kenlm", encoding="utf-8")
    else:
        # KenLM မရှိရင် — pure Python LM ကို သုံးပါ (assignment ကို run နိုင်အောင်)
        print("LM backend: fallback Python add-k trigram")
        print("KenLM command-line tools lmplz/build_binary were not found.")
        lm = AddKTrigramLM(k=0.1)  # k=0.1 add-k smoothing
        lm.train(corpus)
        out = MODELS / "base_3gram_fallback.pkl"
        save_pickle(lm, out)
        (MODELS / "base_backend.txt").write_text("fallback", encoding="utf-8")
        print(f"Saved {out}")
        # Memory မပိုစေဖို့ token အရေအတွက် 2M ထိ cap ထားတယ်
        print(f"Fallback model trained on {lm.trained_tokens:,} tokens; full corpus has {lm.total_seen_tokens:,} tokens.")


if __name__ == "__main__":
    main()
