"""
Step 7: Domain Adaptation (PPL လျော့အောင် ကြိုးစားခြင်း)
=============================================================
Base LM က အခက်ဆုံးလို့ သတ်မှတ်ထားတဲ့ ဒိုမိန်းအတွက် PPL ကို
လျော့ကျအောင် adaptation လုပ်ပါတယ်။

Strategy: "Data Up-weighting"
  Adapted corpus = [hardest_domain training data] + [general corpus]
  -> ဒိုမိန်းရဲ့ စကားလုံးပုံစံတွေက model ထဲမှာ ပိုလေးနက်လာတယ်
  -> ဒါပေမယ့် general knowledge ကိုလည်း မပျောက်စေချင်လို့ general data ကို နောက်က ထည့်ထားပါတယ်

Note: Fallback model က training token 2M cap ထားတာကြောင့်
      hardest domain ရဲ့ data ကို အရင်ထည့် (၎င်း data ကို
      ပိုမြင်ဖူးအောင်) ဖြစ်အောင် sequence ကို စီထားပါတယ်။

Output:
  - results/adapted_ppl_results.csv
  - results/base_vs_adapted_ppl.csv (နှိုင်းယှဉ်ဇယား)
  - results/base_vs_adapted_ppl_bar_chart.png
  - results/domain_adaptation_summary.txt
"""
from __future__ import annotations

from pathlib import Path

from common import (
    MODELS,
    RESULTS,
    TEST,
    TRAIN,
    AddKTrigramLM,
    available_kenlm,
    ensure_dirs,
    grouped_bar_chart_png,
    load_pickle,
    print_table,
    read_csv,
    read_tokens,
    run_command,
    save_pickle,
    write_csv,
)


def train_adapted_model(hardest_domain: str) -> tuple[str, Path]:
    """Hardest domain ကို target လုပ်ပြီး adapted LM တစ်ခု train ပါ"""
    general = TRAIN / "general_train_corpus.txt"
    domain_train = TRAIN / f"{hardest_domain}_train.txt"
    adapted_corpus = TRAIN / f"adapted_{hardest_domain}_train_corpus.txt"

    if not general.exists():
        raise FileNotFoundError(f"Missing {general}")
    if not domain_train.exists():
        raise FileNotFoundError(f"Missing {domain_train}; cannot adapt to {hardest_domain}")

    # ဒိုမိန်း data ကို အစက ထား — fallback LM က training stream ကို cap ထားတာကြောင့်
    # ဒိုမိန်း data က ဦးစားပေး train ဖြစ်အောင်
    adapted_corpus.write_text(
        domain_train.read_text(encoding="utf-8") + "\n" + general.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print(f"Saved adapted corpus: {adapted_corpus}")

    if available_kenlm():
        backend = "kenlm"
        arpa = MODELS / f"adapted_{hardest_domain}_3gram.arpa"
        binary = MODELS / f"adapted_{hardest_domain}_3gram.binary"
        run_command(["lmplz", "-o", "3", "--text", str(adapted_corpus), "--arpa", str(arpa)])
        run_command(["build_binary", str(arpa), str(binary)])
        model_path = binary
    else:
        backend = "fallback"
        lm = AddKTrigramLM(k=0.1)
        lm.train(adapted_corpus)
        model_path = MODELS / f"adapted_{hardest_domain}_3gram_fallback.pkl"
        save_pickle(lm, model_path)
        print(f"Saved adapted fallback model: {model_path}")

    return backend, model_path


def evaluate_fallback(model_path: Path, test_path: Path) -> float:
    lm = load_pickle(model_path)
    return lm.perplexity(read_tokens(test_path))


def evaluate_kenlm(binary_path: Path, test_path: Path) -> float:
    """KenLM query နဲ့ adapted model ရဲ့ PPL တိုင်း"""
    import subprocess
    result = subprocess.run(
        ["query", str(binary_path)],
        input=test_path.read_text(encoding="utf-8"),
        text=True,
        capture_output=True,
        check=True,
    )
    for line in result.stdout.splitlines():
        if "Perplexity including OOVs" in line:
            return float(line.split()[-1])
    raise RuntimeError("Could not parse KenLM query output")


def main() -> None:
    ensure_dirs()
    base_path = RESULTS / "base_ppl_results.csv"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing {base_path}. Run src/evaluate_ppl.py first.")

    # Base PPL ရလဒ် ဖတ်ပြီး PPL အများဆုံး ဒိုမိန်း ("hardest") ရှာပါ
    base_rows = read_csv(base_path)
    hardest = max(base_rows, key=lambda row: float(row["ppl"]))
    hardest_domain = hardest["domain"]
    base_hardest_ppl = float(hardest["ppl"])
    print("Step 8: Domain adaptation")
    print(f"Hardest domain: {hardest_domain} (base PPL={base_hardest_ppl:.4f})")

    # Hardest domain ကို target လုပ်ပြီး model တစ်ခု အသစ် train ပါ
    backend, model_path = train_adapted_model(hardest_domain)

    # Adapted model ကို test set ၃ ခုနဲ့ ပြန်စမ်း — PPL ပြောင်းလဲမှု ကြည့်ဖို့
    adapted_rows = []
    for test_path in sorted(TEST.glob("*_test.txt")):
        domain = test_path.stem.replace("_test", "")
        tokens = read_tokens(test_path)
        if backend == "kenlm":
            ppl = evaluate_kenlm(model_path, test_path)
        else:
            ppl = evaluate_fallback(model_path, test_path)
        adapted_rows.append({"domain": domain, "ppl": f"{ppl:.4f}", "token_count": len(tokens), "backend": backend})

    write_csv(RESULTS / "adapted_ppl_results.csv", adapted_rows, ["domain", "ppl", "token_count", "backend"])

    # Base နဲ့ Adapted PPL ကို တစ်ဇယားထဲ နှိုင်းယှဉ်ပါ
    # ppl_change < 0 ဆို model က တိုးတက်တယ်လို့ ဆိုလိုတယ်
    base_by_domain = {row["domain"]: float(row["ppl"]) for row in base_rows}
    comparison = []
    for row in adapted_rows:
        domain = row["domain"]
        base_ppl = base_by_domain[domain]
        adapted_ppl = float(row["ppl"])
        change = adapted_ppl - base_ppl  # အနုတ်လက္ခဏာ -> တိုးတက်
        comparison.append(
            {
                "domain": domain,
                "base_ppl": f"{base_ppl:.4f}",
                "adapted_ppl": f"{adapted_ppl:.4f}",
                "ppl_change": f"{change:.4f}",
                "improved": str(adapted_ppl < base_ppl),
            }
        )

    write_csv(RESULTS / "base_vs_adapted_ppl.csv", comparison, ["domain", "base_ppl", "adapted_ppl", "ppl_change", "improved"])
    labels = [row["domain"] for row in comparison]
    grouped_bar_chart_png(
        RESULTS / "base_vs_adapted_ppl_bar_chart.png",
        labels,
        [float(row["base_ppl"]) for row in comparison],
        [float(row["adapted_ppl"]) for row in comparison],
    )

    adapted_hardest = next(row for row in comparison if row["domain"] == hardest_domain)
    decreased = adapted_hardest["improved"] == "True"
    summary = (
        f"Domain Adaptation Summary\n"
        f"=========================\n\n"
        f"Hardest domain: {hardest_domain}\n"
        f"Base PPL of hardest domain: {adapted_hardest['base_ppl']}\n"
        f"Adapted PPL of hardest domain: {adapted_hardest['adapted_ppl']}\n"
        f"PPL decreased: {decreased}\n\n"
        f"Interpretation: the adapted model gives extra weight to training text from the hardest domain "
        f"without using its test set. If PPL decreased, the added in-domain syllable patterns likely made "
        f"the model better matched to that domain. If PPL did not decrease, the fallback n-gram model may "
        f"already have enough coverage from the general corpus, or the held-out test text may differ from "
        f"the extra domain training data.\n"
    )
    (RESULTS / "domain_adaptation_summary.txt").write_text(summary, encoding="utf-8")

    print_table(comparison, ["domain", "base_ppl", "adapted_ppl", "ppl_change", "improved"])
    print(f"Saved {RESULTS / 'adapted_ppl_results.csv'}")
    print(f"Saved {RESULTS / 'base_vs_adapted_ppl.csv'}")
    print(f"Saved {RESULTS / 'domain_adaptation_summary.txt'}")


if __name__ == "__main__":
    main()
