"""
run_pipeline.py — Pipeline တစ်ခုလုံး execute ဖို့ entry point
=============================================================
src/01 ... src/08 အထိ scripts တွေကို အစဉ်လိုက် run ပါတယ်။

Run ဖို့:    python3 run_pipeline.py

အစီအစဉ်:
  1. data/cleaned/ ထဲ ဖိုင်ရှိမရှိ စစ်ပါ (မရှိရင် datasets/ ကနေ ကူးယူ)
  2. လိုအပ်တဲ့ folder အားလုံး ဆောက်ပါ
  3. src/01 -> 08 အစဉ်လိုက် run ပါ
  4. Final summary ပြသပါ
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def ensure_cleaned_inputs() -> None:
    cleaned = ROOT / "data" / "cleaned"
    cleaned.mkdir(parents=True, exist_ok=True)
    if list(cleaned.glob("*.txt")):
        return

    legacy = ROOT / "datasets"
    if legacy.exists():
        copied = 0
        for path in legacy.glob("*cleaned.txt"):
            shutil.copy2(path, cleaned / path.name)
            copied += 1
        if copied:
            print(f"Copied {copied} cleaned files from datasets/ to data/cleaned/.")
            return
    raise FileNotFoundError("No cleaned files found in data/cleaned/ and no legacy datasets/*cleaned.txt files to copy.")


def run(script: str) -> None:
    path = ROOT / script
    print("\n" + "=" * 80)
    print(f"Running {script}")
    print("=" * 80)
    subprocess.run([sys.executable, str(path)], check=True)


def final_summary() -> None:
    from src.common import RESULTS, TEST, read_csv

    cleaned_count = len(list((ROOT / "data" / "cleaned").glob("*.txt")))
    test_domains = [path.stem.replace("_test", "") for path in sorted(TEST.glob("*_test.txt"))]
    base_rows = read_csv(RESULTS / "base_ppl_results.csv")
    comparison_rows = read_csv(RESULTS / "base_vs_adapted_ppl.csv")
    hardest = max(base_rows, key=lambda row: float(row["ppl"]))

    print("\n" + "=" * 80)
    print("Final Pipeline Summary")
    print("=" * 80)
    print(f"Cleaned files processed: {cleaned_count}")
    print(f"Selected test domains: {', '.join(test_domains)}")
    print("\nBase PPL table:")
    for row in base_rows:
        print(f"  {row['domain']}: PPL={row['ppl']} tokens={row['token_count']} backend={row['backend']}")
    print(f"\nHardest domain: {hardest['domain']} (PPL={hardest['ppl']})")
    print("\nAdapted PPL results:")
    for row in comparison_rows:
        print(f"  {row['domain']}: base={row['base_ppl']} adapted={row['adapted_ppl']} change={row['ppl_change']} improved={row['improved']}")
    print("\nGenerated result files:")
    for name in [
        "base_ppl_results.csv",
        "base_ppl_bar_chart.png",
        "adapted_ppl_results.csv",
        "base_vs_adapted_ppl.csv",
        "base_vs_adapted_ppl_bar_chart.png",
        "domain_adaptation_summary.txt",
        "experiment_summary.md",
    ]:
        print(f"  - {RESULTS / name}")


def main() -> None:
    ensure_cleaned_inputs()
    for folder in ["data/tokenized", "data/train", "data/test", "models", "results", "src", "notebook", "report"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    scripts = [
        "src/syllable_tokenize.py",
        "src/build_domain_files.py",
        "src/prepare_train_test.py",
        "src/train_lm.py",
        "src/evaluate_ppl.py",
        "src/visualize_results.py",
        "src/domain_adaptation.py",
        "src/generate_summary.py",
    ]
    for script in scripts:
        run(script)
    final_summary()


if __name__ == "__main__":
    main()
