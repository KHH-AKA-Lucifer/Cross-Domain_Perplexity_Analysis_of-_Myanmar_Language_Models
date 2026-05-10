"""
Step 8: Experiment Summary Markdown ထုတ်ခြင်း
=============================================================
Pipeline တစ်ခုလုံးက ထုတ်ပေးတဲ့ ရလဒ်တွေကို စုပြီး
report ပုံစံ markdown ဖိုင် တစ်ခု ဆောက်ပါတယ်။

Output: results/experiment_summary.md
"""
from __future__ import annotations

from common import CLEANED, DOMAIN_TOKENIZED, MODELS, RESULTS, TEST, ensure_dirs, read_csv


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    """CSV row တွေကို markdown table string အဖြစ် ပြောင်းပါ"""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(row.get(col, "")) for col in columns) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def main() -> None:
    ensure_dirs()
    base_path = RESULTS / "base_ppl_results.csv"
    adapted_path = RESULTS / "base_vs_adapted_ppl.csv"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing {base_path}")
    if not adapted_path.exists():
        raise FileNotFoundError(f"Missing {adapted_path}")

    base_rows = read_csv(base_path)
    adapted_rows = read_csv(adapted_path)
    hardest = max(base_rows, key=lambda row: float(row["ppl"]))

    domain_lines = []
    for path in sorted(DOMAIN_TOKENIZED.glob("*.txt")):
        token_count = len(path.read_text(encoding="utf-8").split())
        domain_lines.append(f"- `{path.stem}`: {token_count} syllable tokens")

    cleaned_files = sorted(path.name for path in CLEANED.glob("*.txt"))
    backend = (MODELS / "base_backend.txt").read_text(encoding="utf-8").strip() if (MODELS / "base_backend.txt").exists() else "unknown"

    content = f"""# Myanmar LM Domain Adaptation Experiment Summary

## 1. Dataset/domain summary

Cleaned files processed:
{chr(10).join(f"- `{name}`" for name in cleaned_files)}

Domain-level tokenized data:
{chr(10).join(domain_lines)}

## 2. Cleaning note

The data was already cleaned before this pipeline. The cleaned files are read from `data/cleaned/`. Punctuation such as ပုဒ်ထီး (`၊`) and ပုဒ်မ (`။`) and unnecessary symbols were removed before syllable-level processing.

## 3. Tokenization method

The pipeline uses syllable-level tokenization. It first checks for possible Myanmar tokenization libraries, but uses the built-in regex fallback for reproducibility if no syllable breaker is available. The same tokenization is used for training and testing.

## 4. LM backend used

Backend: `{backend}`

KenLM command-line tools `lmplz` and `build_binary` must be installed separately if KenLM training is desired. If they are unavailable, this project uses a fallback pure-Python add-k smoothed trigram LM.

## 5. Test set design

The test sets use selected domains from `data/test/`. Each selected domain has exactly 200 syllable tokens, formatted as 10 lines with 20 syllable tokens per line. Test data is held out from training.

Test files:
{chr(10).join(f"- `{path.name}`" for path in sorted(TEST.glob("*_test.txt")))}

## 6. Base PPL result table

{markdown_table(base_rows, ["domain", "ppl", "token_count", "backend"])}

## 7. Hardest domain explanation

The hardest domain is `{hardest["domain"]}` because it has the highest base perplexity: `{hardest["ppl"]}`. Higher PPL means the domain is harder for the general-domain Myanmar language model.

## 8. Domain adaptation result table

{markdown_table(adapted_rows, ["domain", "base_ppl", "adapted_ppl", "ppl_change", "improved"])}

## 9. Short conclusion

The base model measures how well a general Myanmar syllable-level LM handles different domains. Domain adaptation duplicates additional training data from the hardest domain, then reevaluates the same held-out test sets. Improvement is shown when adapted PPL is lower than base PPL.
"""

    out = RESULTS / "experiment_summary.md"
    out.write_text(content, encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
