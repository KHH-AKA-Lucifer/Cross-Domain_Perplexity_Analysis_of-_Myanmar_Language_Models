"""
Step 6: ရလဒ်တွေကို Bar Chart နဲ့ ပြသခြင်း
=============================================================
PPL ရလဒ်တွေကို ကြီးစဉ်ငယ်စဉ် စဉ်ပြီး bar chart ဆွဲတယ်။
ဘယ်ဒိုမိန်းက "အခက်ဆုံး" (PPL အများဆုံး) လဲ မြင်သာအောင် —
domain adaptation လုပ်ရမယ့် target ကို ရှာဖို့ပါ။

Output:
  - results/base_ppl_results_sorted.csv (PPL အလိုက် စဉ်ထား)
  - results/base_ppl_bar_chart.png (graph)
"""
from __future__ import annotations

from common import RESULTS, ensure_dirs, read_csv, simple_bar_chart_png, write_csv


def main() -> None:
    ensure_dirs()
    path = RESULTS / "base_ppl_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run src/evaluate_ppl.py first.")

    # PPL များ -> နည်း အစီအစဉ်နဲ့ စဉ်ပါ (အခက်ဆုံးက ဘယ်ဖက်)
    rows = read_csv(path)
    sorted_rows = sorted(rows, key=lambda row: float(row["ppl"]), reverse=True)
    write_csv(RESULTS / "base_ppl_results_sorted.csv", sorted_rows, ["domain", "ppl", "token_count", "backend"])

    # Chart ဆွဲဖို့ label နဲ့ value list ကို ပြင်ပါ
    labels = [row["domain"] for row in sorted_rows]
    values = [float(row["ppl"]) for row in sorted_rows]
    simple_bar_chart_png(RESULTS / "base_ppl_bar_chart.png", labels, values, "Base Myanmar LM Perplexity by Domain", "Perplexity")
    print(f"Saved {RESULTS / 'base_ppl_results_sorted.csv'}")
    print(f"Saved {RESULTS / 'base_ppl_bar_chart.png'}")


if __name__ == "__main__":
    main()
