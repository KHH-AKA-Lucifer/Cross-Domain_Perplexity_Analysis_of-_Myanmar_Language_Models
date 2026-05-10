# Cross-Domain Perplexity Analysis of Myanmar Language Models

**Assignment 5 — Domain Adaptation with Language Model**
**Theme:** LM Evaluation + Domain Analysis

---

## ပရောဂျက် ရည်ရွယ်ချက် (Objective)

General domain မြန်မာစာ Language Model (LM) တစ်ခုက ဒိုမိန်း မတူညီသော စာသား
(သတင်း၊ ဘာသာရေး၊ စကားပုံ စသည်) တွေပေါ်မှာ ဘယ်လောက် ကောင်းကောင်း လုပ်နိုင်လဲ —
ဆိုတာကို **Perplexity (PPL)** နဲ့ တိုင်းကြည့်ပြီး၊ PPL လျော့အောင်
**domain adaptation** လုပ်ကြည့်တဲ့ စမ်းသပ်မှု ဖြစ်ပါတယ်။

---

## Repository ဖွဲ့စည်းပုံ

```
.
├── data_cleaning/
│   └── data_cleaning.ipynb        # Step 1-2: data ရှာခြင်း + ရှင်းလင်းခြင်း
├── data/
│   ├── cleaned/                   # ရှင်းပြီးသား corpus 8 ခု
│   ├── tokenized/                 # syllable ဖြတ်ပြီးသား corpus
│   │   └── domains/               # ဒိုမိန်းအလိုက် ပေါင်းထားတာ
│   ├── train/                     # training corpus (general + per-domain)
│   └── test/                      # 200-syllable test set ၃ ခု
├── models/
│   ├── base_3gram.arpa            # Base LM (KenLM, ARPA format)
│   ├── base_3gram.binary          # Base LM (KenLM, binary format)
│   ├── adapted_news_3gram.arpa    # Adapted LM
│   └── adapted_news_3gram.binary
├── results/
│   ├── base_ppl_results.csv
│   ├── base_ppl_bar_chart.png
│   ├── base_vs_adapted_ppl.csv
│   ├── base_vs_adapted_ppl_bar_chart.png
│   ├── domain_adaptation_summary.txt
│   └── experiment_summary.md
├── src/
│   ├── common.py                  # shared utilities + LM class
│   ├── syllable_tokenize.py
│   ├── build_domain_files.py
│   ├── prepare_train_test.py
│   ├── train_lm.py
│   ├── evaluate_ppl.py
│   ├── visualize_results.py
│   ├── domain_adaptation.py
│   └── generate_summary.py
├── run_pipeline.py                # အားလုံးကို တစ်ခါတည်း run
└── requirements.txt
```

---

## ပိုက်လိုင်း အကျဉ်းချုပ် (Pipeline Overview)

| အဆင့် | Script | လုပ်ဆောင်ချက် |
|------|--------|-----------------|
| 0 | `data_cleaning/data_cleaning.ipynb` | Online ကနေ corpus ၈ ခု စုစည်း + ရှင်းလင်း |
| 1 | `src/syllable_tokenize.py` | Syllable အလိုက် ဖြတ် |
| 2 | `src/build_domain_files.py` | ဒိုမိန်းအလိုက် ပေါင်း |
| 3 | `src/prepare_train_test.py` | Train/Test fair split |
| 4 | `src/train_lm.py` | Base 3-gram LM train |
| 5 | `src/evaluate_ppl.py` | PPL တိုင်း |
| 6 | `src/visualize_results.py` | Bar chart ဆွဲ |
| 7 | `src/domain_adaptation.py` | Hardest domain အတွက် adaptation |
| 8 | `src/generate_summary.py` | Final report ထုတ် |

---

## Step 0 — Data Collection & Cleaning (လုပ်ပြီး)

**ရင်းမြစ်များ:**
- ALT Treebank Corpus (Myanmar)
- myPOS Corpus
- Myanmar Wikipedia dump
- Bible / NLT / Quran (ဘာသာရေး)
- News articles
- Literature corpus
- Myanmar proverbs

**ရှင်းလင်းခြင်း:** ပုဒ်ထီး (`၊`)၊ ပုဒ်မ (`။`)၊ မလိုအပ်တဲ့ symbol တွေကို ဖယ်ထုတ်။

ရလဒ်: `data/cleaned/` ထဲ ဖိုင် ၈ ခု

---

## Step 1 — Syllable Tokenization

**ဘာလုပ်တာလဲ:** မြန်မာစာ paragraph တွေကို syllable (သက္ကရာဇ် တစ်လုံးချင်း) အလိုက် ဖြတ်ထုတ်တယ်။

ဥပမာ:
```
"မင်္ဂလာပါ နှစ်သစ်ကူးပါ"
↓
["မင်္ဂ", "လာ", "ပါ", "နှ", "စ်", "သ", "စ်", "ကူး", "ပါ"]
```

**သုံးတဲ့ tool:** sylbreak ရဲ့ logic ကို တုပထားတဲ့ regex (Unicode range U+1000–U+109F)
ကို `common.py` ထဲမှာ ထည့်ထား။ Reproducibility အတွက် library ရှိရှိမရှိ regex ပဲ
သုံးပါတယ်။

**Run:** `python3 src/syllable_tokenize.py`
**Output:** `data/tokenized/<name>_syllable.txt`

---

## Step 2 — Domain Files တည်ဆောက်ခြင်း

File name ထဲက keyword (ဥပမာ "bible", "quran") ကိုကြည့်ပြီး ဒိုမိန်းအလိုက် စုပါ။

| ဒိုမိန်း | ပါဝင်တဲ့ ဖိုင် |
|---------|---------------|
| `religious` | bible + nlt + quaran |
| `news` | news articles |
| `literary` | literature/novels |
| `wiki` | mmwiki |
| `mypos` | myPOS |
| `proverb` | proverbs |

**Run:** `python3 src/build_domain_files.py`
**Output:** `data/tokenized/domains/<domain>.txt`

---

## Step 3 — Train/Test Fair Split

Assignment ရဲ့ အရေးကြီးဆုံး အပိုင်း — fair comparison အတွက်:

- Test set တိုင်းမှာ syllable token **200 လုံး တိတိ**
- စာကြောင်း ၁၀ ကြောင်း × ၁ ကြောင်းမှာ **20 syllable**
- Test data က train data နဲ့ မထပ် (held-out)
- Random sampling မှာ seed=42 (reproducible)

**ရွေးထားတဲ့ ဒိုမိန်း ၃ ခု:** `news`, `religious`, `proverb`

**Run:** `python3 src/prepare_train_test.py`
**Output:**
- `data/test/{news,religious,proverb}_test.txt` (each 200 tokens)
- `data/train/<domain>_train.txt` (per domain)
- `data/train/general_train_corpus.txt` (general LM training data)

---

## Step 4 — Base Language Model Train

**Model:** 3-gram (trigram) language model with **add-k smoothing (k=0.1)**

```
P(w_n | w_{n-2}, w_{n-1}) = (count(w_{n-2}, w_{n-1}, w_n) + k)
                          / (count(w_{n-2}, w_{n-1}) + k * |V|)
```

**Backend:** **KenLM** (modified Kneser-Ney smoothing — production grade)

```bash
# KenLM build steps (one-time, ~5 mins on Apple Silicon):
brew install cmake boost eigen
git clone https://github.com/kpu/kenlm.git ~/kenlm
cd ~/kenlm && mkdir build && cd build && cmake .. && make -j4
export PATH="$HOME/kenlm/build/bin:$PATH"
```

KenLM မရှိရင် pure-Python `AddKTrigramLM` (add-k smoothing) ကို auto-fallback လုပ်ပါတယ်။
Add-k smoothing ဆိုတာ count တိုင်းမှာ k=0.1 ထပ်ပေါင်းပေးတဲ့ ရိုးရိုး smoothing ပါ။
Kneser-Ney က ဒါထက် ပိုခေတ်မီပြီး လေးနက်တယ်။

**Run:** `python3 src/train_lm.py`
**Output:** `models/base_3gram.binary` (သို့) `models/base_3gram_fallback.pkl`

---

## Step 5 — Perplexity (PPL) တိုင်းတာခြင်း

**PPL ဆိုတာ:**
- Model က test data ကို ဘယ်လောက် "ထူးဆန်း"တယ်လို့ ထင်လဲဆိုတဲ့ ကိန်း
- **PPL နည်းရင် model က ဒိုမိန်းကို ပိုနားလည်တယ် (ပိုကောင်းတယ်)**
- PPL များရင် model က ဒိုမိန်းနဲ့ ကိုက်မှု နည်းတယ်

```
PPL = exp(- (1/N) * Σ log P(token_i | context))
```

**Run:** `python3 src/evaluate_ppl.py`
**Output:** `results/base_ppl_results.csv`

### Base PPL ရလဒ် (KenLM, modified Kneser-Ney smoothing)

| Domain | Base PPL | Token count |
|---|---|---|
| news | **931.21** ← အခက်ဆုံး | 200 |
| religious | 881.94 | 200 |
| proverb | 800.50 | 200 |

> Training corpus: 56,399,251 syllable tokens (full corpus, no cap)

---

## Step 6 — Visualization

PPL ရလဒ်တွေကို bar chart နဲ့ ပြသ။ ဘယ်ဒိုမိန်းက အခက်ဆုံးလဲ မြင်သာအောင်။

**Run:** `python3 src/visualize_results.py`
**Output:** `results/base_ppl_bar_chart.png`

---

## Step 7 — Domain Adaptation

**Strategy: Data Up-weighting**

Hardest domain (`news`) ရဲ့ training data ကို general corpus နဲ့ ပေါင်းပြီး
adapted model တစ်ခု အသစ် train ပါတယ်။

```
adapted_corpus = [news_train.txt] + [general_train_corpus.txt]
                  ↑ ဦးစားပေးထား
```

**Run:** `python3 src/domain_adaptation.py`

### Base vs Adapted PPL (KenLM)

| Domain | Base PPL | Adapted PPL | ပြောင်းလဲမှု | 
|---|---|---|---|
| news | 931.21 | 937.27 | +6.07 |
| proverb | 800.50 | 805.13 | +4.63 | 
| religious | 881.94 | 885.27 | +3.33 | 

**Observation:** Naive duplication adaptation က modified Kneser-Ney smoothing
နဲ့ မကိုက်ဘူး။ news training data က general_train_corpus ထဲမှာ ပါပြီးသား
ဖြစ်လို့ duplicate လုပ်လိုက်တော့ Kneser-Ney ရဲ့ continuation count တွေ
ပျက်သွားတယ် — PPL နည်းနည်း တက်တယ်။

**ပိုကောင်းမယ့် adaptation strategies:**
- **Linear interpolation:** `P_final = λ * P_domain + (1-λ) * P_general`
  (KenLM `interpolate` tool သုံးနိုင်)
- **Mixed model with weighted counts** instead of raw duplication
- **Domain-specific n-gram pruning** for the hardest domain only

---

## Step 8 — Final Summary

`results/experiment_summary.md` ဖိုင်ထဲမှာ ရလဒ် အားလုံးကို စုပြီး
markdown report အဖြစ် ထုတ်ပေးတယ်။

---

## Pipeline တစ်ခုလုံးကို run နည်း

```bash
pip install -r requirements.txt
python3 run_pipeline.py
```

---

## Domain Adaptation နောက်ထပ် Strategy တွေ (Brainstorm)

1. **Domain-specific vocabulary expansion** — ဒိုမိန်း vocabulary ကို unigram သို့
   bigram အလိုက် update လုပ်
2. **Interpolation** — base model + domain model တွေကို λ နဲ့ ပေါင်း
   `P_final = λ * P_domain + (1-λ) * P_base`
3. **Larger n-gram context (4-gram, 5-gram)** — context window ပိုကြီးအောင်
4. **Neural LM (LSTM/Transformer)** — n-gram အစား neural network
5. **More target-domain data** — proverb data ပိုစုပြီး ထပ် train
6. **Fine-tuning** — neural model ဆိုရင် base ကို freeze ပြီး domain-specific layer ပဲ train

---

## ရေးသူ

Kaung Hein Htet <br>
Assignment 5 — Cross-Domain_Analysis_of_Mayanmar_Language_Models