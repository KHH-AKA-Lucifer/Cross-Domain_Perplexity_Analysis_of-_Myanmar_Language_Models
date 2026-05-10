# Myanmar LM Domain Adaptation Experiment Summary

## 1. Dataset/domain summary

Cleaned files processed:
- `bible_cleaned.txt`
- `literature_cleaned.txt`
- `mmwiki_cleaned.txt`
- `mypos_cleaned.txt`
- `news_1_text_cleaned.txt`
- `nlt_cleaned.txt`
- `proverbs_cleaned.txt`
- `quaran_cleaned.txt`

Domain-level tokenized data:
- `literary`: 8469216 syllable tokens
- `mypos`: 1013011 syllable tokens
- `news`: 509074 syllable tokens
- `nlt`: 1486904 syllable tokens
- `proverb`: 9420 syllable tokens
- `religious`: 2283418 syllable tokens
- `wiki`: 42628808 syllable tokens

## 2. Cleaning note

The data was already cleaned before this pipeline. The cleaned files are read from `data/cleaned/`. Punctuation such as ပုဒ်ထီး (`၊`) and ပုဒ်မ (`။`) and unnecessary symbols were removed before syllable-level processing.

## 3. Tokenization method

The pipeline uses syllable-level tokenization. It first checks for possible Myanmar tokenization libraries, but uses the built-in regex fallback for reproducibility if no syllable breaker is available. The same tokenization is used for training and testing.

## 4. LM backend used

Backend: `kenlm`

KenLM command-line tools `lmplz` and `build_binary` must be installed separately if KenLM training is desired. If they are unavailable, this project uses a fallback pure-Python add-k smoothed trigram LM.

## 5. Test set design

The test sets use selected domains from `data/test/`. Each selected domain has exactly 200 syllable tokens, formatted as 10 lines with 20 syllable tokens per line. Test data is held out from training.

Test files:
- `news_test.txt`
- `proverb_test.txt`
- `religious_test.txt`

## 6. Base PPL result table

| domain | ppl | token_count | backend |
| --- | --- | --- | --- |
| news | 931.2053 | 200 | kenlm |
| proverb | 800.5010 | 200 | kenlm |
| religious | 881.9450 | 200 | kenlm |

## 7. Hardest domain explanation

The hardest domain is `news` because it has the highest base perplexity: `931.2053`. Higher PPL means the domain is harder for the general-domain Myanmar language model.

## 8. Domain adaptation result table

| domain | base_ppl | adapted_ppl | ppl_change | improved |
| --- | --- | --- | --- | --- |
| news | 931.2053 | 937.2705 | 6.0652 | False |
| proverb | 800.5010 | 805.1281 | 4.6271 | False |
| religious | 881.9450 | 885.2744 | 3.3294 | False |

## 9. Short conclusion

The base model measures how well a general Myanmar syllable-level LM handles different domains. Domain adaptation duplicates additional training data from the hardest domain, then reevaluates the same held-out test sets. Improvement is shown when adapted PPL is lower than base PPL.
