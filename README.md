# Myanmar Sports Semantic 5K Dataset

[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-blue.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Languages: Burmese & English](https://img.shields.io/badge/Languages-Burmese%20(my)%20%7C%20English%20(en)-brightgreen.svg)](#)
[![Size: 5K Raw / 530 Clean](https://img.shields.io/badge/Size-5K%20Raw%20%7C%20530%20Clean-orange.svg)](#dataset-statistics)
[![Tasks: Similarity · Retrieval · Embeddings](https://img.shields.io/badge/Tasks-Sentence%20Similarity%20%7C%20Retrieval%20%7C%20Embeddings-purple.svg)](#task-types)

> **Tags:** `myanmar` · `burmese` · `sports` · `semantic-similarity` · `embeddings` · `contrastive-learning` · `code-switching` · `rag` · `low-resource-nlp`
> **Configs:** `default` (`data/train.parquet`, `data/validation.parquet`, `data/test.parquet`) · `raw_5k` (`raw/myanmar_sports_semantic_5k_combined.csv`)

A bilingual Burmese–English (`my`/`en`) semantic dataset covering domain-specific terminology, tactical concepts, paraphrases, cross-sport analogies, and multi-sense disambiguation across **five major sports**: **Football (ဘောလုံး)**, **Formula 1 (F1)**, **MMA (အမ်အမ်အေ)**, **Basketball (ဘတ်စကက်ဘော)**, and **Chess (စစ်တုရင်)**.

Designed for **low-resource Burmese NLP**, **multilingual embedding fine-tuning**, **semantic retrieval / RAG**, and **code-switched sports understanding** across formal Burmese (`စာရေးဟန်`), colloquial Burmese (`စကားပြောဟန်`), and Burmese–English code-switched sports media styles.

---

## Quick Start

### Load with Hugging Face `datasets`

```python
from datasets import load_dataset

# Default config: leakage-free, deduplicated, stratified splits (420 train / 55 val / 55 test)
ds = load_dataset("deluluscientist/myanmar-sports-semantic-5k")

# Full raw 5,000-row corpus (including repeated/jittered rows for provenance)
ds_raw = load_dataset("deluluscientist/myanmar-sports-semantic-5k", "raw_5k")
```

### Load Locally (Parquet / JSONL / CSV)

```python
import pandas as pd

train_df = pd.read_parquet("data/train.parquet")
val_df = pd.read_parquet("data/validation.parquet")
test_df = pd.read_parquet("data/test.parquet")
```

---

## Dataset Structure & Schema

Every row follows a unified 9-column schema in clean **UTF-8 Myanmar Unicode (NFC)** (verified zero Zawgyi codepoints and zero replacement characters):

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier prefixed by sport (`FB-SEM-*`, `F1-SEM-*`, `MMA-SEM-*`, `BB-SEM-*`, `CH-SEM-*`). |
| `sport` | `string` | Sport domain label (one of 5 balanced sports). |
| `task_type` | `string` | Semantic task format: `triplet`, `similarity_pair`, `paraphrase`, or `disambiguation`. |
| `language_style` | `string` | Register / pairing style (e.g., `formal (စာရေးဟန်)`, `casual (စကားပြောဟန်)`, `code_switch (အင်္ဂလိပ်-မြန်မာ ရောနှော)`, `intra_sport`, `cross_sport`, `formal_to_media_code_switch`, `multi_sense_context`). |
| `anchor_mm` | `string` | Primary Burmese or code-switched sports definition, concept, or term. |
| `positive_or_pair_mm` | `string` | Positive related concept, paired comparison term, media paraphrase, or alternate-sport sense. |
| `negative_mm` | `string` | **Task-dependent field** (see note below): contrastive hard negative for `triplet`, Burmese explanation/rationale for `similarity_pair`, disambiguation note for `disambiguation`, and empty string `""` for `paraphrase`. |
| `similarity_score` | `float64` | Continuous semantic similarity score in `[0.0, 1.0]` (`1.0` for triplets, `0.95` for paraphrases, `0.30` for disambiguation, `0.05–0.92` for similarity pairs). |
| `relation_label` | `string` | Fine-grained semantic relationship (`contrastive_triplet`, `paraphrase_pair`, `cross_sport_disambiguation`, `cross_sport_analogy`, `near_synonym`, `tactical_opposite`, `partial_analogy`, `unrelated_cross_sport`). |

> **Important Note on `negative_mm`:** Only `task_type == "triplet"` rows contain true contrastive hard negatives in `negative_mm`. For `similarity_pair` and `disambiguation`, `negative_mm` stores a Burmese semantic rationale or disambiguation note, and for `paraphrase` it is empty (`""`). Training and evaluation scripts should filter by `task_type` accordingly.

---

## Task Types

1. **`triplet` (40% raw / 56.6% clean):** Contrastive `(anchor, positive, negative)` triplets across 3 Burmese registers (`formal`, `casual`, `code_switch`). Ideal for `TripletLoss` or `MultipleNegativesRankingLoss`.
2. **`similarity_pair` (25% raw / 18.9% clean):** Graded semantic similarity pairs (`0.05`–`0.92`) covering intra-sport near-synonyms, tactical opposites, cross-sport analogies, partial analogies, and unrelated pairs. Ideal for `CosineSimilarityLoss` / `CoSENTLoss` and Spearman/Pearson STS evaluation.
3. **`paraphrase` (20% raw / 18.9% clean):** Formal Burmese tactical definitions paired with colloquial / sports-media code-switched paraphrases (`similarity_score = 0.95`). Ideal for register-invariant retrieval and paraphrase mining.
4. **`disambiguation` (15% raw / 5.7% clean):** Polysemous sports terms (e.g., *Libero*, *Pivot*, *Check*, *Assist*, *Box*) contrasted across two different sports contexts (`similarity_score = 0.30`). Ideal for testing contextual sense sensitivity.

---

## Dataset Statistics

### Raw 5,000-Row Corpus vs. Deduplicated Canonical Splits

An automated quality audit (`scripts/audit_dataset.py`) revealed that the raw 5,000-row extraction contains repeated cycles of 530 unique semantic tuples (with 50 intra-sport `similarity_pair` tuples carrying small score jitter across copies). To prevent **100% train/validation/test leakage**, the canonical `default` splits are built from the **530 deduplicated, text-cleaned unique records** (averaging jittered scores on identical pairs), stratified strictly by `(sport, task_type)`.

![Myanmar Sports Semantic 5K — Dataset Audit & Stratified Split Overview](assets/dataset_overview.png)

#### Breakdown by Sport

| Sport | Raw 5K Rows | Clean Unique Rows | Train (79.2%) | Validation (10.4%) | Test (10.4%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Football (ဘောလုံး) | 1,000 | 106 | 84 | 11 | 11 |
| Formula 1 (F1) | 1,000 | 106 | 84 | 11 | 11 |
| MMA (အမ်အမ်အေ) | 1,000 | 106 | 84 | 11 | 11 |
| Basketball (ဘတ်စကက်ဘော) | 1,000 | 106 | 84 | 11 | 11 |
| Chess (စစ်တုရင်) | 1,000 | 106 | 84 | 11 | 11 |
| **Total** | **5,000** | **530** | **420** | **55** | **55** |

#### Breakdown by Task Type

| `task_type` | Raw 5K Rows | Clean Unique Rows | Train | Validation | Test | Per-Sport Split (Tr/Va/Te) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `triplet` | 2,000 (40.0%) | 300 (56.6%) | 240 | 30 | 30 | 48 / 6 / 6 |
| `similarity_pair` | 1,250 (25.0%) | 100 (18.9%) | 80 | 10 | 10 | 16 / 2 / 2 |
| `paraphrase` | 1,000 (20.0%) | 100 (18.9%) | 80 | 10 | 10 | 16 / 2 / 2 |
| `disambiguation` | 750 (15.0%) | 30 (5.7%) | 20 | 5 | 5 | 4 / 1 / 1 |
| **Total** | **5,000** | **530** | **420** | **55** | **55** | **84 / 11 / 11** |

#### Breakdown by `language_style` & `relation_label`

| `language_style` | Raw 5K | Clean | `relation_label` | Raw 5K | Clean |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `formal_to_media_code_switch` | 1,000 | 100 | `contrastive_triplet` | 2,000 | 300 |
| `multi_sense_context` | 750 | 30 | `paraphrase_pair` | 1,000 | 100 |
| `formal (စာရေးဟန်)` | 670 | 100 | `cross_sport_disambiguation` | 750 | 30 |
| `casual (စကားပြောဟန်)` | 665 | 100 | `cross_sport_analogy` | 505 | 40 |
| `code_switch (အင်္ဂလိပ်-မြန်မာ ရောနှော)` | 665 | 100 | `near_synonym` | 315 | 25 |
| `cross_sport` | 625 | 50 | `tactical_opposite` | 310 | 25 |
| `intra_sport` | 625 | 50 | `partial_analogy` | 84 | 7 |
| | | | `unrelated_cross_sport` | 36 | 3 |

---

## Example Rows

**Triplet (`CH-SEM-0017`, casual Burmese):**
- `anchor_mm`: စစ်တုရင်မှာ ဆက်ခရီဖိုက်စ် (အကောင်စွန့်လွှတ်တိုက်ခိုက်မှု) လို့ခေါ်တာက ပိုမိုကြီးမားသော နည်းဗျူဟာအသာစီး သို့မဟုတ် Checkmate ရရှိစေရန် တန်ဖိုးကြီးသော အကောင်တစ်ကောင်ကို တမင်အဖမ်းခံပြီး တိုက်စစ်ဖွင့်ခြင်း ကို ပြောတာပါ။
- `positive_or_pair_mm`: ဒီ ဆက်ခရီဖိုက်စ် (အကောင်စွန့်လွှတ်တိုက်ခိုက်မှု) နဲ့ အတော်လေး ဆက်စပ်နေတာက Exchange Sacrifice ပါပဲ။
- `negative_mm`: ဆက်ခရီဖိုက်စ် (အကောင်စွန့်လွှတ်တိုက်ခိုက်မှု) နဲ့ လုံးဝမတူဘဲ ပြောင်းပြန်ဖြစ်နေတာက အမှားကြောင့် အကောင်ဆုံးရှုံးသွားသည့် Blunder ပါ။

**Disambiguation (`MMA-SEM-0856`, cross-sport polysemy):**
- `anchor_mm`: 'Check (ချက်ခ်)' ကို MMA (အမ်အမ်အေ) အကြောင်းပြောရာတွင် အသုံးပြုပါက: ပြိုင်ဘက်၏ ခြေကန်ချက်ကို ညို့သကျည်းရိုးဖြင့် မြှောက်တင်ကာကွယ်ခြင်း (Check a Kick)
- `positive_or_pair_mm`: သို့သော် 'Check (ချက်ခ်)' ကို Chess (စစ်တုရင်) တွင် အသုံးပြုပါက: ပြိုင်ဘက်၏ ဘုရင်ကို တိုက်ရိုက်တိုက်ခိုက်ခြိမ်းခြောက်ခြင်း (Check / Checkmate)
- `similarity_score`: `0.3`

---

## Baseline & Fine-Tuned Benchmark Outputs

Evaluated on the leakage-free deduplicated splits (`data/validation.parquet`, `n=55`; `data/test.parquet`, `n=55`) using `scripts/train_or_eval_embeddings.py` with **`intfloat/multilingual-e5-small`** (`query:`/`passage:` prefixes, 3 epochs multi-task fine-tuning with `MultipleNegativesRankingLoss` + `CosineSimilarityLoss`, `lr=2e-5`, `batch_size=16`, `seed=42`). Full walkthrough, tables, and extra plots are available in [`notebooks/dataset_analysis_and_evaluation.ipynb`](notebooks/dataset_analysis_and_evaluation.ipynb).

![intfloat/multilingual-e5-small — Zero-Shot Baseline vs. 3-Epoch Fine-Tuning](assets/embedding_benchmark.png)

| Split | Metric | Zero-Shot Baseline | Fine-Tuned (3 Epochs) | Improvement |
| :--- | :--- | ---: | ---: | ---: |
| **Validation** (`n=55`) | Triplet Accuracy (`n=30`) | `26.67%` (margin `-0.0112`) | **`100.00%`** (margin `+0.4177`) | `+73.33 pp` |
| | Similarity Pairs (`n=10`) Spearman / Pearson | `-0.4815` / `-0.6328` | **`+0.5378`** / **`+0.7867`** | `+1.0193` / `+1.4195` |
| | All Non-Triplet Pairs (`n=25`) Spearman / Pearson | `+0.5415` / `+0.2829` | **`+0.8630`** / **`+0.7907`** | `+0.3215` / `+0.5078` |
| | Paraphrase vs. Disambiguation Cosine Gap | `+0.0305` (`0.9567` vs `0.9262`) | **`+0.3323`** (`0.8638` vs `0.5316`) | `+0.3018` |
| **Test** (`n=55`) | Triplet Accuracy (`n=30`) | `43.33%` (margin `-0.0011`) | **`100.00%`** (margin `+0.4601`) | `+56.67 pp` |
| | Similarity Pairs (`n=10`) Spearman / Pearson | `-0.9323` / `-0.9248` | **`-0.1790`** / **`+0.0482`** | `+0.7533` / `+0.9730` |
| | All Non-Triplet Pairs (`n=25`) Spearman / Pearson | `+0.5678` / `+0.1267` | **`+0.7188`** / **`+0.6202`** | `+0.1510` / `+0.4935` |
| | Paraphrase vs. Disambiguation Cosine Gap | `+0.0274` (`0.9601` vs `0.9327`) | **`+0.3437`** (`0.8612` vs `0.5175`) | `+0.3163` |

---

## Intended Uses

- **Multilingual Embedding Fine-Tuning:** Adapting bi-encoder models (e.g., `intfloat/multilingual-e5-small`, `BAAI/bge-m3`, `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`) to Burmese sports semantics and code-switching.
- **RAG & Hybrid Search Evaluation:** Benchmarking retrieval accuracy across formal Burmese queries vs. colloquial / English-mixed sports commentary.
- **Low-Resource Burmese NLP Research:** Studying register transfer (`formal` ↔ `casual` ↔ `code_switch`) and cross-domain polysemy disambiguation in Myanmar Unicode text.

---

## Limitations & Quality Notes

- **Deduplication & Effective Unique Size:** While the raw release contains 5,000 rows (`raw/`), deduplicating exact text tuples yields **530 unique semantic records** (106 per sport). Always evaluate on the deduplicated `default` splits (`data/`) to avoid inflated metrics from duplicate memorization.
- **Cross-Task Concept Overlap:** The same core 20 sports concepts per domain appear across `triplet` registers (`formal`, `casual`, `code_switch`) and `paraphrase` pairs (high lexical similarity between formal triplet anchors and paraphrase anchors). For strict zero-concept-overlap evaluation, consider grouping splits by concept entity.
- **Template Structure:** Many entries follow structured Burmese definitional templates, which is helpful for controlled contrastive training but less noisy than raw web-scraped commentary.
- **Cleaning Applied to `data/` Splits:** Unicode NFC normalization, trimming leading/trailing spaces (13 raw rows), collapsing double spaces (16 raw rows), fixing duplicated parentheticals such as `(Target Man) (Target Man)` (110 raw rows), and averaging jittered scores across identical `similarity_pair` copies. Raw source files remain unmodified in `raw/`.

---

## Repository Structure & Scripts

```text
.
├── README.md                                        # Hugging Face Dataset Card & benchmark results
├── requirements.txt                                 # Python dependencies
├── .gitignore
├── assets/                                          # Exported high-DPI charts embedded in README
│   ├── dataset_overview.png                         # Deduplication impact & stratified sport splits
│   └── embedding_benchmark.png                      # Zero-shot vs. fine-tuned benchmark metrics
├── notebooks/
│   └── dataset_analysis_and_evaluation.ipynb        # End-to-end walkthrough notebook with visualizations
├── data/                                            # Clean, deduplicated stratified splits (canonical HF config)
│   ├── train.parquet                                # 420 rows
│   ├── validation.parquet                           # 55 rows
│   ├── test.parquet                                 # 55 rows
│   ├── jsonl/{train,validation,test}.jsonl
│   └── csv/{train,validation,test}.csv
├── raw/                                             # Original 5,000-row source CSV & JSONL files
│   ├── myanmar_sports_semantic_5k_combined.csv
│   └── batch{1..5}_*_semantic_1k.{csv,jsonl}
└── scripts/
    ├── audit_dataset.py                             # Encoding, duplicate, near-duplicate & stats audit
    ├── split_dataset.py                             # Cleaning, deduplication & stratified 80/10/10 split
    └── train_or_eval_embeddings.py                  # Baseline zero-shot eval & fine-tuning with sentence-transformers
```

### Reproducing the Pipeline

```bash
pip install -r requirements.txt

# 1. Audit the raw 5,000-row dataset
python scripts/audit_dataset.py

# 2. Rebuild clean, leakage-free stratified splits
python scripts/split_dataset.py

# 3. Zero-shot embedding evaluation on validation & test splits
python scripts/train_or_eval_embeddings.py --mode eval --model intfloat/multilingual-e5-small

# 4. Fine-tune and re-evaluate on validation & test splits
python scripts/train_or_eval_embeddings.py --mode train --model intfloat/multilingual-e5-small --epochs 3
```

---

## License

This dataset is released under the **Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)** license.

---

## Citation

If you use this dataset in your research, benchmarks, or applications, please cite:

```bibtex
@dataset{pyaesonephyo2026myanmar_sports_semantic_5k,
  title        = {Myanmar Sports Semantic 5K Dataset},
  author       = {Pyae Sone Phyo},
  year         = {2026},
  publisher    = {Hugging Face},
  license      = {CC-BY-SA-4.0},
  note         = {Bilingual Burmese--English semantic dataset covering Football, Formula 1, MMA, Basketball, and Chess across triplets, similarity pairs, paraphrases, and cross-sport disambiguation.}
}
```
