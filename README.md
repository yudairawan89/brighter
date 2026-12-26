# BRIGHTER Track A Audited Training Dataset

**Associated Manuscript:** *When should languages share decision thresholds for multi-label emotion detection?*  
**Authors:** Yuda Irawan*, Refni Wahyuni  
**Affiliation:** Department of Computer Science, Universitas Hang Tuah Pekanbaru, Pekanbaru, Indonesia  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## Overview

This repository provides the audited, fixed-split dataset prepared from the public categorical Track A release of BRIGHTER across 27 language variants and six binary emotion categories (`anger`, `disgust`, `fear`, `joy`, `sadness`, `surprise`). The package contains the input partitions required for model training (`train.csv`), validation threshold estimation (`dev.csv`), and held-out evaluation (`test.csv`), together with the unified corpus file (`BRIGHTER_TrackA_Combined.csv`), corpus audit metadata, and SHA-256 verification checksums.

All partition counts, availability masks, and deduplication rules correspond directly to Section 3 and Table 1 of the manuscript.

---

## Repository Structure

```text
BRIGHTER_TrackA_Training_Dataset/
├── README.md
├── LICENSE
├── verify_dataset.py
├── data/
│   ├── BRIGHTER_TrackA_Combined.csv    # Full audited corpus (110,009 texts, 27 variants)
│   └── splits/
│       ├── train.csv                   # Training partition (63,903 texts, 27 variants)
│       ├── dev.csv                     # Development partition (8,289 texts, 27 variants, 160 cells)
│       └── test.csv                    # Held-out test partition (37,817 texts, 26 variants, 155 cells)
└── metadata/
    ├── partition_summary.csv           # Split-level counts matching Table 1
    ├── language_emotion_counts.csv     # Per-language, per-split, per-emotion counts matching Fig. 1
    └── sha256_checksums.txt            # SHA-256 checksums for all CSV files
```

---

## Partition Summary (Table 1)

| Partition | Texts | Language Variants | Observed Labels | Positive Labels | Texts with ≥2 Positives |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 63,903 | 27 | 379,440 | 60,611 | 10,937 |
| **Development** | 8,289 | 27 | 49,521 | 7,540 | 1,255 |
| **Test** | 37,817 | 26 | 225,837 | 36,084 | 6,572 |
| **Combined** | **110,009** | **27** | **654,798** | **104,235** | **18,764** |

### Data Audit Notes

* **Normalization and Deduplication:** From 113,103 source records across 81 Track A CSV files, Unicode NFC normalization and whitespace consolidation standardized 8,469 input strings while preserving letter case, emojis, punctuation, and diacritics. Cleaning excluded 2,765 unannotated English test rows, 152 lower-priority cross-split duplicates (priority: `test` > `dev` > `train`), 71 rows across 33 conflicting within-split duplicate groups, and 106 redundant identical within-split rows (3,094 excluded records in total; zero normalized text overlap across splits).
* **Structural Label Availability:** Two language–emotion pairs have no annotation field in the source release: `disgust` in English (`eng`, 2,871 rows across `train` and `dev`) and `surprise` in Afrikaans (`afr`, 2,385 rows across `train`, `dev`, and `test`). These entries are left blank in the label columns with their corresponding availability mask (`mask_disgust` or `mask_surprise`) set to `0` so masked binary cross-entropy loss and evaluation denominators exclude unannotated fields.
* **Observed Cells:** Development covers 160 observed language–emotion cells across 27 variants (median 34 positives per cell, range 1–313). Test covers 155 observed cells across 26 evaluable variants (English contributes training and development rows only; Afrikaans contributes five emotions, and the remaining 25 variants contribute all six).
* **Deterministic Ordering:** Within every split, records are sorted lexicographically by `language` and `id`.

---

## Column Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | string | Unique record identifier from the Track A release |
| `language` | string | Three- or four-letter language variant code (27 variants) |
| `split` | string | Fixed partition assignment (`train`, `dev`, or `test`) |
| `text` | string | Unicode NFC-normalized UTF-8 text (case, emojis, punctuation, and diacritics preserved) |
| `anger`, `disgust`, `fear`, `joy`, `sadness`, `surprise` | integer / blank | Binary emotion annotation (`0` or `1`); blank when structurally unavailable |
| `mask_anger` ... `mask_surprise` | integer | Binary availability indicator (`1` = observed annotation, `0` = structurally unavailable) |
| `label_count_available` | integer | Number of observed emotion annotations for the record (`5` or `6`) |
| `label_count_positive` | integer | Number of positive emotion annotations for the record (`0` to `6`) |
| `text_group_id` | string | SHA-256 hash of the case-folded normalized text used to verify zero cross-split overlap |
| `source_file` | string | Original Track A CSV path for full provenance |

---

## SHA-256 Checksums

```text
25b80d16557083cc03c8356fb33e114dafeb4eb0b8d9f4963504bd9f341b3fb0  data/BRIGHTER_TrackA_Combined.csv
9837ad088c64fa737f42de78cc235be7d8b9468e6e541129918dbe7dc07bd461  data/splits/train.csv
cc91ab2c8c2e9953abc50abff333d903b1a6e721857596751140358eff7715de  data/splits/dev.csv
d3ec2ed0d119a04458bcaaaba0a2a6d8e18ff60e621a012c2ff48eb48f1b8d82  data/splits/test.csv
```

---

## Quick Verification and Loading

Run the integrity script to verify SHA-256 checksums, Table 1 totals, structural masks, and zero cross-split overlap:

```bash
python verify_dataset.py
```

Example loading in Python for masked multi-label training:

```python
import pandas as pd

train_df = pd.read_csv("data/splits/train.csv", low_memory=False)
dev_df = pd.read_csv("data/splits/dev.csv", low_memory=False)
test_df = pd.read_csv("data/splits/test.csv", low_memory=False)

emotions = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
masks = [f"mask_{e}" for e in emotions]

y_train = train_df[emotions].fillna(0).to_numpy(dtype="float32")
m_train = train_df[masks].to_numpy(dtype="float32")
```

---

## External Benchmarks

The two independent external validation corpora referenced in the manuscript are publicly available directly from their official releases:

* **GoEmotions:** https://doi.org/10.18653/v1/2020.acl-main.372
* **SemEval-2018 Task 1 (Affect in Tweets):** https://doi.org/10.18653/v1/S18-1001

---

## Citation and Attribution

Please cite both the original BRIGHTER corpus (CC BY 4.0) and this manuscript when using this dataset release:

```bibtex
@article{irawan2026brighter_thresholds,
  author  = {Irawan, Yuda and Wahyuni, Refni},
  title   = {When should languages share decision thresholds for multi-label emotion detection?},
  year    = {2026}
}
```
