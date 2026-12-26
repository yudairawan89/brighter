"""Verification script for the BRIGHTER Track A training dataset release.

Checks SHA-256 checksums, partition counts (Table 1 of the manuscript),
structural availability masks, and cross-split deduplication integrity.
"""

import hashlib
import os
import sys
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
MASKS = [f"mask_{e}" for e in EMOTIONS]

EXPECTED_TABLE1 = {
    "train": (63903, 27, 379440, 60611, 10937),
    "dev": (8289, 27, 49521, 7540, 1255),
    "test": (37817, 26, 225837, 36084, 6572),
    "combined": (110009, 27, 654798, 104235, 18764),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(root: str) -> None:
    checksum_file = os.path.join(root, "metadata", "sha256_checksums.txt")
    with open(checksum_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            expected_hash, rel_path = line.split(None, 1)
            actual_hash = sha256_file(os.path.join(root, rel_path))
            assert actual_hash == expected_hash, (
                f"Checksum mismatch for {rel_path}: {actual_hash} != {expected_hash}"
            )
            print(f"[OK] SHA-256 verified: {rel_path}")


def verify_partitions(root: str) -> None:
    combined = pd.read_csv(
        os.path.join(root, "data", "BRIGHTER_TrackA_Combined.csv"),
        low_memory=False,
    )
    splits = {
        "train": pd.read_csv(os.path.join(root, "data", "splits", "train.csv"), low_memory=False),
        "dev": pd.read_csv(os.path.join(root, "data", "splits", "dev.csv"), low_memory=False),
        "test": pd.read_csv(os.path.join(root, "data", "splits", "test.csv"), low_memory=False),
        "combined": combined,
    }

    for name, df in splits.items():
        n_texts = len(df)
        n_vars = int(df["language"].nunique())
        obs = int(df[MASKS].sum().sum())
        pos = int((df[EMOTIONS].fillna(0).values * df[MASKS].values).sum())
        ge2 = int((df["label_count_positive"] >= 2).sum())
        actual = (n_texts, n_vars, obs, pos, ge2)
        expected = EXPECTED_TABLE1[name]
        assert actual == expected, f"Mismatch in {name}: {actual} != {expected}"
        print(
            f"[OK] {name:8s}: texts={n_texts:,}, variants={n_vars}, "
            f"observed={obs:,}, positives={pos:,}, >=2_pos={ge2:,}"
        )

    # Verify zero cross-split text overlap
    cross_split = combined.groupby("text_group_id")["split"].nunique()
    assert int((cross_split > 1).sum()) == 0, "Cross-split duplicate detected!"
    print("[OK] Cross-split overlap count: 0")

    # Verify structural unavailability (English disgust, Afrikaans surprise)
    eng_na = int((combined[combined["language"] == "eng"]["mask_disgust"] == 0).sum())
    afr_na = int((combined[combined["language"] == "afr"]["mask_surprise"] == 0).sum())
    assert eng_na == 2871 and afr_na == 2385, f"Unexpected mask counts: eng={eng_na}, afr={afr_na}"
    print(f"[OK] Structural availability masks verified (eng disgust NA={eng_na:,}, afr surprise NA={afr_na:,})")

    # Verify observed cells in dev (160) and test (155)
    dev_cells = sum(
        int(g[m].sum() > 0)
        for _, g in splits["dev"].groupby("language")
        for m in MASKS
    )
    test_cells = sum(
        int(g[m].sum() > 0)
        for _, g in splits["test"].groupby("language")
        for m in MASKS
    )
    assert dev_cells == 160 and test_cells == 155, f"Unexpected cell counts: dev={dev_cells}, test={test_cells}"
    print(f"[OK] Observed language-emotion cells verified (dev={dev_cells}, test={test_cells})")


if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.abspath(__file__))
    verify_checksums(root_dir)
    verify_partitions(root_dir)
    print("\nAll dataset integrity checks passed.")
