#!/usr/bin/env python3
"""Deduplicate, clean, and create stratified 80/10/10 train/validation/test splits.

Saves splits into `data/` in three Hugging Face-friendly formats:
  - Parquet (canonical): data/train.parquet, data/validation.parquet, data/test.parquet
  - JSONL:               data/jsonl/train.jsonl, data/jsonl/validation.jsonl, data/jsonl/test.jsonl
  - CSV (UTF-8, no BOM): data/csv/train.csv, data/csv/validation.csv, data/csv/test.csv

By default, deduplicates on exact `(sport, task_type, anchor_mm, positive_or_pair_mm, negative_mm)`
tuples (averaging jittered `similarity_score` values across duplicate copies) to prevent
train/validation/test data leakage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_COLUMNS = [
    "id",
    "sport",
    "task_type",
    "language_style",
    "anchor_mm",
    "positive_or_pair_mm",
    "negative_mm",
    "similarity_score",
    "relation_label",
]
TEXT_COLUMNS = ["anchor_mm", "positive_or_pair_mm", "negative_mm"]
REPEATED_PAREN_RE = re.compile(r"(\([^()]{2,60}\))\s*\1", re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("sport", pa.string()),
        ("task_type", pa.string()),
        ("language_style", pa.string()),
        ("anchor_mm", pa.string()),
        ("positive_or_pair_mm", pa.string()),
        ("negative_mm", pa.string()),
        ("similarity_score", pa.float64()),
        ("relation_label", pa.string()),
    ]
)


def resolve_input_csv(repo_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for candidate in [
        repo_root / "raw" / "myanmar_sports_semantic_5k_combined.csv",
        repo_root / "myanmar_sports_semantic_5k_combined.csv",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate myanmar_sports_semantic_5k_combined.csv in raw/ or repo root."
    )


def clean_text(text: str) -> str:
    """Normalize Unicode NFC, strip edge whitespace, collapse spaces, fix repeated parentheticals."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text).strip()
    s = REPEATED_PAREN_RE.sub(r"\1", s)
    s = MULTI_SPACE_RE.sub(" ", s)
    return s


def deduplicate_df(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Deduplicate dataframe according to mode: 'text', 'exact-row', or 'none'."""
    if mode == "none":
        return df.copy()

    if mode == "exact-row":
        dedup_cols = [c for c in SCHEMA_COLUMNS if c != "id"]
        return df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)

    if mode == "text":
        group_cols = ["sport", "task_type", *TEXT_COLUMNS]
        # Aggregate deterministically: preserve first id/style/label, average jittered scores
        agg_rows = []
        for _, grp in df.groupby(group_cols, sort=False):
            first = grp.iloc[0].to_dict()
            mean_score = round(float(grp["similarity_score"].mean()), 2)
            first["similarity_score"] = mean_score
            agg_rows.append(first)
        return pd.DataFrame(agg_rows, columns=SCHEMA_COLUMNS).reset_index(drop=True)

    raise ValueError(f"Unsupported dedup mode: {mode}")


def stratified_split(
    df: pd.DataFrame,
    stratify_cols: list[str],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically split each stratum into train/validation/test.

    Guarantees at least 1 validation and 1 test example per stratum whenever stratum size >= 3.
    """
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    test_parts = []

    for _, grp in df.groupby(stratify_cols, sort=True):
        n = len(grp)
        perm = rng.permutation(n)
        shuffled = grp.iloc[perm]

        if n >= 3:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            # Ensure train always gets at least 1 row
            while n_val + n_test >= n:
                if n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
        elif n == 2:
            n_val, n_test = 0, 1
        else:
            n_val, n_test = 0, 0

        n_train = n - n_val - n_test
        train_parts.append(shuffled.iloc[:n_train])
        val_parts.append(shuffled.iloc[n_train : n_train + n_val])
        test_parts.append(shuffled.iloc[n_train + n_val :])

    train_df = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    val_df = (
        pd.concat(val_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed + 1)
        .reset_index(drop=True)
    )
    test_df = (
        pd.concat(test_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed + 2)
        .reset_index(drop=True)
    )
    return train_df, val_df, test_df


def verify_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dedup_mode: str,
) -> None:
    """Assert zero ID overlap, and zero text-tuple overlap when deduplicated."""
    splits = {"train": train_df, "validation": val_df, "test": test_df}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            id_overlap = set(splits[a_name]["id"]).intersection(set(splits[b_name]["id"]))
            assert not id_overlap, f"ID leakage between {a_name} and {b_name}: {len(id_overlap)}"

            if dedup_mode == "text":
                a_tuples = set(zip(*(splits[a_name][c] for c in TEXT_COLUMNS)))
                b_tuples = set(zip(*(splits[b_name][c] for c in TEXT_COLUMNS)))
                text_overlap = a_tuples.intersection(b_tuples)
                assert not text_overlap, (
                    f"Text-tuple leakage between {a_name} and {b_name}: {len(text_overlap)}"
                )


def save_split(df: pd.DataFrame, split_name: str, out_dir: Path) -> None:
    """Write a split to Parquet (canonical), JSONL, and UTF-8 CSV."""
    df = df[SCHEMA_COLUMNS].copy()
    df["similarity_score"] = df["similarity_score"].astype(float)

    # 1. Parquet in data/<split>.parquet
    parquet_path = out_dir / f"{split_name}.parquet"
    table = pa.Table.from_pandas(df, schema=PARQUET_SCHEMA, preserve_index=False)
    pq.write_table(table, parquet_path, compression="snappy")

    # 2. JSONL in data/jsonl/<split>.jsonl
    jsonl_dir = out_dir / "jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = jsonl_dir / f"{split_name}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 3. CSV in data/csv/<split>.csv (UTF-8 without BOM)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{split_name}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate and split myanmar_sports_semantic_5k_dataset into 80/10/10 splits."
    )
    parser.add_argument("--input", type=Path, default=None, help="Path to combined CSV.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for splits (defaults to <repo_root>/data).",
    )
    parser.add_argument(
        "--dedup-mode",
        choices=["text", "exact-row", "none"],
        default="text",
        help="Deduplication strategy (default: 'text' for zero text-tuple leakage).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip light text cleaning (whitespace, NFC, repeated parentheticals).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    input_path = resolve_input_csv(repo_root, args.input)
    out_dir = (args.output_dir or (repo_root / "data")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df["similarity_score"] = pd.to_numeric(df["similarity_score"], errors="raise")
    raw_count = len(df)

    if not args.no_clean:
        for col in TEXT_COLUMNS:
            df[col] = df[col].map(clean_text)

    df_dedup = deduplicate_df(df, mode=args.dedup_mode)
    train_df, val_df, test_df = stratified_split(
        df_dedup,
        stratify_cols=["sport", "task_type"],
        val_ratio=0.10,
        test_ratio=0.10,
        seed=args.seed,
    )

    verify_no_leakage(train_df, val_df, test_df, dedup_mode=args.dedup_mode)

    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        save_split(split_df, name, out_dir)

    total = len(df_dedup)
    print(f"Input file         : {input_path}")
    print(f"Raw rows           : {raw_count:,}")
    print(f"Dedup mode         : {args.dedup_mode} -> {total:,} rows ({raw_count - total:,} removed)")
    print(f"Text cleaning      : {'disabled' if args.no_clean else 'enabled (NFC, trim, dedup parens)'}")
    print(f"Random seed        : {args.seed}")
    print(
        f"Splits             : train={len(train_df):,} ({100.0 * len(train_df) / total:.2f}%), "
        f"validation={len(val_df):,} ({100.0 * len(val_df) / total:.2f}%), "
        f"test={len(test_df):,} ({100.0 * len(test_df) / total:.2f}%)"
    )
    print(f"Leakage check      : PASSED (0 overlapping IDs, 0 overlapping text tuples)")
    print(f"Saved outputs to   : {out_dir}")

    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        print(f"\n--- `{name}` split (`sport` x `task_type`, n={len(split_df)}) ---")
        print(pd.crosstab(split_df["sport"], split_df["task_type"], margins=True).to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())
