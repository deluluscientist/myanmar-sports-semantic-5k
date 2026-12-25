#!/usr/bin/env python3
"""Comprehensive data audit and quality check for myanmar_sports_semantic_5k_dataset.

Inspects all 5,000 rows across the combined CSV and per-sport batch CSV/JSONL files:
- Schema, encoding (UTF-8, BOM, replacement chars, Zawgyi heuristics, Burmese Unicode coverage)
- Missing/empty values per column and per task_type
- Exact duplicates (row-level, text-tuple, per-column, cross-column collisions)
- Near-duplicates via normalized text matching and character n-gram TF-IDF cosine similarity
- Formatting anomalies (whitespace, duplicated parentheticals, score range)
- Summary statistics grouped by sport, task_type, language_style, and relation_label
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

EXPECTED_COLUMNS = [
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

# Myanmar Unicode blocks: Main (1000-109F), Extended-A (AA60-AA7F), Extended-B (A9E0-A9FF)
MYANMAR_CHAR_RE = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")
# Common Zawgyi-only indicators in Burmese text:
# 1) Visual-order vowel sign E (\u1031) placed BEFORE a consonant (not preceded by another consonant/medial)
# 2) Zawgyi-specific ligatures/medials in U+1060..U+1097 used in Burmese text
ZAWGYI_E_BEFORE_CONS_RE = re.compile(r"(?<![\u1000-\u1021\u103b-\u103e])\u1031[\u1000-\u1021]")
ZAWGYI_CODEPOINT_RE = re.compile(r"[\u1060-\u1097]")
# Control characters excluding standard whitespace
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Repeated parenthetical like "(Undercut) (Undercut)"
REPEATED_PAREN_RE = re.compile(r"(\([^()]{2,60}\))\s*\1", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_STRIP_RE = re.compile(r"[^\w\u1000-\u109F]+")


def resolve_default_paths(repo_root: Path) -> tuple[Path, list[Path], list[Path]]:
    """Locate the combined CSV and raw batch files in repo_root or raw/."""
    search_dirs = [repo_root / "raw", repo_root / "data" / "raw", repo_root]
    combined = None
    for d in search_dirs:
        candidate = d / "myanmar_sports_semantic_5k_combined.csv"
        if candidate.exists():
            combined = candidate
            break
    if combined is None:
        raise FileNotFoundError(
            "Could not find myanmar_sports_semantic_5k_combined.csv in repo root or raw/."
        )

    batch_dir = combined.parent
    batch_csvs = sorted(batch_dir.glob("batch*_semantic_1k.csv"))
    batch_jsonls = sorted(batch_dir.glob("batch*_semantic_1k.jsonl"))
    return combined, batch_csvs, batch_jsonls


def inspect_file_encoding(path: Path) -> dict[str, Any]:
    """Check raw bytes for valid UTF-8, BOM presence, and replacement characters."""
    raw = path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        text = raw.decode("utf-8")
        valid_utf8 = True
        decode_error = None
    except UnicodeDecodeError as exc:
        valid_utf8 = False
        decode_error = str(exc)
        text = raw.decode("utf-8", errors="replace")

    return {
        "file": path.name,
        "bytes": len(raw),
        "valid_utf8": valid_utf8,
        "has_utf8_bom": has_bom,
        "replacement_char_count": text.count("\ufffd"),
        "decode_error": decode_error,
    }


def load_jsonl(path: Path) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    """Load a JSONL file and report any malformed JSON lines."""
    rows = []
    errors = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                errors.append((line_no, str(exc)))
    return pd.DataFrame(rows), errors


def normalize_text(text: str) -> str:
    """Normalize Unicode, whitespace, case, and punctuation for near-duplicate checks."""
    if not isinstance(text, str):
        return ""
    norm = unicodedata.normalize("NFC", text).strip().lower()
    norm = PUNCT_STRIP_RE.sub(" ", norm)
    return WHITESPACE_RE.sub(" ", norm).strip()


def find_near_duplicates_tfidf(
    texts: list[str],
    ids: list[str],
    threshold: float = 0.90,
    max_examples: int = 5,
    chunk_size: int = 1000,
) -> dict[str, Any]:
    """Find near-duplicate pairs (cosine >= threshold, excluding exact matches) via char n-gram TF-IDF."""
    valid_indices = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
    if len(valid_indices) < 2:
        return {
            "non_empty_rows": len(valid_indices),
            "threshold": threshold,
            "near_dup_pairs_ge_90": 0,
            "near_dup_pairs_ge_95": 0,
            "unique_rows_involved_ge_90": 0,
            "unique_rows_involved_ge_95": 0,
            "sample_pairs": [],
        }

    valid_texts = [texts[i].strip() for i in valid_indices]
    valid_ids = [ids[i] for i in valid_indices]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(valid_texts)
    n = tfidf.shape[0]

    pairs_90 = 0
    pairs_95 = 0
    rows_90: set[int] = set()
    rows_95: set[int] = set()
    samples: list[dict[str, Any]] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_block = (tfidf[start:end] @ tfidf.T).toarray()
        for local_i in range(end - start):
            global_i = start + local_i
            # Only inspect upper triangle j > global_i
            row_sims = sim_block[local_i, global_i + 1 :]
            hits = np.where(row_sims >= threshold)[0]
            for offset in hits:
                global_j = global_i + 1 + int(offset)
                # Exclude exact string duplicates (already counted separately)
                if valid_texts[global_i] == valid_texts[global_j]:
                    continue
                score = float(row_sims[offset])
                pairs_90 += 1
                rows_90.add(global_i)
                rows_90.add(global_j)
                if score >= 0.95:
                    pairs_95 += 1
                    rows_95.add(global_i)
                    rows_95.add(global_j)
                if len(samples) < max_examples:
                    samples.append(
                        {
                            "id_a": valid_ids[global_i],
                            "id_b": valid_ids[global_j],
                            "cosine_sim": round(score, 4),
                            "text_a": valid_texts[global_i][:120],
                            "text_b": valid_texts[global_j][:120],
                        }
                    )

    return {
        "non_empty_rows": len(valid_indices),
        "threshold": threshold,
        "near_dup_pairs_ge_90": pairs_90,
        "near_dup_pairs_ge_95": pairs_95,
        "unique_rows_involved_ge_90": len(rows_90),
        "unique_rows_involved_ge_95": len(rows_95),
        "sample_pairs": samples,
    }


def print_section(title: str) -> None:
    print(f"\n{'=' * 78}")
    print(f"  {title}")
    print(f"{'=' * 78}")


def print_distribution(df: pd.DataFrame, col: str) -> dict[str, int]:
    counts = df[col].fillna("<MISSING>").value_counts()
    total = len(df)
    print(f"\n--- Distribution by `{col}` ({len(counts)} unique values) ---")
    result: dict[str, int] = {}
    for val, cnt in counts.items():
        pct = 100.0 * cnt / total if total else 0.0
        print(f"  {str(val):42s} {cnt:5d}  ({pct:5.2f}%)")
        result[str(val)] = int(cnt)
    return result


def run_audit(
    combined_path: Path,
    batch_csvs: list[Path],
    batch_jsonls: list[Path],
    report_json: Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {}

    # 1. File & Encoding Audit
    print_section("1. FILE INVENTORY & ENCODING CHECK")
    file_checks = []
    all_files = [combined_path, *batch_csvs, *batch_jsonls]
    for path in all_files:
        info = inspect_file_encoding(path)
        file_checks.append(info)
        bom_tag = "UTF-8-BOM" if info["has_utf8_bom"] else "UTF-8"
        status = "OK" if info["valid_utf8"] and info["replacement_char_count"] == 0 else "ISSUE"
        print(
            f"  [{status}] {info['file']:44s} {info['bytes']:10,d} B  "
            f"{bom_tag:10s} U+FFFD={info['replacement_char_count']}"
        )
    report["files"] = file_checks

    # Load combined CSV (keep empty strings as NaN off so we can distinguish empty vs missing clearly)
    df = pd.read_csv(combined_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df["similarity_score_num"] = pd.to_numeric(df["similarity_score"], errors="coerce")

    print_section("2. SCHEMA & BATCH CONSISTENCY")
    cols_ok = list(df.columns[:-1]) == EXPECTED_COLUMNS
    print(f"  Combined rows       : {len(df):,}")
    print(f"  Columns match schema: {cols_ok} -> {list(df.columns[:-1])}")
    print(f"  Unique IDs          : {df['id'].nunique():,} / {len(df):,}")

    batch_summary = []
    if batch_csvs:
        batch_csv_dfs = [
            pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            for p in batch_csvs
        ]
        concat_csv = pd.concat(batch_csv_dfs, ignore_index=True)
        csv_matches_combined = df[EXPECTED_COLUMNS].equals(concat_csv[EXPECTED_COLUMNS])
        print(
            f"  Batch CSV total rows: {len(concat_csv):,} "
            f"(exact match with combined CSV: {csv_matches_combined})"
        )
        batch_summary.append(
            {
                "batch_csv_rows": int(len(concat_csv)),
                "matches_combined": bool(csv_matches_combined),
            }
        )

    if batch_jsonls:
        jsonl_dfs = []
        total_parse_errors = 0
        for p in batch_jsonls:
            jdf, errs = load_jsonl(p)
            total_parse_errors += len(errs)
            jsonl_dfs.append(jdf)
        concat_jsonl = pd.concat(jsonl_dfs, ignore_index=True)
        # Normalize types to string for comparison
        jsonl_norm = concat_jsonl[EXPECTED_COLUMNS].copy()
        for c in EXPECTED_COLUMNS:
            jsonl_norm[c] = jsonl_norm[c].fillna("").astype(str)
        csv_norm = df[EXPECTED_COLUMNS].copy()
        # Compare similarity_score numerically and text columns exactly
        text_cols_match = csv_norm.drop(columns=["similarity_score"]).equals(
            jsonl_norm.drop(columns=["similarity_score"])
        )
        score_match = np.allclose(
            pd.to_numeric(csv_norm["similarity_score"], errors="coerce").fillna(-1),
            pd.to_numeric(jsonl_norm["similarity_score"], errors="coerce").fillna(-1),
        )
        print(
            f"  Batch JSONL rows    : {len(concat_jsonl):,} "
            f"(parse errors: {total_parse_errors}, exact match with combined: {text_cols_match and score_match})"
        )
        batch_summary.append(
            {
                "batch_jsonl_rows": int(len(concat_jsonl)),
                "parse_errors": int(total_parse_errors),
                "matches_combined": bool(text_cols_match and score_match),
            }
        )
    report["schema"] = {
        "rows": int(len(df)),
        "columns": list(df.columns[:-1]),
        "columns_match_expected": cols_ok,
        "unique_ids": int(df["id"].nunique()),
        "batch_checks": batch_summary,
    }

    # 3. Missing / Empty Value Audit
    print_section("3. MISSING / EMPTY VALUES & SCORE VALIDATION")
    missing_summary: dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        empty_cnt = int((df[col].str.strip() == "").sum())
        missing_summary[col] = empty_cnt
        print(f"  {col:24s}: {empty_cnt:5d} empty / missing")

    print("\n  Empty `negative_mm` breakdown by `task_type`:")
    neg_by_task: dict[str, dict[str, int]] = {}
    for task, grp in df.groupby("task_type"):
        empty_neg = int((grp["negative_mm"].str.strip() == "").sum())
        non_empty_neg = int(len(grp) - empty_neg)
        neg_by_task[str(task)] = {"non_empty": non_empty_neg, "empty": empty_neg}
        print(f"    {str(task):20s}: non-empty={non_empty_neg:4d}, empty={empty_neg:4d}")

    invalid_scores = int(df["similarity_score_num"].isna().sum())
    out_of_range = int(
        ((df["similarity_score_num"] < 0.0) | (df["similarity_score_num"] > 1.0)).sum()
    )
    print(
        f"\n  similarity_score    : min={df['similarity_score_num'].min():.2f}, "
        f"max={df['similarity_score_num'].max():.2f}, "
        f"mean={df['similarity_score_num'].mean():.4f}, "
        f"invalid={invalid_scores}, out_of_[0,1]={out_of_range}"
    )
    print("  similarity_score values by task_type:")
    score_by_task: dict[str, dict[str, int]] = {}
    for task, grp in df.groupby("task_type"):
        vc = grp["similarity_score"].value_counts().sort_index()
        score_by_task[str(task)] = {str(k): int(v) for k, v in vc.items()}
        dist_str = ", ".join(f"{k}: {v}" for k, v in vc.items())
        print(f"    {str(task):20s}: {dist_str}")

    report["missing_and_scores"] = {
        "empty_counts": missing_summary,
        "negative_mm_by_task_type": neg_by_task,
        "score_min": float(df["similarity_score_num"].min()),
        "score_max": float(df["similarity_score_num"].max()),
        "score_mean": float(df["similarity_score_num"].mean()),
        "invalid_scores": invalid_scores,
        "out_of_range_scores": out_of_range,
        "score_by_task_type": score_by_task,
    }

    # 4. Burmese UTF-8 & Text Quality Check
    print_section("4. BURMESE UTF-8, UNICODE & FORMATTING QUALITY")
    text_quality: dict[str, Any] = {}
    for col in TEXT_COLUMNS:
        non_empty = df[col][df[col].str.strip() != ""]
        has_myanmar = int(non_empty.apply(lambda s: bool(MYANMAR_CHAR_RE.search(s))).sum())
        has_zawgyi_e = int(non_empty.apply(lambda s: bool(ZAWGYI_E_BEFORE_CONS_RE.search(s))).sum())
        has_zawgyi_cp = int(non_empty.apply(lambda s: bool(ZAWGYI_CODEPOINT_RE.search(s))).sum())
        has_ctrl = int(non_empty.apply(lambda s: bool(CONTROL_CHAR_RE.search(s))).sum())
        has_edge_ws = int(non_empty.apply(lambda s: s != s.strip()).sum())
        has_dbl_space = int(non_empty.apply(lambda s: "  " in s).sum())
        has_rep_paren = int(non_empty.apply(lambda s: bool(REPEATED_PAREN_RE.search(s))).sum())
        non_nfc = int(non_empty.apply(lambda s: s != unicodedata.normalize("NFC", s)).sum())
        lengths = non_empty.str.len()
        text_quality[col] = {
            "non_empty": int(len(non_empty)),
            "contains_myanmar_unicode": has_myanmar,
            "zawgyi_e_before_consonant": has_zawgyi_e,
            "zawgyi_range_codepoints": has_zawgyi_cp,
            "control_chars": has_ctrl,
            "leading_or_trailing_ws": has_edge_ws,
            "double_spaces": has_dbl_space,
            "repeated_parentheticals": has_rep_paren,
            "non_nfc_unicode": non_nfc,
            "char_len_min": int(lengths.min()) if len(lengths) else 0,
            "char_len_median": float(lengths.median()) if len(lengths) else 0.0,
            "char_len_mean": round(float(lengths.mean()), 2) if len(lengths) else 0.0,
            "char_len_max": int(lengths.max()) if len(lengths) else 0,
        }
        print(f"  Column `{col}` (n={len(non_empty):,}):")
        print(
            f"    Myanmar Unicode coverage : {has_myanmar:,}/{len(non_empty):,} "
            f"({100.0 * has_myanmar / len(non_empty):.2f}%)"
        )
        print(
            f"    Zawgyi heuristics        : visual-E={has_zawgyi_e}, "
            f"U+1060-1097={has_zawgyi_cp}, non-NFC={non_nfc}"
        )
        print(
            f"    Formatting checks        : control_chars={has_ctrl}, "
            f"edge_ws={has_edge_ws}, double_spaces={has_dbl_space}, "
            f"repeated_paren={has_rep_paren}"
        )
        print(
            f"    Char length              : min={lengths.min()}, "
            f"median={lengths.median():.0f}, mean={lengths.mean():.1f}, max={lengths.max()}"
        )
    report["text_quality"] = text_quality

    # 5. Exact Duplicate & Collision Analysis
    print_section("5. EXACT DUPLICATES & CROSS-COLUMN COLLISIONS")
    dup_full_no_id = int(df.duplicated(subset=EXPECTED_COLUMNS[1:], keep="first").sum())
    dup_text_tuple = int(df.duplicated(subset=TEXT_COLUMNS, keep="first").sum())
    dup_anchor_pos = int(
        df.duplicated(subset=["anchor_mm", "positive_or_pair_mm"], keep="first").sum()
    )
    print(f"  Exact duplicate rows (excluding id)                 : {dup_full_no_id:,}")
    print(f"  Exact duplicate (anchor, positive_or_pair, negative): {dup_text_tuple:,}")
    print(f"  Exact duplicate (anchor, positive_or_pair)          : {dup_anchor_pos:,}")

    col_exact_dups: dict[str, dict[str, int]] = {}
    for col in TEXT_COLUMNS:
        non_empty = df[df[col].str.strip() != ""]
        exact_dups = int(non_empty[col].duplicated(keep="first").sum())
        norm_series = non_empty[col].map(normalize_text)
        norm_dups = int(norm_series.duplicated(keep="first").sum())
        col_exact_dups[col] = {
            "non_empty": int(len(non_empty)),
            "unique_exact": int(non_empty[col].nunique()),
            "exact_duplicate_rows": exact_dups,
            "unique_normalized": int(norm_series.nunique()),
            "normalized_duplicate_rows": norm_dups,
        }
        print(
            f"  Column `{col:20s}`: unique={non_empty[col].nunique():,}/{len(non_empty):,} "
            f"(exact dups={exact_dups:,}, normalized dups={norm_dups:,})"
        )

    # Cross-column collisions on the same row
    same_anchor_pos = int(
        ((df["anchor_mm"].str.strip() != "") & (df["anchor_mm"] == df["positive_or_pair_mm"])).sum()
    )
    same_anchor_neg = int(
        ((df["negative_mm"].str.strip() != "") & (df["anchor_mm"] == df["negative_mm"])).sum()
    )
    same_pos_neg = int(
        (
            (df["negative_mm"].str.strip() != "")
            & (df["positive_or_pair_mm"] == df["negative_mm"])
        ).sum()
    )
    print(
        f"  Same-row collisions : anchor==pos: {same_anchor_pos}, "
        f"anchor==neg: {same_anchor_neg}, pos==neg: {same_pos_neg}"
    )

    if dup_text_tuple > 0:
        print("\n  Sample exact duplicate (anchor, positive_or_pair, negative) rows:")
        dup_mask = df.duplicated(subset=TEXT_COLUMNS, keep=False)
        sample_dups = df[dup_mask].sort_values(TEXT_COLUMNS).head(6)
        for _, r in sample_dups.iterrows():
            print(f"    {r['id']} | {r['sport']} | {r['task_type']} | {r['anchor_mm'][:70]}...")

    # Check if exact anchor duplicates repeat across task_types or within the same task_type
    anchor_counts = Counter(df["anchor_mm"])
    repeated_anchors = {k: v for k, v in anchor_counts.items() if v > 1}
    if repeated_anchors:
        within_task_anchor_dups = int(
            df.duplicated(subset=["sport", "task_type", "anchor_mm"], keep="first").sum()
        )
        print(
            f"  Repeated `anchor_mm` strings: {len(repeated_anchors):,} unique anchors appear >1x "
            f"(duplicates within same sport+task_type: {within_task_anchor_dups:,})"
        )
        top_anchors = sorted(repeated_anchors.items(), key=lambda x: -x[1])[:3]
        for txt, cnt in top_anchors:
            tasks = df.loc[df["anchor_mm"] == txt, "task_type"].value_counts().to_dict()
            print(f"    [{cnt}x] {txt[:75]}... -> {tasks}")

    # Unique text-tuple breakdown by sport x task_type + score-jitter check
    dedup_text = df.drop_duplicates(subset=["sport", "task_type", *TEXT_COLUMNS])
    ct_unique_text = pd.crosstab(dedup_text["sport"], dedup_text["task_type"], margins=True)
    print(f"\n  Unique text tuples by `sport` x `task_type` (n={len(dedup_text):,}):")
    print(ct_unique_text.to_string())

    score_jitter_groups = 0
    for _, grp in df.groupby(["sport", "task_type", *TEXT_COLUMNS]):
        if grp["similarity_score_num"].nunique() > 1:
            score_jitter_groups += 1
    print(
        f"\n  Text tuples with differing `similarity_score` across copies: "
        f"{score_jitter_groups:,} (explains difference between full-row and text-tuple unique counts)"
    )

    report["exact_duplicates"] = {
        "duplicate_rows_excluding_id": dup_full_no_id,
        "unique_rows_excluding_id": int(len(df) - dup_full_no_id),
        "duplicate_text_tuples": dup_text_tuple,
        "unique_text_tuples": int(len(dedup_text)),
        "duplicate_anchor_positive_pairs": dup_anchor_pos,
        "score_jittered_text_tuples": score_jitter_groups,
        "unique_text_tuples_by_sport_x_task": ct_unique_text.to_dict(),
        "per_column": col_exact_dups,
        "same_row_collisions": {
            "anchor_eq_positive": same_anchor_pos,
            "anchor_eq_negative": same_anchor_neg,
            "positive_eq_negative": same_pos_neg,
        },
    }

    # 6. Near-Duplicate Analysis (Character n-gram TF-IDF Cosine Similarity)
    print_section("6. NEAR-DUPLICATE ANALYSIS (CHAR 3-5 GRAM TF-IDF COSINE)")
    near_dup_report: dict[str, Any] = {}
    ids_list = df["id"].tolist()
    for col in TEXT_COLUMNS:
        res = find_near_duplicates_tfidf(df[col].tolist(), ids_list, threshold=0.90)
        near_dup_report[col] = res
        print(
            f"  Column `{col:20s}`: pairs>=0.90: {res['near_dup_pairs_ge_90']:,} "
            f"(rows: {res['unique_rows_involved_ge_90']:,}), "
            f"pairs>=0.95: {res['near_dup_pairs_ge_95']:,} "
            f"(rows: {res['unique_rows_involved_ge_95']:,})"
        )
        for sample in res["sample_pairs"][:2]:
            print(
                f"    sim={sample['cosine_sim']:.4f} ({sample['id_a']} vs {sample['id_b']}): "
                f"\"{sample['text_a'][:55]}...\" <-> \"{sample['text_b'][:55]}...\""
            )
    report["near_duplicates"] = near_dup_report

    # 7. Summary Statistics
    print_section("7. SUMMARY STATISTICS")
    report["distributions"] = {
        "sport": print_distribution(df, "sport"),
        "task_type": print_distribution(df, "task_type"),
        "language_style": print_distribution(df, "language_style"),
        "relation_label": print_distribution(df, "relation_label"),
    }

    print("\n--- Cross-tabulation: `sport` x `task_type` ---")
    ct_sport_task = pd.crosstab(df["sport"], df["task_type"], margins=True)
    print(ct_sport_task.to_string())

    print("\n--- Cross-tabulation: `task_type` x `relation_label` ---")
    ct_task_rel = pd.crosstab(df["task_type"], df["relation_label"], margins=True)
    print(ct_task_rel.to_string())

    print("\n--- Cross-tabulation: `sport` x `language_style` ---")
    ct_sport_style = pd.crosstab(df["sport"], df["language_style"], margins=True)
    print(ct_sport_style.to_string())

    report["crosstabs"] = {
        "sport_x_task_type": ct_sport_task.to_dict(),
        "task_type_x_relation_label": ct_task_rel.to_dict(),
        "sport_x_language_style": ct_sport_style.to_dict(),
    }

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nSaved structured JSON audit report to: {report_json}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit myanmar_sports_semantic_5k_dataset for quality, duplicates, and statistics."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to combined CSV (auto-detected from repo root or raw/ if omitted).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save the full audit report as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    if args.input is not None:
        combined = args.input.resolve()
        batch_dir = combined.parent
        batch_csvs = sorted(batch_dir.glob("batch*_semantic_1k.csv"))
        batch_jsonls = sorted(batch_dir.glob("batch*_semantic_1k.jsonl"))
    else:
        combined, batch_csvs, batch_jsonls = resolve_default_paths(repo_root)

    run_audit(combined, batch_csvs, batch_jsonls, report_json=args.report_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
