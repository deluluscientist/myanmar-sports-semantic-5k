#!/usr/bin/env python3
"""Baseline zero-shot evaluation and multi-task fine-tuning for Myanmar Sports Semantic 5K.

Supports any `sentence-transformers` multilingual bi-encoder (e.g., `intfloat/multilingual-e5-small`,
`BAAI/bge-m3`, `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`).

Evaluation metrics reported on `validation` and `test` splits:
  1. Triplet Accuracy & Margin (`task_type == "triplet"`): cos(anchor, pos) > cos(anchor, neg),
     overall and broken down by sport.
  2. Pairwise STS Correlation (`similarity_pair` alone, and combined `similarity_pair` +
     `paraphrase` + `disambiguation`): Spearman rho and Pearson r against `similarity_score`.
  3. Register Paraphrase vs. Cross-Sport Disambiguation separation: mean cosine similarity gap.

Usage examples:
  # Zero-shot baseline evaluation
  python scripts/train_or_eval_embeddings.py --mode eval --model intfloat/multilingual-e5-small

  # Multi-task fine-tuning (triplets + graded similarity pairs) with before/after evaluation
  python scripts/train_or_eval_embeddings.py --mode train --model intfloat/multilingual-e5-small --epochs 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    """Load a split from Parquet (preferred), falling back to JSONL or CSV."""
    parquet_path = data_dir / f"{split}.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    jsonl_path = data_dir / "jsonl" / f"{split}.jsonl"
    if jsonl_path.exists():
        return pd.read_json(jsonl_path, lines=True)

    csv_path = data_dir / "csv" / f"{split}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, encoding="utf-8", keep_default_na=False)

    raise FileNotFoundError(
        f"Could not find split '{split}' in {data_dir}. Run `python scripts/split_dataset.py` first."
    )


def should_use_e5_prefix(model_name: str, override: str) -> bool:
    if override == "on":
        return True
    if override == "off":
        return False
    return "e5" in model_name.lower()


def apply_prefix(texts: list[str], prefix: str) -> list[str]:
    if not prefix:
        return texts
    return [f"{prefix}{t}" for t in texts]


def rowwise_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute row-wise cosine similarity for two (N, D) embedding matrices."""
    a_norm = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return np.sum(a_norm * b_norm, axis=1)


def evaluate_split(
    model: Any,
    df: pd.DataFrame,
    split_name: str,
    use_e5_prefix: bool,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate triplet accuracy, STS correlation, and paraphrase/disambiguation separation."""
    q_prefix = "query: " if use_e5_prefix else ""
    p_prefix = "passage: " if use_e5_prefix else ""
    metrics: dict[str, Any] = {"split": split_name, "num_rows": int(len(df))}

    # 1. Triplet accuracy (anchor, positive, negative)
    triplets = df[df["task_type"] == "triplet"].reset_index(drop=True)
    if len(triplets) > 0:
        a_emb = model.encode(
            apply_prefix(triplets["anchor_mm"].tolist(), q_prefix),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        p_emb = model.encode(
            apply_prefix(triplets["positive_or_pair_mm"].tolist(), p_prefix),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        n_emb = model.encode(
            apply_prefix(triplets["negative_mm"].tolist(), p_prefix),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sim_pos = rowwise_cosine(a_emb, p_emb)
        sim_neg = rowwise_cosine(a_emb, n_emb)
        correct = sim_pos > sim_neg
        margins = sim_pos - sim_neg

        per_sport: dict[str, float] = {}
        for sport, idxs in triplets.groupby("sport").groups.items():
            idx_arr = np.asarray(list(idxs))
            per_sport[str(sport)] = round(float(correct[idx_arr].mean()), 4)

        metrics["triplet"] = {
            "count": int(len(triplets)),
            "accuracy": round(float(correct.mean()), 4),
            "mean_pos_cosine": round(float(sim_pos.mean()), 4),
            "mean_neg_cosine": round(float(sim_neg.mean()), 4),
            "mean_margin": round(float(margins.mean()), 4),
            "accuracy_by_sport": per_sport,
        }

    # 2. Pairwise STS metrics (similarity_pair alone & all non-triplet pairs)
    pair_subsets = {
        "similarity_pair_only": df[df["task_type"] == "similarity_pair"].reset_index(drop=True),
        "all_pairs": df[
            df["task_type"].isin(["similarity_pair", "paraphrase", "disambiguation"])
        ].reset_index(drop=True),
    }
    for key, sub in pair_subsets.items():
        if len(sub) < 3:
            continue
        emb1 = model.encode(
            apply_prefix(sub["anchor_mm"].tolist(), q_prefix),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb2 = model.encode(
            apply_prefix(sub["positive_or_pair_mm"].tolist(), q_prefix),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = rowwise_cosine(emb1, emb2)
        gold = sub["similarity_score"].astype(float).to_numpy()
        sp = spearmanr(gold, sims)
        pe = pearsonr(gold, sims)
        metrics[key] = {
            "count": int(len(sub)),
            "spearman_rho": round(float(sp.statistic), 4),
            "pearson_r": round(float(pe.statistic), 4),
            "mean_pred_cosine": round(float(sims.mean()), 4),
            "mean_gold_score": round(float(gold.mean()), 4),
        }

        if key == "all_pairs":
            # Separation between paraphrase (0.95) and disambiguation (0.30)
            para_mask = (sub["task_type"] == "paraphrase").to_numpy()
            disamb_mask = (sub["task_type"] == "disambiguation").to_numpy()
            if para_mask.any() and disamb_mask.any():
                para_mean = float(sims[para_mask].mean())
                disamb_mean = float(sims[disamb_mask].mean())
                metrics["paraphrase_vs_disambiguation"] = {
                    "paraphrase_mean_cosine": round(para_mean, 4),
                    "disambiguation_mean_cosine": round(disamb_mean, 4),
                    "separation_gap": round(para_mean - disamb_mean, 4),
                }

    return metrics


def print_metrics(label: str, results: dict[str, dict[str, Any]]) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {label}")
    print(f"{'=' * 74}")
    for split_name, m in results.items():
        print(f"\n[{split_name.upper()}] (n={m['num_rows']})")
        if "triplet" in m:
            t = m["triplet"]
            print(
                f"  Triplet Accuracy (n={t['count']:2d})          : {t['accuracy'] * 100:6.2f}% "
                f"(pos={t['mean_pos_cosine']:.4f}, neg={t['mean_neg_cosine']:.4f}, "
                f"margin={t['mean_margin']:+.4f})"
            )
            for sport, acc in t["accuracy_by_sport"].items():
                print(f"    - {sport:28s}: {acc * 100:6.2f}%")
        if "similarity_pair_only" in m:
            s = m["similarity_pair_only"]
            print(
                f"  Similarity Pairs (n={s['count']:2d})          : "
                f"Spearman={s['spearman_rho']:+.4f}, Pearson={s['pearson_r']:+.4f}"
            )
        if "all_pairs" in m:
            a = m["all_pairs"]
            print(
                f"  All Non-Triplet Pairs (n={a['count']:2d})     : "
                f"Spearman={a['spearman_rho']:+.4f}, Pearson={a['pearson_r']:+.4f}"
            )
        if "paraphrase_vs_disambiguation" in m:
            pd_m = m["paraphrase_vs_disambiguation"]
            print(
                f"  Paraphrase vs Disambiguation     : "
                f"para={pd_m['paraphrase_mean_cosine']:.4f}, "
                f"disamb={pd_m['disambiguation_mean_cosine']:.4f}, "
                f"gap={pd_m['separation_gap']:+.4f}"
            )


def train_model(
    model: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path,
    use_e5_prefix: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Any:
    """Fine-tune the bi-encoder jointly on triplets (MNRL) and graded pairs (CoSENT/Cosine)."""
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    q_prefix = "query: " if use_e5_prefix else ""
    p_prefix = "passage: " if use_e5_prefix else ""

    # Dataset 1: Contrastive triplets
    trip_df = train_df[train_df["task_type"] == "triplet"]
    triplet_train_ds = Dataset.from_dict(
        {
            "anchor": apply_prefix(trip_df["anchor_mm"].tolist(), q_prefix),
            "positive": apply_prefix(trip_df["positive_or_pair_mm"].tolist(), p_prefix),
            "negative": apply_prefix(trip_df["negative_mm"].tolist(), p_prefix),
        }
    )

    # Dataset 2: Graded similarity pairs (similarity_pair + paraphrase + disambiguation)
    pair_df = train_df[
        train_df["task_type"].isin(["similarity_pair", "paraphrase", "disambiguation"])
    ]
    pair_train_ds = Dataset.from_dict(
        {
            "sentence1": apply_prefix(pair_df["anchor_mm"].tolist(), q_prefix),
            "sentence2": apply_prefix(pair_df["positive_or_pair_mm"].tolist(), q_prefix),
            "score": pair_df["similarity_score"].astype(float).tolist(),
        }
    )

    # Validation splits for trainer monitoring
    val_trip_df = val_df[val_df["task_type"] == "triplet"]
    triplet_val_ds = Dataset.from_dict(
        {
            "anchor": apply_prefix(val_trip_df["anchor_mm"].tolist(), q_prefix),
            "positive": apply_prefix(val_trip_df["positive_or_pair_mm"].tolist(), p_prefix),
            "negative": apply_prefix(val_trip_df["negative_mm"].tolist(), p_prefix),
        }
    )
    val_pair_df = val_df[
        val_df["task_type"].isin(["similarity_pair", "paraphrase", "disambiguation"])
    ]
    pair_val_ds = Dataset.from_dict(
        {
            "sentence1": apply_prefix(val_pair_df["anchor_mm"].tolist(), q_prefix),
            "sentence2": apply_prefix(val_pair_df["positive_or_pair_mm"].tolist(), q_prefix),
            "score": val_pair_df["similarity_score"].astype(float).tolist(),
        }
    )

    train_datasets = {"triplets": triplet_train_ds, "pairs": pair_train_ds}
    eval_datasets = {"triplets": triplet_val_ds, "pairs": pair_val_ds}
    loss_dict = {
        "triplets": losses.MultipleNegativesRankingLoss(model),
        "pairs": losses.CosineSimilarityLoss(model),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_triplets_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=10,
        seed=seed,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_datasets,
        eval_dataset=eval_datasets,
        loss=loss_dict,
    )
    trainer.train()

    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    print(f"\nSaved fine-tuned model to: {final_dir}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate or fine-tune a multilingual embedding model on Myanmar Sports Semantic 5K."
    )
    parser.add_argument(
        "--mode",
        choices=["eval", "train"],
        default="eval",
        help="'eval' for zero-shot evaluation; 'train' for fine-tuning + before/after evaluation.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="intfloat/multilingual-e5-small",
        help="Hugging Face model ID or local path (e.g., intfloat/multilingual-e5-small, BAAI/bge-m3).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing train/validation/test splits (defaults to <repo_root>/data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save fine-tuned model checkpoints (defaults to outputs/<model_slug>).",
    )
    parser.add_argument(
        "--e5-prefix",
        choices=["auto", "on", "off"],
        default="auto",
        help="Apply 'query: '/'passage: ' prefixes (default: 'auto' enables for E5 models).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "Error: `sentence-transformers` is not installed.\n"
            "Install dependencies with:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = (args.data_dir or (repo_root / "data")).resolve()
    val_df = load_split(data_dir, "validation")
    test_df = load_split(data_dir, "test")

    use_e5_prefix = should_use_e5_prefix(args.model, args.e5_prefix)
    print(f"Loading model  : {args.model}")
    print(f"E5 prefixes    : {'enabled' if use_e5_prefix else 'disabled'}")
    print(f"Data directory : {data_dir}")

    model = SentenceTransformer(args.model)

    baseline_results = {
        "validation": evaluate_split(model, val_df, "validation", use_e5_prefix, args.batch_size),
        "test": evaluate_split(model, test_df, "test", use_e5_prefix, args.batch_size),
    }
    print_metrics(f"BASELINE ZERO-SHOT EVALUATION ({args.model})", baseline_results)

    summary_payload: dict[str, Any] = {
        "model": args.model,
        "e5_prefix": use_e5_prefix,
        "baseline": baseline_results,
    }

    if args.mode == "train":
        train_df = load_split(data_dir, "train")
        model_slug = args.model.replace("/", "__")
        output_dir = (args.output_dir or (repo_root / "outputs" / model_slug)).resolve()
        model = train_model(
            model=model,
            train_df=train_df,
            val_df=val_df,
            output_dir=output_dir,
            use_e5_prefix=use_e5_prefix,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        finetuned_results = {
            "validation": evaluate_split(
                model, val_df, "validation", use_e5_prefix, args.batch_size
            ),
            "test": evaluate_split(model, test_df, "test", use_e5_prefix, args.batch_size),
        }
        print_metrics(f"POST-FINE-TUNING EVALUATION ({args.model})", finetuned_results)
        summary_payload["finetuned"] = finetuned_results

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nSaved evaluation metrics to: {args.metrics_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
