"""CLI entrypoint: run the comparison harness.

Examples
--------
    python -m evaluation.run_evaluation --dataset 20news --sample-size 2000 --out results.csv
    python -m evaluation.run_evaluation --dataset jsonl --path my.jsonl --no-bertopic
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .datasets import load_20newsgroups, load_jsonl
from .harness import format_report, run_comparison


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="todds evaluation harness")
    p.add_argument("--dataset", choices=["20news", "jsonl"], default="20news")
    p.add_argument("--path", help="path to a .jsonl file (dataset=jsonl)")
    p.add_argument("--text-field", default="text")
    p.add_argument("--label-field", default=None)
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--categories", nargs="*", default=None,
                   help="20news categories to keep (default: all 20)")
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--min-topic-size", type=int, default=10)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stemmer", choices=["lemmatize", "snowball", "none"], default="none")
    p.add_argument("--nr-topics", type=int, default=None,
                   help="force N topics (todds: spectral aggregation, BERTopic: reduction)")
    p.add_argument("--no-variants", action="store_true",
                   help="skip the odds / tfidf graph variants")
    p.add_argument("--no-bertopic", action="store_true")
    p.add_argument("--out", default=None, help="write the comparison table to this CSV")
    args = p.parse_args(argv)

    if args.dataset == "20news":
        ds = load_20newsgroups(sample_size=args.sample_size,
                               categories=args.categories, seed=args.seed)
    else:
        if not args.path:
            print("--path is required with --dataset jsonl", file=sys.stderr)
            return 2
        ds = load_jsonl(args.path, text_field=args.text_field,
                        label_field=args.label_field)

    print(f"dataset={ds.name}  n_docs={len(ds.texts)}  "
          f"n_classes={len(set(ds.labels)) if ds.labels else 0}")
    df = run_comparison(ds.texts, labels=ds.labels, embedding_spec=args.embedding,
                        min_topic_size=args.min_topic_size, seed=args.seed,
                        include_bertopic=not args.no_bertopic, top_n=args.top_n,
                        stemmer=args.stemmer, include_variants=not args.no_variants,
                        nr_topics=args.nr_topics)

    print("\n===== COMPARISON =====")
    print(format_report(df))
    if args.out:
        df.to_csv(args.out)
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
