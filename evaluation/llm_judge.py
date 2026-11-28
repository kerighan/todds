"""LLM-as-a-judge topic quality: does the document really belong to its assigned topic?

Uses aiquery.ask_jev_many (OpenRouter /alpha/decisions endpoint) to ask, for a sample
of (topic, document) pairs per model:
  - "appartient": choice oui/non
  - "pertinence": score 0..1

Then aggregates: judge precision per model, correlation between assignment confidence
(doc_scores) and judge score, precision by confidence tercile, and prints examples.

Run:
  OPENROUTER_API_KEY=sk-or-v1-... python -m evaluation.llm_judge --sample-size 1000 --per-topic 3
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from todds import TopicModel, make_embedder
from todds.metrics import evaluate
from todds.preprocessing import preprocess

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding, make_bertopic

QUESTIONS = None  # built lazily (pydantic models)


def build_questions():
    from aiquery import ChoiceQuestion, ScoreQuestion
    return {
        "appartient": ChoiceQuestion(
            instructions="Decide whether the DOCUMENT belongs to the TOPIC described by its keywords.",
            criteria={"oui": "the document is clearly and specifically about this topic",
                      "non": "the document is off-topic, or only vaguely/loosely related"}),
        "pertinence": ScoreQuestion(
            instructions="Rate how strongly the DOCUMENT belongs to the TOPIC described by its keywords.",
            criteria=["0.0 = completely unrelated", "0.5 = vaguely related",
                      "1.0 = perfectly on-topic"]),
    }


def make_state(keywords: list[str], doc: str, max_chars: int = 1500) -> str:
    return (f"TOPIC keywords: {', '.join(keywords)}\n\n"
            f"DOCUMENT:\n{doc[:max_chars]}")


def judge_samples(states, api_key, model, max_workers=16):
    from aiquery import ask_jev_many
    resps = ask_jev_many(states, build_questions(), model=model, api_key=api_key,
                         max_workers=max_workers, retries=3, timeout=120,
                         desc="topic-judge", store=False)
    out = []
    for r in resps:
        if r is None:
            out.append((None, np.nan, np.nan))
            continue
        choice = r.typed("appartient", "choice").choice
        score = r.typed("pertinence", "score").score
        out.append((choice, float(score), r.cost))
    return out


def run_model(name, doc_topics, doc_scores, keywords_by_topic, texts, labels,
              api_key, judge_model, per_topic, seed):
    rng = np.random.default_rng(seed)
    samples = []  # (topic, doc_idx)
    for t in sorted(set(doc_topics) - {-1}):
        docs = np.where(doc_topics == t)[0]
        pick = rng.choice(docs, size=min(per_topic, len(docs)), replace=False)
        samples += [(int(t), int(d)) for d in pick]
    states = [make_state(keywords_by_topic[t], texts[d]) for t, d in samples]
    verdicts = judge_samples(states, api_key, judge_model)
    rows = []
    for (t, d), (choice, score, cost) in zip(samples, verdicts):
        rows.append({"model": name, "topic": t, "doc": d,
                     "conf": float(doc_scores[d]) if doc_scores is not None else np.nan,
                     "gold": int(labels[d]),
                     "judge_choice": choice, "judge_score": score, "cost": cost})
    return pd.DataFrame(rows)


def summarize(df):
    rows = []
    for name, g in df.groupby("model"):
        prec = float((g.judge_choice == "oui").mean())
        rho, p = spearmanr(g.conf, g.judge_score) if g.conf.notna().all() and len(g) > 3 else (np.nan, np.nan)
        g2 = g.copy()
        g2["conf_tercile"] = pd.qcut(g2.conf.rank(method="first"), 3, labels=["low", "mid", "high"])
        by_tercile = g2.groupby("conf_tercile", observed=True).apply(
            lambda x: pd.Series({"n": len(x), "judge_prec": (x.judge_choice == "oui").mean(),
                                 "mean_score": x.judge_score.mean()}), include_groups=False)
        rows.append({"model": name, "n_samples": len(g), "judge_precision": prec,
                     "mean_judge_score": float(g.judge_score.mean()),
                     "spearman_conf_score": float(rho), "p": float(p),
                     "cost_usd": float(g.cost.sum()),
                     "prec_low_conf": float(by_tercile.loc["low", "judge_prec"]),
                     "prec_high_conf": float(by_tercile.loc["high", "judge_prec"])})
    return pd.DataFrame(rows).set_index("model"), by_tercile


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--per-topic", type=int, default=3)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--judge-model", default=os.getenv("DECISION_MODEL", "liquid/d1.2-ultra"))
    p.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if not args.api_key:
        raise SystemExit("set OPENROUTER_API_KEY or pass --api-key")

    ds = load_20newsgroups(sample_size=args.sample_size, seed=args.seed)
    texts, labels = ds.texts, np.array(ds.labels)
    base = make_embedder(args.embedding)
    X = base.encode(texts, show_progress=True)
    emb = CachedDocEmbedding(base, texts, X)

    runs = {}
    for name, over in [("hybrid_sem-q05", dict(agg_mode="hybrid", semantic_edges=True)),
                       ("base-q05", dict(agg_mode="keywords", semantic_edges=False))]:
        print(f"=== fit {name} ===", flush=True)
        m = TopicModel(embedding=emb, vectorizer="bm25", stemmer="none", nr_topics=20,
                       min_topic_size=5, assign="centroid", outlier_mode="quantile",
                       outlier_quantile=0.05, k=3, seed=args.seed, verbose=False, **over)
        res = m.fit(texts)
        kw = {int(r.topic): list(r.keywords)[:10]
              for _, r in res.topics.iterrows() if r.topic != -1}
        runs[name] = (res.doc_topics, res.doc_scores, kw)

    print("=== fit bertopic ===", flush=True)
    bt = make_bertopic(emb, min_topic_size=5, seed=args.seed)
    topics, probs = bt.fit_transform(texts)
    topics = np.asarray(topics)
    probs = np.asarray(probs)
    conf = probs.max(axis=1) if probs.ndim == 2 else probs
    kw = {int(t): [w for w, _ in bt.get_topic(int(t))[:10]]
          for t in sorted(set(topics) - {-1})}
    runs["bertopic"] = (topics, conf, kw)

    frames = []
    for name, (dt, sc, kw) in runs.items():
        print(f"=== judge {name} ===", flush=True)
        frames.append(run_model(name, dt, sc, kw, texts, labels,
                                args.api_key, args.judge_model, args.per_topic, args.seed))
    df = pd.concat(frames).reset_index(drop=True)
    df.to_csv("results_llm_judge.csv", index=False)

    summ, by_tercile = summarize(df)
    print("\n===== LLM JUDGE SUMMARY =====")
    print(summ.round(3).to_string())
    print("\n===== BY CONFIDENCE TERCILE =====")
    print(by_tercile.round(3).to_string())

    print("\n===== EXAMPLES: high-conf judged NON (false positives) =====")
    ex = df[(df.judge_choice == "non")].sort_values("conf", ascending=False).head(5)
    for _, r in ex.iterrows():
        print(f"[{r.model}] topic={r.topic} conf={r.conf:.2f} gold={r.gold} score={r.judge_score:.2f}")
        print("   doc:", texts[int(r.doc)][:200].replace("\n", " "))
    print("\n===== EXAMPLES: low-conf judged OUI (missed good docs) =====")
    ex = df[(df.judge_choice == "oui")].sort_values("conf").head(5)
    for _, r in ex.iterrows():
        print(f"[{r.model}] topic={r.topic} conf={r.conf:.2f} gold={r.gold} score={r.judge_score:.2f}")
        print("   doc:", texts[int(r.doc)][:200].replace("\n", " "))
    print(f"\nwritten to results_llm_judge.csv  (total judge cost: ${df.cost.sum():.4f})")
    return df


if __name__ == "__main__":
    main()
