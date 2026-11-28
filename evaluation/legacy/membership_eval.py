"""Does a document really belong to its topic? LLM-judged evaluation of membership scores.

Fits todds, draws an iid random sample of inlier documents, asks an LLM judge (OpenRouter
chat completions, reasoning off, JSON answer) whether each document belongs to its topic
(topic shown as keywords + its 3 most representative documents), then reports for each
per-document signal: ROC AUC vs the verdict, Spearman vs the judge's 0-1 score, and the
judged precision of the documents kept when the lowest q% are filtered out (one global
threshold, as ``quality_metric="membership"`` does).

    OPENAI_API_KEY=... OPENROUTER_API_KEY=... \\
    python -m evaluation.membership_eval --sample-size 2000 --n-judged 600 --nr-topics 20

Reference run (20news, 2000 docs, seed 2, text-embedding-3-large@512, claude-haiku-5.5,
600 judged docs, ~$0.05): membership AUC 0.83 (auto: 0.84), PPR share 0.78, embedding
confidence 0.76, eigenvector centrality 0.53; dropping the 30 % lowest-membership docs
raises judged precision 0.61 -> 0.78.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from todds import TopicModel, make_embedder
from todds.community import eigenvector_centrality

from .datasets import load_20newsgroups
from .harness import CachedDocEmbedding

PROMPT = """You evaluate a topic model. A TOPIC is described by its keywords and three of its most representative documents. Decide whether the CANDIDATE document genuinely belongs to this topic.

TOPIC keywords: {kw}
Representative documents:
{reps}

CANDIDATE document:
\"\"\"{doc}\"\"\"

Answer with JSON only: {{"belongs": "yes" or "no", "score": number between 0 and 1}}
score: 0 = unrelated or empty/noise, 0.5 = loosely related, 1 = clearly about this topic."""


def _clean(text: str, n: int) -> str:
    return re.sub(r"\s+", " ", text).strip()[:n]


PROMPT_DOCS = """You evaluate a topic model. A TOPIC is described by {n} of its most representative documents{with_kw}. Decide whether the CANDIDATE document is in the same topic as them.

{kw}Representative documents:
{reps}

CANDIDATE document:
\"\"\"{doc}\"\"\"

Answer with JSON only: {{"belongs": "yes" or "no", "score": number between 0 and 1}}
score: 0 = unrelated or empty/noise, 0.5 = loosely related, 1 = clearly the same topic."""

DECISION_QUESTION_DOCS = {"belongs": {
    "type": "choice",
    "instructions": "A TOPIC of a topic model is described by some of its most representative "
                    "documents (and possibly keywords). Decide whether the CANDIDATE document is "
                    "in the same topic as the representative documents.",
    "criteria": {"yes": "the candidate document is about the same topic as the representative documents",
                 "no": "the candidate document is about another subject, only loosely related, or empty/noise"}}}

DECISION_QUESTION = {"belongs": {
    "type": "choice",
    "instructions": "A TOPIC of a topic model is described by its keywords and three of its most "
                    "representative documents. Decide whether the CANDIDATE document genuinely "
                    "belongs to this topic.",
    "criteria": {"yes": "the candidate document is clearly about this topic",
                 "no": "the candidate document is unrelated, only loosely related, or empty/noise"}}}


def judge(prompts: list[str], model: str, api_key: str, workers: int = 16) -> pd.DataFrame:
    import requests

    if model.startswith("liquid/d"):      # decision models: OpenRouter /alpha/decisions
        def ask_decision(msg):
            state = msg.split("\n\n", 1)[1].rsplit("\n\nAnswer with JSON", 1)[0]
            err = ""
            for attempt in range(4):
                try:
                    r = requests.post("https://openrouter.ai/api/alpha/decisions", timeout=90,
                                      headers={"Authorization": f"Bearer {api_key}"},
                                      json={"model": model, "state": state,
                                            "questions": DECISION_QUESTION_DOCS
                                            if "is in the same topic as them" in msg
                                            else DECISION_QUESTION})
                    j = r.json(); a = j["answers"]["belongs"]
                    return {"belongs": a["choice"] == "yes",
                            "score": float(a["probabilities"]["yes"]),
                            "cost": j.get("usage", {}).get("cost", np.nan)}
                except Exception as e:
                    err = str(e)[:120]
                    time.sleep(2 * (attempt + 1))
            return {"belongs": np.nan, "score": np.nan, "cost": np.nan, "error": err}

        with ThreadPoolExecutor(workers) as ex:
            return pd.DataFrame(list(ex.map(ask_decision, prompts)))

    def ask(msg):
        err = ""
        for attempt in range(4):
            try:
                r = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions", timeout=90,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": [{"role": "user", "content": msg}],
                          "temperature": 0, "max_tokens": 100,
                          "reasoning": {"enabled": False}, "usage": {"include": True}})
                j = r.json()
                o = json.loads(re.search(r"\{.*\}", j["choices"][0]["message"]["content"],
                                         re.S).group(0))
                return {"belongs": o["belongs"] == "yes", "score": float(o["score"]),
                        "cost": j.get("usage", {}).get("cost", np.nan)}
            except Exception as e:  # network / parsing: retry with backoff
                err = str(e)[:120]
                time.sleep(2 * (attempt + 1))
        return {"belongs": np.nan, "score": np.nan, "cost": np.nan, "error": err}

    with ThreadPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(ask, prompts)))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--n-judged", type=int, default=600)
    p.add_argument("--nr-topics", type=int, default=None)
    p.add_argument("--min-topic-size", type=int, default=5)
    p.add_argument("--embedding", default="openai:text-embedding-3-large:512")
    p.add_argument("--judge-model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_membership.csv")
    a = p.parse_args(argv)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("set OPENROUTER_API_KEY")

    ds = load_20newsgroups(sample_size=a.sample_size, seed=a.seed)
    texts = ds.texts
    base = make_embedder(a.embedding)
    emb = CachedDocEmbedding(base, texts, base.encode(texts))
    res = TopicModel(embedding=emb, nr_topics=a.nr_topics, min_topic_size=a.min_topic_size,
                     seed=a.seed, verbose=False).fit(texts)
    y = res.doc_topics
    inl = np.flatnonzero(y >= 0)
    signals = {
        "membership": res.doc_scores, "ppr_share": res.doc_ppr_share,
        "confidence": res.doc_confidence,
        "eigenvector": eigenvector_centrality(res.cograph.adjacency())[:len(y)],
        "length": np.array([len(t) for t in texts], dtype=float),
    }
    kw = {int(t): k for t, k in zip(res.topics.topic, res.topics.keywords) if t >= 0}
    reps = {int(t): d[:3] for t, d in zip(res.topics.topic, res.topics.docs) if t >= 0}
    rng = np.random.default_rng(a.seed)
    docs = rng.choice(inl, size=min(a.n_judged, len(inl)), replace=False)
    prompts = [PROMPT.format(kw=", ".join(kw[y[d]]),
                             reps="\n".join(f"- {_clean(texts[r], 300)}" for r in reps[y[d]]),
                             doc=_clean(texts[d], 1500) or "(empty)") for d in docs]
    j = judge(prompts, a.judge_model, api_key)
    j["doc"], j["topic"] = docs, y[docs]
    for name, s in signals.items():
        j[name] = s[docs]
    j.to_csv(a.out, index=False)
    j = j.dropna(subset=["belongs"])
    ok = j.belongs.astype(bool)
    print(f"{len(j)} judged, cost ${j.cost.sum():.3f}, precision without filter {ok.mean():.3f}")
    rows = []
    for name, s in signals.items():
        row = {"signal": name, "auc": roc_auc_score(ok, j[name]),
               "spearman": spearmanr(j.score, j[name])[0]}
        for q in (0.1, 0.2, 0.3, 0.5):
            row[f"keep{int(100 * (1 - q))}%"] = ok[j[name] >= np.quantile(s[inl], q)].mean()
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()


def judge_decision_batched(topic_blocks, model, api_key, workers=16):
    """One /alpha/decisions request per (topic, chunk of candidates): the state holds the
    topic description and the numbered candidates, with one choice question per candidate.
    ``topic_blocks``: list of (description, [candidate texts]). Returns, per block, a list
    of (belongs, P(yes)) or (None, nan) on failure."""
    import requests

    def ask(block):
        desc, cands = block
        state = desc + "\n\n" + "\n\n".join(
            f'CANDIDATE {i + 1}:\n"""{c}"""' for i, c in enumerate(cands))
        qs = {f"c{i + 1}": {
            "type": "choice",
            "instructions": "A TOPIC of a topic model is described by some of its most "
                            "representative documents (and possibly keywords). Decide whether "
                            f"CANDIDATE {i + 1} is in the same topic as the representative "
                            "documents. Judge each candidate on its own.",
            "criteria": DECISION_QUESTION_DOCS["belongs"]["criteria"]} for i in range(len(cands))}
        for attempt in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/alpha/decisions", timeout=120,
                                  headers={"Authorization": f"Bearer {api_key}"},
                                  json={"model": model, "state": state, "questions": qs})
                a = r.json()["answers"]
                return [(a[f"c{i + 1}"]["choice"] == "yes",
                         float(a[f"c{i + 1}"]["probabilities"]["yes"])) for i in range(len(cands))]
            except Exception:
                time.sleep(3 * (attempt + 1))
        return [(None, float("nan"))] * len(cands)

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(ask, topic_blocks))
