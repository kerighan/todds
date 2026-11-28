"""Dataset loaders for the evaluation harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass
class Dataset:
    texts: list[str]
    labels: list[int] | None
    label_names: list[str] | None
    name: str


def load_20newsgroups(
    sample_size: int | None = 2000,
    categories: Sequence[str] | None = None,
    seed: int = 0,
) -> Dataset:
    """20 newsgroups (headers/footers/quotes stripped), optionally subsampled."""
    from sklearn.datasets import fetch_20newsgroups

    bunch = fetch_20newsgroups(subset="all", categories=categories,
                               remove=("headers", "footers", "quotes"))
    keep = [i for i, t in enumerate(bunch.data) if t and not t.isspace()]
    texts = [bunch.data[i] for i in keep]
    labels = [int(bunch.target[i]) for i in keep]

    if sample_size is not None and sample_size < len(texts):
        import numpy as np
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(texts), size=sample_size, replace=False))
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

    names = [bunch.target_names[i] for i in sorted(set(labels))]
    return Dataset(texts=texts, labels=labels, label_names=names, name="20newsgroups")


def load_jsonl(path: str | Path, text_field: str = "text",
               label_field: str | None = None) -> Dataset:
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(obj[text_field])
            labels.append(obj.get(label_field) if label_field else None)
    if labels and all(l is None for l in labels):
        labels = None
    names = None
    if labels is not None:
        uniq = sorted(set(labels))
        names = [str(u) for u in uniq]
        remap = {u: i for i, u in enumerate(uniq)}
        labels = [remap[l] for l in labels]
    return Dataset(texts=texts, labels=labels, label_names=names, name=Path(path).stem)


# ---------------------------------------------------------------- benchmark suite

def _subsample(texts, labels, names, name, lang, sample_size, seed, max_chars):
    """Drop near-empty docs, truncate, subsample, remap labels to 0..k-1."""
    import numpy as np
    keep = [i for i, t in enumerate(texts) if t and len(t.strip()) >= 30]
    rng = np.random.default_rng(seed)
    if sample_size is not None and sample_size < len(keep):
        keep = sorted(rng.choice(keep, size=sample_size, replace=False).tolist())
    texts = [texts[i].strip()[:max_chars] for i in keep]
    labels = [labels[i] for i in keep]
    uniq = sorted(set(labels))
    remap = {u: i for i, u in enumerate(uniq)}
    ds = Dataset(texts=texts, labels=[remap[l] for l in labels],
                 label_names=[str(names[u]) if names else str(u) for u in uniq], name=name)
    ds.lang = lang
    return ds


def _hf(path, config=None, split="train"):
    from datasets import load_dataset
    return load_dataset(path, config, split=split)


def _top_labels(labels, k):
    from collections import Counter
    return {l for l, _ in Counter(labels).most_common(k)}


def load_benchmark(name: str, sample_size: int | None = 2000, seed: int = 0,
                   max_chars: int = 3000) -> Dataset:
    """Labelled corpora of the benchmark suite (documents truncated to ``max_chars``).

    en: 20news, agnews (4 classes, short), bbc (5), dbpedia (14, short)
    de: gnad10 (9 news sections)   fr / es: mlsum-fr, mlsum-es (10 most frequent sections)
    """
    if name == "20news":
        from sklearn.datasets import fetch_20newsgroups
        b = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
        return _subsample(list(b.data), [int(t) for t in b.target], b.target_names,
                          name, "en", sample_size, seed, max_chars)
    if name == "agnews":
        d = _hf("fancyzhx/ag_news", split="test")
        return _subsample(d["text"], d["label"], d.features["label"].names, name, "en",
                          sample_size, seed, max_chars)
    if name == "bbc":
        from datasets import concatenate_datasets
        d = concatenate_datasets([_hf("SetFit/bbc-news", split=s) for s in ("train", "test")])
        return _subsample(d["text"], d["label_text"], None, name, "en", sample_size, seed,
                          max_chars)
    if name == "dbpedia":
        d = _hf("fancyzhx/dbpedia_14", split="test")
        return _subsample(d["content"], d["label"], d.features["label"].names, name, "en",
                          sample_size, seed, max_chars)
    if name == "gnad10":
        d = _hf("community-datasets/gnad10", split="train")
        return _subsample(d["text"], d["label"], d.features["label"].names, name, "de",
                          sample_size, seed, max_chars)
    if name in ("mlsum-fr", "mlsum-es"):
        lang = name[-2:]
        d = _hf("mteb/mlsum", lang, split="test")
        texts, topics = d["text"], d["topic"]
        top = _top_labels(topics, 10)
        idx = [i for i, t in enumerate(topics) if t in top]
        return _subsample([texts[i] for i in idx], [topics[i] for i in idx], None, name,
                          lang, sample_size, seed, max_chars)
    raise ValueError(f"unknown benchmark dataset {name!r}")


BENCHMARK_DATASETS = ("20news", "agnews", "bbc", "dbpedia", "gnad10", "mlsum-fr", "mlsum-es")
