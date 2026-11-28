# Changelog

## 0.5.0

First packaged release. Same results as 0.4.0 with default settings (identical partitions,
probabilities and keywords on the regression corpora).

- **Single mode.** `TopicModel` only does the stability hierarchy on the document graph. The
  fixed-number-of-topics mode (`nr_topics`), its micro-topic aggregation, the word-word and
  semantic edges, Adamic-Adar reweighting, the centrality quality filter, the agglomerative
  build and the consensus graph are removed, together with `todds.community` and the
  networkx views.
- **Renamed parameters**: `hier_k` -> `n_neighbors`, `smooth_lexical` -> `lexical_weight`,
  `hier_snn` -> `sharpen`, `hier_steps` -> `n_resolutions`, `hier_restarts` -> `n_restarts`.
  `membership=None` disables the filter (`membership_alpha=None` no longer does).
- **Dependencies**: `igraph` is required; `networkx`, `nltk`, `tiktoken` are no longer
  installed by default (extras `stem`, `large`); new extras `local`, `multilingual`, `eval`.
- **Fixes**: a corpus with an empty vocabulary (digits only) crashed the keyword
  extraction; an edgeless document graph produced a non-finite resolution grid.
- **Packaging**: sdist and wheel checked with twine and installed in a clean environment;
  GitHub workflows for tests and for publishing to PyPI; `docs/RELEASING.md`.
- **Repository**: results moved to `results/`, research notes to `docs/research-notes.md`,
  scripts written for 0.2-0.4 to `evaluation/legacy/` (not maintained), LLM judges to
  `evaluation/judge.py`.

## 0.4.0

Calibrated membership filter (logistic model fitted on 10,500 LLM verdicts), default
threshold 0.33; `doc_probability`; batched decision-model judge.

## 0.3.x

Stability hierarchy by Leiden-CPM filtration, three-view membership score, p-value filter,
shared-neighbour sharpening for short texts, corpus-proportional topic size, igraph backend,
bigram option, parameter grid search.
