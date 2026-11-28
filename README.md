# todds

Topic detection from **co-occurrence graphs** + **modern embeddings**.

Pipeline: preprocess → embed docs (OpenAI `text-embedding-3-large`, 512 dims) →
build a sparse doc/word co-occurrence graph → Leiden micro-topics → aggregation →
assignment on graph-smoothed embeddings → coherent, topic-specific keywords.

## Install

```bash
conda create -n todds python=3.11
conda activate todds
pip install -e ".[community,eval,dev]"   # community = igraph + leidenalg (+ fallbacks)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, lighter
python -m nltk.downloader wordnet omw-1.4 punkt punkt_tab stopwords
```

Set `OPENAI_API_KEY` in your environment to use the default OpenAI embeddings.

## Method (v0.3)

```mermaid
flowchart TD
    A["texts"] --> P["PREPROCESS<br/>clean, tokenize, df filter<br/>(opt. num:/ent: tokens, stemming)"]
    A --> E["EMBED docs (L2-normed X)<br/>memoized: each string encoded once"]
    P --> G["CO-OCCURRENCE GRAPH (scipy sparse)<br/>doc-word: bm25 | tfidf | odds<br/>word-word: sliding window, masked Gram, top-k<br/>+ semantic word edges (opt. Adamic-Adar)"]
    E --> G
    G --> C["LEIDEN on the joint graph<br/>(Louvain fallback) -> micro-topics"]
    C --> K1["micro-topic keywords"]
    K1 --> AG{"nr_topics?"}
    E --> AG
    AG -- "N: spectral clustering" --> M["macro-topics"]
    AG -- "None: Leiden on the kNN graph<br/>of micro-topics (scale-free)" --> M
    M --> AS["ASSIGN: keyword cosine init<br/>-> spherical k-means on GRAPH-SMOOTHED embeddings<br/>Z = (1-a)X + a P Z, P = kNN(semantic + lexical)"]
    G --> AS
    AS --> O["outliers (quantile) - small topics - relabel"]
    O --> KW["FINAL KEYWORDS<br/>specificity p(w|t) log p(w|t)/p(w)<br/>x greedy NPMI coherence on the graph's window counts<br/>+ cross-topic diversification"]
    KW --> R["TopicResult: topics, doc_topics, doc_scores,<br/>cograph (sparse), graph (networkx, lazy)"]
```

### What changed in 0.3 (and why)

| problem in 0.2 | fix in 0.3 |
|---|---|
| keywords = eigenvector centrality of the topic subgraph -> generic hub words ("don, just, think, like…"), NPMI < 0 | `keywords.py`: topic **specificity** (KL term on document frequencies) re-ranked greedily by **NPMI coherence** computed on the graph's own sliding-window counts |
| assignment = k-means on raw embeddings (the graph barely mattered: plain k-means gives the same ARI) | `assignment.py`: embeddings **propagated on a doc-doc kNN graph** mixing semantic and lexical (BM25 two-hop) similarity before centroid refinement |
| auto aggregation thresholded raw cosine (`agg_threshold=0.7`): depends on the embedding model's similarity scale | Leiden on the kNN graph of micro-topics (`agg_k`, `agg_resolution`): scale-free |
| everything in networkx (subgraph centralities, per-edge loops), full B^T B in memory: slow, OOM on 18k docs | scipy-sparse core (`CoGraph`): vectorized co-occurrence / top-k / Adamic-Adar / semantic edges, blocked masked Gram, sparse eigenvector centrality; networkx only built lazily (`result.graph`) |
| python-louvain's `resolution` is the inverse of the usual gamma | one convention everywhere (higher = more communities); Leiden by default |

Defaults now encode the winning recipe (`vectorizer="bm25"`, `assign="centroid"`,
`outlier_mode="quantile"`, `agg_mode="hybrid"`, `semantic_edges=True`, `stemmer="none"`).
`aa_reweight` is **off** by default: with Leiden it no longer helps (ARI 0.370 with
vs 0.385 without). The `centrality`, `agg_umap` and `reextract_keywords` parameters
are gone (keywords always come from the final assignment).

## Results (v0.3)

20 newsgroups, 2000 docs, **3 seeds** (0, 1, 2), both models on the same local
`all-MiniLM-L6-v2` embeddings, coherence measured on the same raw-token reference
corpus (gensim-exact NPMI, window 10). Means over seeds:

| model | n_topics | outliers | NPMI | UMass | diversity | ARI | NMI | silhouette | runtime |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **todds 0.3 (auto)** | 11.7 | 0.05 | **0.201** | **-1.70** | **1.000** | **0.337** | **0.533** | **0.071** | ~2.6 s* |
| BERTopic (auto) | 12.0 | 0.19 | 0.074 | -4.23 | 0.975 | 0.179 | 0.467 | 0.049 | 4–6 s |
| **todds 0.3 (`nr_topics=20`)** | 20 | 0.05 | **0.160** | **-2.00** | **1.000** | **0.385** | **0.561** | 0.067 | **2.6 s** |
| BERTopic (`nr_topics=20`) | 19 | 0.28 | -0.005 | -5.26 | 0.961 | 0.197 | 0.478 | 0.076 | 4.0 s |
| todds 0.2 (old recipe, 20 topics) | 20 | 0.05 | -0.176 | -2.75 | 1.000 | 0.333 | 0.512 | 0.064 | 27–42 s |

\* excluding the one-off embedding of the vocabulary for semantic edges (~4.5 s with
MiniLM on 2 CPU cores). BERTopic's slightly higher silhouette at 20 topics comes with
28 % of the documents thrown into outliers.

Scaling (full 20 newsgroups, 18 331 docs, 2 CPU cores / 3.8 GB RAM, algorithm only):
**v0.3 runs in 35 s** (graph 13 s, Leiden 9 s, assignment 9 s); **v0.2 is killed by the
OOM killer** while building the graph.

Example keywords (seed 0, 20 topics): `card, video, monitor, mhz, cards, drivers,
motherboard…` / `atheist, atheists, religion, atheism, existence, god, evolution…`
(v0.2 on the same corpus: `don, just, think, like, people, know, time…`).

## Multi-dataset, multilingual benchmark (v0.3.7)

`python -m evaluation.benchmark --judge 150` (resumable, `--summarize` for the tables):
7 labelled corpora in 4 languages (20news, AG News, BBC, DBpedia-14, 10kGNAD/de,
MLSUM-fr, MLSUM-es), 2 000 docs x 3 seeds, same OpenAI embeddings for every model,
150 random inliers per run rated by an LLM judge. Means over all runs:

| model | topics | outliers | LLM precision | pure docs / corpus | NPMI | diversity | homogeneity | ARI | NMI | runtime |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **todds** (default: hierarchical + adaptive filter) | 37.8 | 0.199 | 0.743 | 0.599 | **0.202** | **1.000** | 0.778 | 0.242 | 0.512 | **1.0 s** |
| todds-nofilter (`membership_alpha=None`) | 41.0 | **0.063** | 0.691 | **0.648** | 0.185 | 1.000 | 0.733 | **0.311** | **0.532** | 0.9 s |
| todds@cov (nofilter thresholded to BERTopic's coverage) | 41.0 | 0.212 | **0.785** | 0.620 | 0.185 | 1.000 | **0.784** | 0.237 | 0.506 | – |
| BERTopic (defaults) | 39.0 | 0.212 | 0.745 | 0.590 | 0.143 | 0.886 | 0.752 | 0.222 | 0.496 | 3.0 s warm |
| todds-K (flat, K = gold classes) | 10.3 | 0.050 | 0.549 | 0.521 | 0.190 | 1.000 | 0.632 | 0.514 | 0.607 | 18.4 s |
| BERTopic + k-means (K) | 10.3 | 0 | 0.528 | 0.528 | 0.107 | 0.823 | 0.603 | 0.504 | 0.609 | 3.8 s |
| LDA (K) | 10.3 | 0 | 0.378 | 0.378 | 0.044 | 0.822 | 0.363 | 0.292 | 0.366 | 4.1 s |

Honest reading: todds has the best NPMI on 7/7 corpora, a diversity of 1, wins ARI on 7/7
without filter and is 3x faster. In judged precision the default todds **ties** BERTopic
(0.743 vs 0.745, with slightly fewer outliers): ahead on 20news, BBC, MLSUM-fr; behind on
AG News, 10kGNAD, and by less than 0.01 on DBpedia and MLSUM-es. The seven-corpus mean
moves by about +-0.02 when the judged sample changes, for both systems.
**Correction (v0.3.6):** earlier versions of this table gave BERTopic 0.729: its default
`language="english"` deletes non-ASCII letters before keyword extraction ("cinéma" ->
"cinma"), which penalized it on the German, French and Spanish corpora; the benchmark now
uses `language="multilingual"` there. Per-corpus tables: `results_benchmark_summary.csv`.

### Calibrated membership filter (v0.4.0, default)

`membership="calibrated"`: a document is kept when a logistic model of the judged membership
gives it `P(belongs) >= membership_threshold` (0.33, the lower edge of the F1 plateau). The model (`todds.membership`, nine
features: keyword BM25 mass, closeness to the central documents, PageRank share, neighbour
agreement, persistence, and three topic-level averages) was fitted on 10,500 verdicts of
Liquid D1.2-Ultra over the seven corpora (`results_membership_features.csv`); the probability
is returned as `TopicResult.doc_probability`. `membership="pvalue"` restores the v0.3 test,
`membership=None` keeps everything.

Evaluation with **leave-one-corpus-out coefficients** (each corpus filtered by a model
fitted on the six others), fresh keywords, 500 fresh verdicts per run, protocol `kw5`,
7 corpora x 3 seeds (`results_calibrated_filter.jsonl`):

| model | outliers | LLM precision |
|---|---:|---:|
| BERTopic | 0.21 | 0.734 |
| todds, p-value filter (v0.3) | 0.20 | 0.748 |
| **todds calibrated, at BERTopic's coverage** | 0.21 | **0.769** |
| BERTopic thinned by HDBSCAN probability to the coverage below | 0.32 | 0.763 |
| **todds calibrated, P >= 0.5** | 0.32 | **0.806** |

Paired with BERTopic at equal coverage: +0.034 (s.e.m. 0.013, 6 corpora of 7, bootstrap over
corpora [0.010, 0.060]) and +0.044 ([0.010, 0.082]) at the 0.5 threshold. Against the v0.3
filter at equal coverage: +0.021 ([-0.006, 0.044]). The threshold adapts to the corpus (9 %
to 47 % of outliers). Caveats: the mean probability of the kept documents overestimates the
judged precision by about 0.05 (0.86 against 0.81); same judge for fitting and testing; the
shipped coefficients are fitted on all seven corpora, so only the leave-one-out figures above
(or new corpora) are valid evidence.

**Coverage / precision frontier.** Offline, on the 10,500 verdicts with leave-one-out
probabilities (`results_pareto_offline.csv`), the F1 of "kept and judged right" peaks at a
threshold of 0.40 and moves by less than 0.006 between 0.33 and 0.55; below 0.2 the judge
accepts 13 % of the documents, between 0.33 and 0.5, 45 %. Fresh verdicts (2 seeds, 300 per
run, batched judge: `judge_run(..., batch=8)` puts eight candidates of a topic in one
request; 94 % agreement with one request per document), `results_pareto.jsonl`:

| | outliers | LLM precision |
|---|---:|---:|
| todds, P >= 0.20 | 0.17 | 0.755 |
| BERTopic | 0.22 | 0.767 |
| **todds, P >= 0.33 (default)** | 0.24 | **0.796** |
| todds, P >= 0.65 | 0.41 | 0.842 |
| BERTopic thinned by HDBSCAN probability | 0.45 | 0.816 |
| todds, P >= 0.80 | 0.52 | 0.875 |
| BERTopic thinned by HDBSCAN probability | 0.60 | 0.833 |

The todds frontier lies above BERTopic's and the gap widens with pruning; at BERTopic's own
coverage it is small (about +0.02 by interpolation; +0.034 with one request per document and
3 seeds, see above). BERTopic keeps the lead on GNAD10 and the two MLSUM corpora at its
default setting.

### Second judge and judging protocol (v0.3.9)

Judge: Liquid D1.2-Ultra (OpenRouter `/alpha/decisions`, `liquid/d1.2-ultra`), 7 corpora x
3 seeds, 150 verdicts per run and protocol (`results_judge_d12.jsonl`). Protocols
(`judge_run(..., protocol=)`): `kw3` keywords + 3 central documents (historical), `docs5`
five central documents without keywords, `kw5` five central documents + keywords.

| model | topics | outliers | kw3 | docs5 | kw5 |
|---|---:|---:|---:|---:|---:|
| **todds** | 37 | 0.20 | **0.737** | **0.645** | **0.755** |
| todds-nofilter | 41 | 0.06 | 0.649 | 0.592 | 0.676 |
| BERTopic | 39 | 0.21 | 0.714 | 0.625 | 0.737 |

todds - BERTopic, paired: +0.023, +0.020, +0.018 (s.e.m. 0.015-0.017): same sign under the
three protocols, none significant alone. Removing the keywords lowers the precision of every
model (five documents describe a narrower topic than the keywords do). On the same documents
(11 runs, `results_judge_haiku_vs_d12.jsonl`) D1.2-Ultra is stricter than Haiku 5.5 (0.698
against 0.752) and agrees with it on 87 % of the verdicts.

With 500 verdicts per run under `kw5` (`results_judge_d12_500.jsonl`): todds 0.748, BERTopic
0.734, paired difference +0.014 (s.e.m. 0.018, 10 wins of 21; bootstrap over corpora
[-0.03, +0.06]). The uncertainty is between corpora, not between verdicts: todds leads on
20 Newsgroups, BBC and DBpedia (+0.08 each), BERTopic on AG News and MLSUM-fr (-0.06) and
GNAD10 (-0.03); MLSUM-es is a tie.

### Judged precision against granularity (v0.3.9)

7 corpora x 2 seeds, 150 verdicts per run (`results_granularity.jsonl`). todds is moved with
`min_topic_size` / `hier_k`, BERTopic with `min_topic_size`.

| model | topics | outliers | LLM precision | NPMI |
|---|---:|---:|---:|---:|
| BERTopic `min_topic_size=40` | 5 | 0.03 | 0.402 | 0.118 |
| BERTopic `min_topic_size=20` | 11 | 0.08 | 0.520 | 0.124 |
| todds `min_topic_size=20` | 25 | 0.22 | 0.718 | 0.256 |
| todds `hier_k=40` | 31 | 0.21 | 0.720 | 0.255 |
| **todds default** | 37 | 0.20 | 0.758 | 0.250 |
| **BERTopic default** | 40 | 0.22 | 0.754 | 0.145 |
| todds `hier_k=20` | 49 | 0.19 | 0.724 | 0.242 |
| todds `min_topic_size=5` | 57 | 0.19 | 0.754 | 0.221 |
| BERTopic `min_topic_size=5` | 83 | 0.22 | 0.788 | 0.141 |
| todds `min_topic_size=5, hier_k=15` | 94 | 0.15 | 0.755 | 0.203 |

todds' precision is flat in granularity (0.72-0.76 from 25 to 94 topics): finer topics are
not a lever for it. BERTopic's is not: it gains with micro-topics (0.79 at 83 topics) and
collapses when asked for coarser ones (on the news corpora it falls to 2-3 topics).

### What did not move judged precision (v0.3.9)

A night of attempts on the 7 corpora x 3 seeds, each judged with 150 (or 400) LLM verdicts
per run (`results_precision_attempts.jsonl`, `results_precision_attempts_400.jsonl`);
paired differences against the default, standard error about 0.012 (0.006 with 400).

| attempt | judged precision | verdict |
|---|---:|---|
| default (v0.3.8) | 0.746 | |
| bigrams merged into the vocabulary (`bigrams=0.3`) | -0.011 | noise; keywords read better |
| centred embeddings before the kNN graph | -0.019 | more topics, higher homogeneity, not better |
| both | -0.036 | worse |
| coverage-aware keyword selection | +0.012 (150), +0.002 (400) | noise once measured properly |

Judge-free proxies only (homogeneity, ARI, NPMI): Dirichlet-smoothed keyword specificity
(no change at all), reliability-shrunk IDF for rare words (slightly worse), CSLS hubness
correction and squared edge weights (neutral to worse). Extra membership signals tested on
the 3,150 stored verdicts (filter AUC 0.848): margin to the second-best centroid, lexical
centroid and its margin, similarity to the three exemplar documents, local density,
out-of-fold classifier probability (confident learning) - none raises the AUC (0.807-0.847
once combined). Homogeneity is not a proxy for judged precision.

`bigrams` (off by default) is kept as an option because the keywords are nicer
("red sox, world series, pedro martinez"; "donald trump, maison blanche, etats unis").

### Parameter grid search (v0.3.8)

One factor at a time around the defaults, 7 corpora x 2 seeds, judge-free proxies first
(`results_gridsearch.jsonl`), then 150 LLM verdicts per run on the short list (7 x 3 seeds,
`results_gridsearch_judged.jsonl`).

| setting | NPMI | LLM precision | note |
|---|---:|---:|---|
| v0.3.7 defaults (`min_df=5, window_size=40, kw_candidates=50`) | 0.202 | 0.744 | |
| `min_df=3` | 0.226 | 0.750 | |
| `window_size=20, kw_candidates=100` | 0.226 | 0.740 | same partition |
| **all three (v0.3.8 defaults)** | **0.248** | 0.746 | topics, outliers, ARI unchanged |

- **Flat (within seed noise)**: `bm25_k1` 1.0-2.0, `bm25_b` 0.5-1.0, `max_df` 0.15-0.5,
  `smooth_lexical` 0-0.5, `kw_coherence` 2-3. `min_df=10` hurts (NPMI 0.152).
- `hier_k` is a granularity knob, not a quality one: 20 -> 52 topics / ARI 0.235,
  40 -> 35 topics / ARI 0.347, homogeneity moving the other way.
- **Caveats**: judged precision does not move (differences <= 0.006, s.e.m. 0.012), so the
  gain is in keyword coherence only; part of it is metric-side (a 20-token window is closer
  to the window of the NPMI evaluation, and rarer words score higher NPMI); on the full
  20 Newsgroups corpus (18k documents, not used for tuning) the effect vanishes
  (NPMI 0.262 -> 0.265), i.e. `min_df=5` was mostly too strict for 2,000-document corpora.

### Membership score and filter (v0.3.7)

- **Three views** instead of two: embedding (cosine to centroid), word graph (PPR share)
  and now the **document graph** (share of a document's neighbours in its topic). AUC
  against the judge: 0.825 -> 0.846 on 3 150 verdicts, 0.848 on the independent verdicts
  of the final runs. Topological persistence (+0.00) and the cosine to the embedded
  keyword list (+0.005, needs an API call) were not kept.
- **One precision / coverage curve.** Quantiles of the score, per-topic or pooled
  significance tests, majority votes of the views: averaged over corpora they all give the
  same judged precision at the same coverage (0.76 / 0.77 / 0.79 / 0.80 when 10 / 14 / 17 /
  20 % of the assigned documents are dropped); dropping whole weak topics is worse (0.73 at
  15 %). So the level of the filter is a coverage choice, and only a better score moves
  the curve (+0.01 precision at equal coverage with the third view).
- **Default filter**: pooled outsider test on the three views, `membership_alpha=0.007`
  (a document must be attached to its topic more strongly than 99.3 % of all
  (document, other topic) pairs): drops 7 points of coverage on clean corpora (BBC,
  DBpedia) and about 20 on fuzzy ones (20news, 10kGNAD). Smaller alpha = stricter;
  `quality_metric="membership", quality_quantile=q` gives a fixed share instead.
- The earlier "0.78 at BERTopic's coverage vs 0.75 with the filter" was not a defect of
  the filter: 0.78 is an estimate on the verdicts of the unfiltered run, 0.75 a fresh
  judgement; a paired re-judgement shows no presentation effect (0.765 vs 0.771).

### Keywords (v0.3.6)

Tokenizer now keeps every unicode letter ("œuvres" was "uvres") and drops contraction
stems ("don", "doesn"). `kw_dedup=True` skips inflected variants in the displayed keywords
("christian, christians, christianity" -> "christian"): lists read better, but variants
co-occur strongly, so NPMI drops (0.190 -> 0.177) and judged precision did not improve
(0.746 -> 0.745); off by default.

### Short documents (v0.3.4): shared-neighbour sharpening

`hier_snn="auto"` (default) multiplies each edge of the document kNN graph by the Jaccard
overlap of the two neighbour lists when the median document has fewer than 50 distinct
vocabulary words. Short texts have compressed similarities, so without it the filtration
sheds almost nobody and topics are too broad. Judged precision with filter: 20news
0.800 -> 0.829, AG News 0.762 -> 0.809, DBpedia 0.836 -> 0.847 (0.767 -> 0.840 without
filter; runs made at the time, see the correction above about run-to-run noise), with finer topics (DBpedia 25 -> 40) hence lower ARI (0.68 -> 0.57) and NPMI
(0.248 -> 0.227) there. On the four long-document corpora it gave no consistent gain
(+0.05, +0.01, -0.02, -0.03) and is not applied; the 50-word threshold was chosen after
seeing these results. Rejected for short texts: PageRank walking through doc-doc edges
(membership AUC 0.827 -> 0.826 and lower), `hier_k=15` (no gain), mutual-kNN graph
(similar to Jaccard on DBpedia, weaker on AG News).

### Larger corpora (v0.3.5): corpus-proportional topic size

`min_topic_size=None` (default) now means `max(10, n_docs / 200)`: a topic is at least 0.5 %
of the corpus (10 documents up to 2 000, so the benchmark above is unchanged). Leiden
restarts apply to all clusters again. Full 20 newsgroups (18 129 docs, 20 classes, real
embeddings, 2 cores, 300 judged docs per run, +-0.05):

| | time | topics | outliers | LLM precision | NPMI | ARI | NMI | homogeneity |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| **todds (default, v0.3.7 filter)** | **14.1 s** | 41 | 0.208 | 0.780 | **0.262** | 0.282 | 0.583 | 0.767 |
| todds-nofilter | 14.1 s | 52 | **0.049** | 0.697 | 0.255 | **0.440** | **0.603** | 0.706 |
| todds, `min_topic_size=10` (before) | 18.4 s | 384 | 0.201 | 0.790 | 0.102 | 0.076 | 0.498 | 0.826 |
| BERTopic (default, min size 10) | 24.7 s | 250 | 0.352 | **0.847** | 0.126 | 0.079 | 0.486 | **0.835** |
| BERTopic, min size 90 | 24.4 s | 17 | 0.099 | 0.667 | 0.164 | 0.273 | 0.596 | 0.569 |

41 readable topics, twice the keyword coherence, faster, 21 % of outliers against 35 %;
judged somewhat less precise than BERTopic's 250 fine topics (0.78 vs 0.85, +-0.05) and more
precise than BERTopic at the same minimum size (0.67). With the v0.3.5 filter todds reached
0.83 by discarding 32 % of the corpus: same curve, other coverage. Seed stability (pairwise
ARI over 3 seeds, no filter): 0.93 with the default, 0.87 if restarts are limited to
clusters <= 3 000 docs, 0.79 with one Leiden run per level, 0.70 with `min_topic_size=10`.
One corpus, one run per system: to be confirmed elsewhere.

### Speed (v0.3.3)

2 CPU cores, embeddings excluded:

| | 2 000 docs | full 20news, 18 129 docs (real embeddings) |
|:--|--:|--:|
| todds 0.3.2 | 11 s | ~3.5 min |
| **todds 0.3.3** | **1.0 s** | **16.0 s** |
| BERTopic (warm) | 3.0 s | 24.9 s |

Same quality as 0.3.2 on the judged benchmark (precision 0.745 vs 0.742, outliers 0.194
vs 0.194, ARI 0.250 vs 0.249, NPMI 0.193 vs 0.200). What made the difference:
igraph's native Leiden instead of leidenalg (same CPM quality within 0.3 %, 13x faster on
the filtration); window co-occurrence counts computed on demand for the ~50 candidate
keywords of each topic instead of a V x V matrix; 12 PageRank iterations instead of 40
(same AUC vs the judge, rank correlation 0.9997), float32, threaded; threaded kNN blocks;
cheaper tokenization; resolution grid 45 instead of 60 (30 was faster still but lowered
NPMI by 0.01). Seed stability at 2 000 docs (pairwise ARI over 5 seeds): 0.95 / 0.81 /
0.97 on 20news / MLSUM-es / BBC.

### What else was tried for stability and speed

- Rejected: edge-level consensus over 5 full runs (0.79 on 20news, x6 cost); other
  selection rules (`persistence`, `leaf`: less stable); look-ahead on the resolution grid
  (identical trees, 20 % slower: documents fall out at almost every level).
- Hierarchical mode now builds only the bipartite doc-word graph (PPR membership AUC 0.835
  vs 0.831 with word-word edges) and skips semantic word edges (no effect, ~60 % of runtime).
- `knn_graph(method="ann")` (pynndescent, 99.5 % edge recall; automatic above 30 000 docs).
- `result.hierarchy()`: the condensed topic tree as a table (parents = broader themes,
  children = sub-topics); `result.reassign_outliers()`: nearest-centroid reassignment.
- Multilingual stop words (`pip install todds[multilingual]`), `homogeneity` metric,
  deterministic `HashEmbedding`, per-text embedding cache in the harness.

A first LaTeX draft of the method and results is in `paper/todds.tex` (+ PDF).

## Hierarchical topics by stability (default when `nr_topics=None`)

Each branch of the topic tree chooses its own level of detail, as in HDBSCAN, but on the
todds document graph (`hierarchy.py`):

1. **Filtration.** Doc kNN graph (k=30, semantic + lexical similarity). Leiden with the
   **Constant Potts Model** is run with a resolution gamma rising on a geometric grid,
   recursively *inside* every live cluster (nested by construction). CPM keeps a
   community only while its internal density exceeds gamma: no global null model, so
   gamma acts as a density level and weakly attached documents fall out, exactly like
   noise in HDBSCAN. The gamma range is read from the graph (half the global edge
   density -> largest edge weight): scale-free w.r.t. the embedding model.
   (Modularity/RB was tried first: it splits clusters into big blocks without shedding
   documents, so excess of mass then favours huge mixed clusters: 9 topics, ARI 0.14.)
2. **Condensed tree.** A cluster dies when it splits into >= 2 parts of at least
   `min_topic_size` docs; smaller parts are documents falling out.
3. **Stability** S(C) = sum over x of (lambda_out(x) - lambda_birth(C)), lambda = log gamma;
   **selection** by excess of mass (root excluded); outliers = docs that fell out of an
   unselected ancestor. `result.doc_persistence` = GLOSH-like persistence of each
   document in its topic; `result.tree` = the condensed tree.

A bottom-up variant (`hier_build="agglomerative"`: one Leiden-CPM pass at high gamma,
then aggregate and lower gamma, like HDBSCAN's merge tree) was tested and rejected:
nothing merges for many high-gamma steps so the graph stays full-size (18 331 docs:
130 s vs 53 s), and merges are final, so early mistakes are never revised (ARI 0.39 vs
0.42 on 3 seeds, 847 topics at 18k docs). The divisive build stays the default.

No `nr_topics`, no resolution to tune. Results (20news, 2000 docs, 3 seeds, OpenAI 512):
**ARI 0.44** (todds flat forced to 20 topics: 0.43, BERTopic defaults: 0.30), 25-29 topics,
6-8 % outliers, NPMI 0.15 (measured with v0.3.0; see the Speed section for current timings).

**Share of documents that really belong to their topic** (LLM judge claude-haiku-5.5,
*every* document of every topic judged, ~3 × 3 400 verdicts, means over seeds 0-2):

| | topics | corpus covered | docs that belong | median topic | topics < 50 % | NPMI | ARI |
|:--|--:|--:|--:|--:|--:|--:|--:|
| BERTopic (defaults + English stop words) | 26.7 | 79 % | 69.7 % | 78 % | 11 % | 0.077 | 0.30 |
| todds hierarchical, no threshold | 26.7 | 93 % | 72.0 % | 73 % | 9 % | **0.147** | **0.44** |
| **todds hierarchical + membership threshold** (same coverage) | 26.7 | 79 % | **79.1 %** | **80 %** | **1 %** | **0.147** | 0.29* |

\* ARI counts the thresholded documents as one extra cluster; on the kept documents
ARI 0.55 vs 0.53, NMI 0.71 vs 0.71.

Per seed (same coverage): +4.5, +12.2, +11.3 points over BERTopic. Coverage / purity
trade-off with `quality_metric="membership"`: keep 90 % -> 73.6 %, 80 % -> 78.7 %,
70 % -> 82.3 %, 60 % -> 85.4 %. Against the judge, membership reaches AUC 0.80,
topological persistence 0.76 (0.81 combined).

## Document membership: which documents really belong to their topic?

The top documents of a topic are excellent, but the tail used to contain unrelated
documents. Every document now gets a **membership score** (`result.doc_scores`, in (0, 1],
0 = outlier); topics list their documents by decreasing membership and get a `quality`
column (mean membership).

**Score** (`membership.py`) = rank-average of two complementary signals:

- **topic PPR share** (`result.doc_ppr_share`): personalized PageRank on the joint
  doc/word graph, restarted on each topic's keywords; share of the document's PPR mass
  coming from its own topic. A graph signal that asks *"does the co-occurrence graph route
  this document to its topic's vocabulary rather than to another topic's?"*;
- **embedding confidence** (`result.doc_confidence`): cosine to the graph-smoothed centroid.

**Validation with LLM judges** (20news, 2000 docs, `text-embedding-3-large`@512, 20 topics;
judge = claude-haiku-5.5 via OpenRouter, topic shown as keywords + 3 representative docs;
a second judge, gemini-3.7-flash, agrees on 87 % of verdicts, Spearman 0.86 on scores).
Exploration on seeds 0-1 (1 178 docs, stratified over the confidence rank), then a
**held-out** check on seed 2 (600 iid random docs per setting):

| signal (held-out seed 2) | AUC, 20 topics | AUC, auto | judged precision kept, drop 30 % (20 topics) | drop 50 % |
|:--|--:|--:|--:|--:|
| no filter | – | – | 0.612 | 0.612 |
| **membership** (PPR share ⊕ confidence) | **0.830** | **0.837** | **0.782** | **0.852** |
| PPR share alone | 0.783 | 0.821 | 0.761 | 0.829 |
| embedding confidence alone | 0.763 | 0.720 | 0.726 | 0.799 |
| eigenvector centrality (v0.2 filter) | 0.531 | 0.536 | 0.635 | 0.628 |
| document length | 0.567 | 0.585 | 0.644 | 0.655 |

Findings:

- **Global eigenvector centrality does not predict membership** (AUC ≈ 0.53, on par with
  document length). It measures how central a document is *in the corpus*, not whether it
  belongs to *its* topic; the earlier correlation was largely a richness/length effect.
  PPR seeded on the topic is its topic-conditional counterpart and is the best single signal.
- Graph and embedding errors are complementary: the parameter-free rank-average beats a
  logistic regression trained on 7 signals (AUC 0.77-0.79 cross-seed).
- **Use one global threshold**, not per-topic quantiles (precision kept at 50 %: 0.82 vs
  0.79 on seeds 0-1): catch-all topics forced by `nr_topics` ("permission, entirety,
  receive, guidelines…", 17 % judged relevant) are thinned as a whole. Topic `quality`
  predicts judged topic precision (Spearman 0.57-0.82).
- Gold 20news labels are a poor proxy here (they agree with the judge on only 71 %):
  the LLM judge is the reference.

Usage: `TopicModel(quality_metric="membership", quality_quantile=0.3)` sends the 30 %
lowest-membership inliers to outliers (graph centralities such as `"eigenvector"` remain
available for comparison). Reproduce with `python -m evaluation.membership_eval`
(~$0.05 for 600 judged docs).

### Purity vs BERTopic (LLM-free metric)

`todds.membership.graph_purity` scores **any** partition without an LLM: on a shared,
partition-independent co-occurrence graph, each topic's keywords are re-extracted with
the same neutral extractor, and a document is *pure* when the topic-keyword PPR routes it
to its own topic. Embedding-based rules were rejected: "nearest centroid = assigned topic"
holds for 95 % of todds documents by construction (centroid assignment), so it cannot
discriminate. The harness now reports `purity` (inliers) and `pure_docs` (pure / all docs).

20news, 2000 docs, `text-embedding-3-large`@512, means over seeds 0-2. `-thr` = todds
thresholded on its membership score to exactly BERTopic's coverage. The LLM columns are a
**validation only** (claude-haiku-5.5, 250 random inliers per model and seed, 4 500 verdicts):

| model | topics | outliers | **purity** | **pure docs / corpus** | LLM precision | LLM-pure docs / corpus | NPMI | ARI | NMI | NMI inliers |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| todds auto | 11.7 | 0.05 | 0.620 | **0.589** | 0.557 | **0.529** | **0.181** | **0.377** | **0.588** | 0.599 |
| todds auto `-thr` | 11.7 | 0.21 | **0.722** | 0.570 | **0.633** | 0.500 | 0.181 | 0.293 | 0.543 | **0.654** |
| BERTopic auto | 10.7 | 0.21 | 0.565 | 0.446 | 0.512 | 0.404 | -0.040 | 0.199 | 0.477 | 0.595 |
| todds 20 | 20 | 0.05 | 0.567 | **0.539** | 0.597 | **0.567** | **0.158** | **0.425** | **0.612** | 0.640 |
| todds 20 `-thr` | 20 | 0.25 | **0.691** | 0.519 | **0.705** | 0.531 | 0.158 | 0.248 | 0.554 | **0.700** |
| BERTopic 20 | 19 | 0.25 | 0.491 | 0.369 | 0.611 | 0.459 | 0.017 | 0.235 | 0.519 | 0.666 |

- At **equal coverage**, todds is purer than BERTopic on both the endogenous metric
  (+0.16 / +0.20) and the LLM judge (+0.12 auto, +0.09 at 20 topics; positive on every seed).
- Without threshold, todds keeps 95 % of the corpus and still yields more pure documents
  overall (LLM: 0.53 vs 0.40 of the corpus in auto mode, 0.57 vs 0.46 at 20 topics); its
  inlier precision is above BERTopic's in auto mode (0.56 vs 0.51) and on par at 20 topics
  (0.60 vs 0.61, BERTopic discarding 25 % of the corpus).
- Caveat: the graph metric tracks the judge only moderately across runs (Spearman 0.48
  on inlier purity, 0.71 on pure docs / corpus) and slightly favours todds (its reference
  graph is the lexical graph todds smooths on): it ranks todds-20 above BERTopic-20 at
  their native coverages, which the judge calls a tie. Use it to compare at equal
  coverage, or report `pure_docs`.

## Usage

```python
from todds import TopicModel, get_topics

model = TopicModel()                           # nr_topics=None: hierarchical, stability-selected
result = model.fit(texts)                      # texts: list[str]
print(result.topics)                           # topic, n_docs, keywords, docs (best first)
print(result.doc_topics)                       # topic id per doc, -1 = outlier
print(result.doc_scores)                       # membership score per doc (0 = outlier)
result.cograph                                 # sparse graph blocks; result.graph = networkx

# one-liner (compat API)
topics = get_topics(texts, lang="en", nr_topics=20)
```

Key parameters of `TopicModel` (dataclass, keyword-only):

| param | default | meaning |
|---|---|---|
| `embedding` | `openai:text-embedding-3-large:512` | `openai:model:dims`, `st:model`, `hash:dims`, or any object with `.encode` |
| `vectorizer` | `bm25` | graph weighting: `bm25` / `tfidf` / `odds` (log-odds) |
| `window_size`, `k` | 20, 3 | co-occurrence window; top-k word neighbours per word |
| `semantic_edges` | True | add top-`sem_k` embedding word-word edges (`sem_min_sim`, `sem_weight`) |
| `aa_reweight` | False | Adamic-Adar anti-hub reweighting (`aa_gamma`, `aa_community_only`) |
| `nr_topics` | None | None = hierarchical stability selection; N = flat mode with spectral aggregation to N topics |
| `clustering` | `hierarchical` | with `nr_topics=None`: `hierarchical` (stability, `hier_k`, `hier_steps`, `hier_selection`) or `flat` (Leiden micro-topics + kNN aggregation, `agg_k`, `agg_resolution`) |
| `algorithm`, `resolution` | Leiden, 2.0 | flat mode: micro-topic detection (higher = more micro-topics) |
| `agg_mode` | `hybrid` | micro-topic similarity: `keywords` / `centroid` / `hybrid` |
| `assign` | `centroid` | `centroid` (refined spherical k-means) or `keywords` (cosine to keyword embeddings) |
| `smooth_alpha`, `smooth_k`, `smooth_lexical` | 0.8, 20, 0.5 | graph propagation of doc embeddings before assignment (0 = off) |
| `outlier_mode` | `quantile` | `quantile` (`outlier_quantile`) or `fixed` (`outlier_max_sim`) |
| `membership_alpha` | 0.007 | hierarchical mode: adaptive quality filter (pooled outsider test on three views; None = off) |
| `hier_restarts` | 5 | Leiden restarts per level of the filtration (stability vs speed; `hier_restart_max_size` limits them to small clusters) |
| `quality_metric`, `quality_quantile` | None, 0 | precision filter: `"membership"` drops the lowest-membership inliers (global threshold); graph centralities kept for comparison |
| `kw_candidates`, `kw_coherence` | 100, 2.0 | keyword candidate pool, weight of the NPMI coherence term |
| `min_topic_size` | None | smaller topics become outliers; None = max(10, n_docs / 200) |

## Earlier findings (v0.2, OpenAI `text-embedding-3-large` @ 512)

The sections below document the 0.2 ablations. The conclusions on graph weighting,
window size, stemming and the confidence / centrality quality filters still hold;
keyword-coherence numbers predate the 0.3 keyword extractor.

**Winning recipe vs BERTopic** (20 newsgroups, see `results_ablation_vector.csv`):
`vectorizer="bm25"`, `nr_topics=20`, `min_topic_size=5`, `assign="centroid"`,
`outlier_mode="quantile"`, `outlier_quantile=0.05`, `stemmer="none"`,
`agg_mode="hybrid"` (merge micro-topics on mean of keyword-sim + doc-centroid-sim),
`semantic_edges=True` (add top-k embedding-similarity word-word edges to the graph,
`sem_k=5, sem_min_sim=0.6, sem_weight=0.3`),
`aa_reweight=True, aa_gamma=0.3, aa_community_only=True` (soft Adamic-Adar anti-hub
penalty used only for community detection, keywords keep original weights).
This lifts ARI to ~0.43, NMI ~0.62, silhouette ~0.08 (vs 0.16 / 0.44 / 0.04 for BERTopic).

**[Superseded in 0.3, see "Document membership": against an LLM judge on 1 800 docs,
eigenvector centrality only reaches AUC 0.53; use `quality_metric="membership"`.]**
**Filtering bad assignments without an LLM**: the doc's **eigenvector centrality in the
co-occurrence graph** correlates best with the LLM (jev) quality score
(Spearman 0.49, p<0.001; ahead of degree/harmonic/closeness/pagerank ~0.47 and of the
embedding confidence 0.31; a linear combo adds nothing). `quality_metric="eigenvector",
quality_quantile=0.3` drops the 30% least-central inliers into outliers and raises
inlier ARI 0.47 -> 0.55, inlier NMI 0.65 -> 0.71, NPMI 0.15 -> 0.16
(`evaluation/centrality_analysis.py`, `evaluation/quality_filter_ablation.py`,
`results_ablation_qfilter.csv`).

**Assignment quality is predictable from confidence** (`evaluation/quality_analysis.py`,
`evaluation/llm_judge.py`, `results_quality*.csv/png`, `results_llm_judge.csv`):
ARI/NMI rise monotonically with the assignment-confidence quantile (ARI 0.41 -> 0.90 for
the top 5% most confident docs), Spearman(confidence, LLM-judge score) = +0.45 (p<0.001),
and high-confidence topics are much purer (0.60-0.67 vs 0.33-0.41). So low-confidence
assignments ARE the bad ones: threshold on confidence (quantile mode), don't just minimize
outliers. LLM judge (aiquery/ask_jev on OpenRouter) costs ~$0.002 for ~180 samples.

**Adamic-Adar graph reweighting** (`aa_reweight`, `aa_mode`, `aa_gamma`,
`aa_include_docs`, `aa_community_only`, vectorized in `graph.py`): penalizes word-word
edges mediated by hub neighbours (AA = sum 1/log(deg) over common neighbours, idea from
`F:\research\adamicadar_graph`). Hard AA (gamma=1, applied everywhere) collapses NPMI
(0.18 -> 0.004); the **soft variant gamma=0.3 used only for community detection**
(`aa_community_only=True`) is the sweet spot: ARI 0.383 -> 0.428, NMI 0.573 -> 0.615,
NPMI preserved (0.157 -> 0.147). See `results_ablation_vector.csv`.

**Experimental features (off by default)** — `numbers=True` canonicalizes figures
("15 000" / "15k" / "15 mille" -> `num:15000` + bucket `num~:1.5e+04`, which links close
values) and `entities=True` tags case-detected proper nouns / acronyms as `ent:` tokens;
`special_boost` multiplies their graph weight. Ablation (`evaluation/feature_ablation.py`,
`results_ablation_20news.csv`): entities alone are neutral-to-slightly-positive
(NPMI 0.185 vs 0.171 at boost 2), but number tokens act as hubs in the co-occurrence
graph and *lower* NPMI (0.171 -> 0.088) — modern embeddings already read figures
semantically, so the canonicalization adds nothing on the assignment side. Kept as
opt-in for corpora where figures carry the topic signal.

## Evaluation harness

Compare **todds (+ odds / tfidf variants) vs BERTopic** (all on the same OpenAI 512-d
embeddings) on 20 newsgroups:

```bash
python -m evaluation.run_evaluation --dataset 20news --sample-size 2000 --out results.csv
# local embeddings, same forced number of topics for todds and BERTopic:
python -m evaluation.run_evaluation --embedding st:all-MiniLM-L6-v2 --nr-topics 20 --min-topic-size 5
```

Metrics: NPMI / UMass coherence, diversity@10, #topics, outlier ratio,
ARI / NMI vs gold labels, silhouette, runtime, embedding tokens used.
Document embeddings are computed **once** and shared by all models (single API call).

Coherence metrics are implemented locally (no gensim dependency) and **validated exact
against gensim `CoherenceModel`** (diff <= 2e-16 on controlled + random corpora, incl.
duplicate tokens and empty docs): NPMI uses gensim's `c_npmi` sliding-window convention
(`window=10` by default, `window=None` for whole-document boolean / classic Bouma 2009),
UMass uses gensim's `log_conditional_probability` (epsilon smoothing, denominator =
earlier word of the pair). This makes our numbers directly comparable to BERTopic's,
which reports gensim coherence.

Latest run on 20 newsgroups (1000 docs, OpenAI `text-embedding-3-large` @ 512 dims,
`--nr-topics 20 --min-topic-size 5`, see `results_20news_1000_final.csv`):

| model               |   n_topics |   outlier_ratio |   npmi |   umass |   ari |   nmi |   nmi_inliers |   silhouette |   diversity |   runtime_s |
|:--------------------|-----------:|----------------:|-------:|--------:|------:|------:|--------------:|-------------:|----------:|------------:|
| todds-odds          |         19 |           0.069 |  0.187 |  -1.829 | 0.202 | 0.423 |         0.442 |        0.023 |       1     |         9.8 |
| todds-tfidf         |         18 |           0.071 |  0.091 |  -1.764 | 0.161 | 0.385 |         0.409 |        0.020 |       1     |        13.3 |
| todds-bm25          |         20 |           0.060 |  0.164 |  -1.763 | 0.303 | 0.496 |         0.524 |        0.049 |       1     |        16.1 |
| **todds-bm25-centroid** |   20 |       **0.050** |  **0.176** |  -1.749 | **0.390** | **0.580** |     **0.612** |    **0.073** |       1     |        17.0 |
| bertopic            |         11 |           0.268 |  0.163 |  -1.503 | 0.160 | 0.435 |         0.576 |        0.043 |     0.991 |        23.3 |

`todds-bm25-centroid` beats BERTopic on ARI (2.4x), NMI, NPMI, silhouette, outlier
ratio (5x fewer), diversity and runtime. Stemmer ablation (`evaluation/stemmer_ablation.py`
+ `--stemmer snowball|none` runs, see `results_20news_1000_{snowball,none}.csv`):
with modern OpenAI embeddings, **WordNet is not needed** — `stemmer="none"` is as good
or better (NPMI 0.187 vs 0.176, NMI 0.587 vs 0.580, faster) because the embeddings
already absorb morphology; `snowball` sits in between (ARI 0.372, NPMI 0.156).
Keep `lemmatize` for small/local embedding models or non-English corpora.

`vectorizer="bm25"` is a fully vectorized BM25 weighting (`k1`/`b` tunable via
`bm25_k1`/`bm25_b`): same speed as tf-idf (~5.5s to build the graph on 5000 docs,
100% scipy CSR, no Python loops over word pairs).

Co-occurrence window (`window_size`, default 20): the graph counts word pairs at
positional distance <= `window_size` within each document (duplicates counted per
position; `window_size` huge = whole-document co-occurrence). Ablation on 20news
1000 docs x 3 seeds (`evaluation/window_ablation.py`, `results_ablation_window*.csv`):
large windows win over small ones — ARI mean w160 0.401 / w80 0.391 / w40 0.396 /
whole_doc 0.386 vs w20 0.364 / w10 0.351 / w5 0.368 — all within ~1-2 std, and
edge count is unchanged (~45k, top-k per row dominates; only weights move). Notably
**w10, the window gensim uses for the NPMI metric, is the worst for the graph**.
Default 40 kept (best stability ARI std 0.022, graph build 1.0s vs 1.7s whole-doc
on 1000 docs); whole-doc is fine for short docs but O(L^2) per document.

Hyperparameter grid search (`evaluation/grid_search.py`, 44 configs, 20news 1000 docs,
seeds 0-1 for the top 10; `results_grid_search_full.csv`, `results_grid_search_top.csv`):
the winning recipe is already near a local optimum — no single knob moves ARI by more
than the seed noise (~±0.05). Robust findings:

- **essential**: `assign="centroid"` (ARI 0.42 vs 0.27 keywords), `agg_mode="hybrid"`
  (0.42 vs 0.40 centroid / 0.35 keywords), `algorithm="louvain"` (0.42 vs 0.40 infomap
  / 0.32 lpa), `nr_topics=20` (0.42 vs 0.31 at 10), `bm25_b<=0.75` (b=1.0 collapses to 0.32)
- **flat / safe ranges**: `window_size` 20-160 (~0.39-0.43, keep 40), `k` 1-5, `sem_*` edges
  neutral (on/off within noise), `aa_gamma` 0.3-0.5 with `aa_community_only` neutral-to-+,
  `outlier_quantile` 0-0.05 (0.10+ degrades: 0.37 at 0.10, 0.27 at 0.20)
- `centrality="pagerank"` for keywords raises ARI slightly but wrecks coherence
  (NPMI -0.25, UMass -8.2) — keep eigenvector
- `quality_metric="eigenvector"` + `quality_quantile` is a **precision filter** on inliers
  (inlier ARI 0.45-0.48) at the cost of marking many docs outliers — not a global ARI gain

Custom corpus:

```bash
python -m evaluation.run_evaluation --dataset jsonl --path corpus.jsonl --label-field label
```

## Tests

```bash
pytest          # uses a deterministic hashing embedder, no API key needed
```

## Layout

```
src/todds/
  preprocessing.py   cleaning, tokenize, stopwords, df filter, stemming, num:/ent: tokens
  embeddings.py      OpenAI (batched+retry) / sentence-transformers / hash + CachedEmbedding
  graph.py           CoGraph (sparse doc/word blocks), bm25/tfidf/odds, window co-occurrence,
                     Adamic-Adar, semantic edges, networkx compatibility wrappers
  community.py       Leiden / Louvain / infomap / lpa on sparse adjacency, eigenvector centrality
  keywords.py        specificity x NPMI-coherence keyword extraction
  membership.py      topic-keyword personalized PageRank, membership scores, graph purity
  hierarchy.py       CPM-Leiden resolution filtration, condensed tree, stability selection
  assignment.py      kNN graph smoothing of embeddings, spherical k-means refinement
  model.py           TopicModel pipeline + get_topics()
  metrics.py         NPMI, UMass, diversity, ARI/NMI, silhouette (gensim-exact)
evaluation/          datasets, comparison harness, ablations, CLI
tests/               pytest suite (offline)
```
