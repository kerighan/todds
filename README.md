# todds

**T**opics **o**n **d**ense **d**ocument **s**ubgraphs: topic modelling on a document graph.
todds links each document to its nearest
neighbours (embedding cosine + BM25 cosine), sweeps the resolution of a Leiden-CPM
clustering over that graph, and keeps the clusters that persist, in the manner of HDBSCAN.
There is no dimension reduction and no number of topics to choose. Each document gets a
calibrated probability of belonging to its topic.

```python
from todds import TopicModel

result = TopicModel(lang="en").fit(texts)        # texts: list[str]
result.topics            # DataFrame: topic, n_docs, quality, keywords, docs (-1 = outliers)
result.doc_topics        # topic id per document, -1 for outliers
result.doc_probability   # calibrated P(document belongs to its topic)
result.hierarchy()       # the condensed topic tree: parents are broader themes
```

## Install

```bash
pip install git+https://github.com/kerighan/todds.git
pip install "todds[multilingual] @ git+https://github.com/kerighan/todds.git"   # stop words beyond English
pip install "todds[local] @ git+https://github.com/kerighan/todds.git"          # sentence-transformers
```

The default embedding is OpenAI `text-embedding-3-large` at 512 dimensions: set
`OPENAI_API_KEY`. Other choices:

```python
TopicModel(embedding="st:paraphrase-multilingual-MiniLM-L12-v2")   # local model
TopicModel(embedding=my_embedder)       # any object with .encode(texts) -> array
```

## How it works

1. **Preprocess** the texts (stop words, document-frequency bounds, optional bigrams) and
   **embed** the documents.
2. Build the **BM25 document-word matrix** and the **document kNN graph** (30 neighbours,
   similarity = half embedding cosine, half BM25 cosine; shared-neighbour sharpening on
   short texts).
3. Run **Leiden with the CPM objective** on a grid of 45 resolutions, from "one cluster" to
   "all singletons", splitting clusters top-down into a **condensed tree**.
4. **Select topics by stability** (excess of mass), as HDBSCAN does on its density tree.
5. Extract **keywords**: specific to the topic and coherent with each other (NPMI in a
   sliding window).
6. Score **membership** from three views (personalised PageRank on the document-word
   graph, cosine to the centroid, agreement of the neighbours) and turn it into a
   **calibrated probability** with a logistic model fitted on 10,500 verdicts of an LLM
   judge. Documents under `membership_threshold` become outliers.

## Main parameters

| parameter | default | meaning |
|---|---|---|
| `embedding` | `"openai:text-embedding-3-large:512"` | spec string or embedder object |
| `lang` | `"en"` | language of the stop words |
| `min_topic_size` | `None` | `None` = max(10, 0.5 % of the corpus) |
| `membership` | `"calibrated"` | `"calibrated"`, `"pvalue"` (outsider test) or `None` (no filter) |
| `membership_threshold` | `0.33` | raise for purer topics, lower for more coverage |
| `n_neighbors` | `30` | fewer neighbours give more, finer topics |
| `lexical_weight` | `0.5` | share of BM25 in the document similarity |
| `sharpen` | `"auto"` | shared-neighbour sharpening (on for short texts) |
| `bigrams` | `0.0` | `0.3` merges collocations ("hong kong") into one keyword |
| `min_df`, `max_df` | `3`, `0.3` | vocabulary bounds |
| `top_n_words` | `10` | keywords per topic |
| `seed` | `0` | results are deterministic for a given seed |

`result.reassign_outliers()` gives every outlier to the nearest topic when full coverage
matters more than precision.

## Results

Seven corpora in four languages (20 Newsgroups, AG News, BBC, DBpedia-14, GNAD10, MLSUM-fr,
MLSUM-es), 2,000 documents each, same embeddings for both models, BERTopic with its default
settings. Precision is the share of documents an LLM judge (Liquid D1.2-Ultra) accepts as
belonging to their topic, given its keywords and five central documents. For todds the
filter coefficients are fitted **without the corpus under test**.

| | topics | outliers | judged precision | keyword NPMI | time |
|---|---:|---:|---:|---:|---:|
| **todds** | 38 | 24 % | **0.778** | **0.25** | **1.1 s** |
| BERTopic | 39 | 21 % | 0.734 | 0.14 | 3.1 s |

Time is for 2,000 documents with the embeddings already computed (2 cores, warm start).

- At equal coverage the precision gap is +0.034 (standard error 0.013, six corpora of seven).
- Tightening the threshold moves todds along a better frontier than thinning BERTopic by
  its HDBSCAN probabilities: 0.84 at 41 % outliers against 0.82 at 45 %.
- todds' precision does not depend on granularity (0.72-0.76 from 25 to 94 topics);
  BERTopic's does (0.52 at 11 topics, 0.79 at 83).
- BERTopic remains ahead on GNAD10 and the two MLSUM news corpora at its default setting.

Caveats: one judge, 2,000-document samples, defaults tuned on these seven corpora (the full
18,000-document 20 Newsgroups is the only independent check so far). Details, protocols and
everything that did not work are in [`docs/research-notes.md`](docs/research-notes.md);
raw results are in `results/`, indexed in [`results/README.md`](results/README.md).

## Repository

```
src/todds/          the package
tests/              pytest suite (offline, hash embeddings)
evaluation/         benchmark, LLM judges, calibration of the membership model
evaluation/legacy/  scripts written for versions 0.2-0.4, not maintained
results/            raw results cited in the notes and the paper
docs/               research notes
paper/              LaTeX draft
```

```bash
pip install -e ".[dev]" && pytest
```

MIT licence.
