# Results

Raw outputs behind the figures of the README, the research notes and the paper. Unless noted:
7 corpora (20 Newsgroups, AG News, BBC, DBpedia-14, GNAD10, MLSUM-fr, MLSUM-es), 2,000
documents each, seeds 0-2, OpenAI `text-embedding-3-large` at 512 dimensions, BERTopic with
default settings on the same embeddings. `archive/` holds the files of versions 0.2-0.3 that
are no longer cited.

## Headline figures (README)

| figure | value | file | protocol |
|---|---|---|---|
| todds judged precision, outliers | 0.778, 24 % | `calibrated_filter_033.jsonl` (`cal33`) | threshold 0.33, coefficients fitted without the corpus under test, 500 verdicts per run, D1.2-Ultra, keywords + 5 central documents, one request per document |
| BERTopic judged precision, outliers | 0.734, 21 % | `judge_d12_500.jsonl` | same judge and protocol |
| gap at equal coverage | +0.034 (s.e.m. 0.013) | `calibrated_filter.jsonl` (`cal_at_b`) vs `judge_d12_500.jsonl` | todds thresholded at BERTopic's outlier share |
| frontier (0.84 at 41 % vs 0.82 at 45 %) | | `pareto.jsonl` | seeds 0-1, 300 verdicts per run, batched judge (8 candidates per request) |
| precision vs granularity | 0.72-0.76 / 0.52-0.79 | `granularity.jsonl` | seeds 0-1, 150 verdicts, Haiku 5.5, v0.3.9 p-value filter |
| todds topics, outliers, NPMI | 38, 24.6 %, 0.246 | `metrics_v050.jsonl` | shipped 0.5.0 defaults (coefficients fitted on the 7 corpora), no judge |
| BERTopic topics, outliers, NPMI | 39, 21.2 %, 0.143 | `benchmark.jsonl` | |
| time | 1.1 s vs 3.1 s | measured 2026-11-28, seed 1, after a warm-up run | embeddings given, 2 cores |

Judged precisions are comparable only within one judge and one protocol: D1.2-Ultra is
stricter than Haiku 5.5 (0.698 against 0.752 on the same documents,
`judge_haiku_vs_d12.jsonl`), and the batched judge is slightly more lenient than one request
per document (+0.02 to +0.03).

## Other files

| file | content |
|---|---|
| `benchmark.jsonl`, `benchmark_summary.csv` | v0.3.7 benchmark, all models, Haiku 5.5 judge |
| `20news_full.jsonl` | full 20 Newsgroups (18,129 documents) |
| `membership_features.csv` | 10,500 verdicts with the 31 candidate features: training set of the membership model |
| `pareto_offline.csv` | offline frontier from those verdicts (optimistic by 0.03-0.045) |
| `judge_d12.jsonl` | three judging protocols (kw3, docs5, kw5), 150 verdicts |
| `mlsum_fr_topics.csv` | per-topic verdicts on MLSUM-fr, todds vs BERTopic |
| `precision_attempts*.jsonl`, `gridsearch*.jsonl` | attempts that did not move precision; parameter grid |
