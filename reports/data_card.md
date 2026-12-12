# Data card: chunk relevance pairs

Labelled (query, chunk) pairs used to train and evaluate the relevance filter. Built by `python -m src.build_dataset` (seed 42) into `data/processed/pairs/{train,val,test}.jsonl`; the files are not versioned.

## Sources and licence

- **Wikipedia (English)**, machine learning articles, and **Data Science Stack Exchange**, dump of 2024-04. Both are CC BY-SA 4.0; each chunk id leads back to its article or thread.
- **Forum queries** (4,000): titles of question threads with an accepted answer, sampled from 6,000.
- **Synthetic queries** (1,345): questions written by `qwen2.5:3b` for a Wikipedia chunk and kept after quality filters.

## Definition

> A chunk is relevant if it contains information that answers the query.

Being on the same topic is not enough: a chunk that restates the question is not relevant.

## Construction rules

| Pair type | Label | Rule |
|---|---|---|
| `positive` | 1 | Forum: first 3 chunks of the accepted answer. Synthetic: the source chunk. |
| `hard_retrieved` | 0 | Up to 3 best-ranked chunks of the top-20 dense retrieval that pass the rules below, at most 1 of them a forum question. |
| `same_thread_question` | 0 | Forum only: first chunk of the thread's own question. |
| `random` | 0 | 1 chunk from another document, outside the top-20. |

Rules for the hard negatives:

- **Accepted-answer chunks beyond the 3rd are excluded**: they are neither positives nor negatives. 409 of the 6,000 threads have more than 3 such chunks; 264 of them are among the 4,000 sampled threads (534 chunks left out).
- Other chunks of the same thread (other answers may also be correct) or, for synthetic queries, of the same article.
- **Likely false negatives**: an answer or article chunk is dropped when its `cross-encoder/ms-marco-MiniLM-L-6-v2` score (raw logit) is at least that of the best positive **and** at least 3 (`CE_FN_FLOOR`). The next candidate of the top-20 takes its place.
- **Question chunks** of other threads are never treated as false negatives, since a question holds no answer. At most 1 per query is kept (`N_HARD_NEG_MAX_QUESTIONS`); the other places go to the next answer or article chunks.

The score and the decision are stored for every examined candidate in `data/processed/pairs/work.jsonl`.

**Split**: 70/15/15, grouped by the document of the positive chunk and done separately for each query source. No query, query text or positive document appears in two splits (asserted at build time).

## Statistics

| | Train | Val | Test | Total |
|---|---|---|---|---|
| Queries | 3,745 | 795 | 805 | 5,345 |
| of which forum / synthetic | 2,800 / 945 | 600 / 195 | 600 / 205 | 4,000 / 1,345 |
| Pairs | 22,840 | 4,859 | 4,895 | 32,594 |
| Positives | 5,100 | 1,091 | 1,086 | 7,277 |
| `hard_retrieved` | 11,195 | 2,373 | 2,404 | 15,972 |
| `same_thread_question` | 2,800 | 600 | 600 | 4,000 |
| `random` | 3,745 | 795 | 805 | 5,345 |
| Negatives per positive | 3.48 | 3.45 | 3.51 | 3.48 |
| Positives outside the top-20 | 48.5% | 49.2% | 46.5% | 48.3% |

Selection of the hard negatives, all splits:

| | Forum | Synthetic |
|---|---|---|
| Candidates examined | 19,062 | 4,451 |
| Removed as likely false negatives | 3,633 (19.1%) | 212 (4.8%) |
| Skipped by the question cap | 3,483 | 213 |
| Queries with no hard negative | 0 | 0 |
| Queries with fewer than 3 | 37 | 6 |
| Question chunks among `hard_retrieved` | 24.1% | 11.6% |
| Question chunks among all negatives | 39.6% | 14.9% |

AUC of the ms-marco cross-encoder score on the **test** split (positives against the negatives listed):

| Negatives | Forum | Synthetic |
|---|---|---|
| All | 0.502 | 0.959 |
| All but `same_thread_question` | 0.566 | 0.959 |
| `hard_retrieved` only | 0.439 | 0.946 |
| `same_thread_question` only | 0.246 | - |
| `random` only | 0.945 | 1.000 |

On forum queries this model separates random chunks well but not the difficult ones. Two causes are possible, and they may add up:

1. **It rewards topical closeness more than the presence of an answer.** The question of the same thread repeats the title and gets a median score of 4.67, against -2.15 for the positives.
2. **Some forum positives may be unreliable.** Without the same-thread questions the AUC only rises to 0.566, so the first cause is not enough when limited to those chunks. Accepted-answer chunks may not answer the title on their own, and some retrieved negatives may answer it. The manual audit is meant to settle this.

The first version of the dataset, whose cleaning had no floor and removed 74.4% of the forum candidates, gave a global forum AUC of 0.561. That figure was inflated because the negatives scored above the positives had been removed.

## Manual label audit

The sheet is `eval/label_audit.csv`, its key `eval/label_audit_key.csv`. 150 training pairs (50 `positive`, 50 `hard_retrieved`, 25 `same_thread_question`, 25 `random`; 2 pairs whose text is unsuitable for a versioned file are left out of the draw) are annotated without seeing the label or the pair type, then compared with the automatic labels by `python -m src.score_audit`.

<!-- audit:start -->
Not annotated yet.
<!-- audit:end -->

## Limitations

- **Forum positives rest on the accepted answer**, not on a relevance judgement. Some chunks hold only code, a fragment or an aside, and later chunks of a long answer may not answer the title on their own.
- **The cleaning is a compromise.** Real negatives scored above the floor are lost, and chunks that do answer the query but score below 3 stay labelled 0.
- **The cleaning model is also a baseline of the filter evaluation.** Answers and articles it scores at 3 or more and above the best positive were removed from the negatives, which favours it on this test set.
- **Question-style shortcut.** Question chunks are never positive, yet they make up 39.6% of the forum negatives. A model can learn to reject the style of a question rather than its lack of an answer. The cap reduces this risk without removing it; errors should be reported by chunk role.
- **Synthetic queries are easier** than real ones: they stay lexically close to their source chunk.
- **Negatives may cross splits**: 19.6% of the train negatives, 52.0% of val and 53.0% of test come from a document that is positive in another split. Only positives are grouped.
- **Overlap with the retrieval baseline**: 292 of its 300 forum threads are in this dataset (202 in train). End-to-end evaluation queries must come from the test split.
