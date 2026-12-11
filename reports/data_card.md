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
| `hard_retrieved` | 0 | Up to 3 best-ranked chunks of the top-20 dense retrieval that pass the exclusions below. |
| `same_thread_question` | 0 | Forum only: first chunk of the thread's own question. |
| `random` | 0 | 1 chunk from another document, outside the top-20. |

Exclusions from the hard negatives:

- **Accepted-answer chunks beyond the 3rd are excluded**: they are neither positives nor negatives. 409 of the 6,000 threads have more than 3 such chunks; 264 of them are among the 4,000 sampled threads (534 chunks left out).
- Other chunks of the same thread (other answers may also be correct) or, for synthetic queries, of the same article.
- **Likely false negatives**: a candidate whose `cross-encoder/ms-marco-MiniLM-L-6-v2` score is at least that of the best positive is dropped and replaced by the next candidate of the top-20.

**Split**: 70/15/15, grouped by the document of the positive chunk and done separately for each query source. No query, query text or positive document appears in two splits (asserted at build time).

## Statistics

| | Train | Val | Test | Total |
|---|---|---|---|---|
| Queries | 3,745 | 795 | 805 | 5,345 |
| of which forum / synthetic | 2,800 / 945 | 600 / 195 | 600 / 205 | 4,000 / 1,345 |
| Pairs | 21,062 | 4,497 | 4,555 | 30,114 |
| Positives | 5,100 | 1,091 | 1,086 | 7,277 |
| `hard_retrieved` | 9,417 | 2,011 | 2,064 | 13,492 |
| `same_thread_question` | 2,800 | 600 | 600 | 4,000 |
| `random` | 3,745 | 795 | 805 | 5,345 |
| Negatives per positive | 3.13 | 3.12 | 3.19 | 3.14 |
| Positives outside the top-20 | 48.5% | 49.2% | 46.5% | 48.3% |

False negative cleaning, all splits:

| | Forum | Synthetic |
|---|---|---|
| Hard candidates examined | 37,051 | 4,300 |
| Removed | 27,584 (74.4%) | 275 (6.4%) |
| Queries with no hard negative left | 645 | 0 |
| Median cross-encoder score of the positives | -2.15 | 6.49 |

## Manual label audit

150 training pairs (50 `positive`, 50 `hard_retrieved`, 25 `same_thread_question`, 25 `random`) are annotated without seeing the label or the pair type, then compared with the automatic labels by `python -m src.score_audit`.

<!-- audit:start -->
Not annotated yet.
<!-- audit:end -->

## Limitations

- **Forum positives rest on the accepted answer**, not on a relevance judgement. Some chunks hold only code, a fragment or an aside, and later chunks of a long answer may not answer the title on their own.
- **The cleaning is aggressive on forum queries.** The best positive of 2,064 of the 4,000 forum queries has a negative score, so the bar for removal is often low: many removed chunks are probably real negatives, and 1,026 forum queries keep fewer than 3 hard negatives.
- **The cleaning model is also a baseline of the filter evaluation.** By construction it ranks every `hard_retrieved` chunk below the best positive of its query, which favours it on this test set. The comparison must be read with that bias in mind.
- **Question chunks are never positive**, so a model can learn to reject the style of a question rather than its lack of an answer.
- **Synthetic queries are easier** than real ones: they stay lexically close to their source chunk.
- **Negatives may cross splits**: 19.4% of the train negatives, 52.3% of val and 52.5% of test come from a document that is positive in another split. Only positives are grouped.
- **Overlap with the retrieval baseline**: 292 of its 300 forum threads are in this dataset (202 in train). End-to-end evaluation queries must come from the test split.
