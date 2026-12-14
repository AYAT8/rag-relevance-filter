# RAG with Chunk Relevance Filtering

Retrieval-augmented generation over a heterogeneous Data Science / Machine Learning corpus.
A small fine-tuned cross-encoder (`prajjwal1/bert-mini`) predicts whether each retrieved chunk is relevant to the query and drops noise before generation.
The project measures answer faithfulness with and without the filter.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp .env.example .env            # then set WIKI_CONTACT_EMAIL and GEMINI_API_KEY
python -m src.config            # creates the project directories
```

## Data sources

- **Wikipedia (English)**: ML articles collected through the MediaWiki API.
- **Data Science Stack Exchange**: public data dump hosted on archive.org (dump of 2024-04, `Posts.xml` only).

Both sources are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Attribution is preserved: every Wikipedia article keeps its URL and every forum thread keeps a link to its question
(`https://datascience.stackexchange.com/q/<id>`).

## Usage

```bash
python -m src.ingest_wikipedia            # add --limit 20 for a quick test, --force to refetch
python -m src.ingest_stackexchange        # ~85 MB download; add --limit 50 for a quick test, --force to re-download
python -m src.chunking                    # 32,457 chunks -> data/processed/chunks.parquet
python -m src.index                       # embeddings + FAISS + BM25; resumable shards (--limit 500 for a dry run)
python -m src.tune_rrf                    # BM25 weight of the RRF fusion, on threads disjoint from the evaluation
python -m src.eval_retrieval              # forum baseline -> reports/retrieval_baseline.json
python -m src.gen_queries                 # synthetic questions for article chunks (Ollama, ~4 h; resumable, --limit 20 to test)
python -m src.gen_queries --refilter      # re-apply the quality filters without regenerating
python -m src.eval_retrieval --queries synthetic
python -m src.build_dataset               # relevance pairs (over 1 h on CPU; resumable, --estimate 100 to time it)
python -m src.make_audit                  # 150 pairs for the LLM judge, label hidden
python -m src.judge_audit                 # llama3.1:8b through Ollama (~2 h on CPU; resumable)
python -m src.score_audit                 # agreement between the judge and the automatic labels
python -m src.train_filter --limit 200 --epochs 1   # quick end-to-end test on CPU (~2 min, scores are meaningless)
python -m src.make_kaggle_bundle          # kaggle_bundle.zip for the GPU training
pytest -q
```

Corpus exploration: `notebooks/01_eda_corpus.ipynb` (figures in `reports/figures/`).

Embedding the full corpus with `bge-small-en-v1.5` takes about 2 hours on a 4-core laptop CPU; shards of 2,000 chunks are saved as they are computed, so an interrupted run resumes where it stopped.

## Retrieval baseline

### Forum queries

300 forum threads sampled with seed 42. The query is the question title; a hit is any chunk of the accepted answer of the same thread. Chunk texts never contain titles (titles stay in metadata), so this measures retrieval without title leakage.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.053 | 0.243 | 0.297 | 0.138 |
| Dense (bge-small) | 0.077 | 0.327 | 0.393 | 0.185 |
| Hybrid, unweighted RRF (step 3) | 0.060 | 0.310 | 0.373 | 0.165 |
| Hybrid, tuned (`BM25_WEIGHT = 0`, same as dense) | 0.077 | 0.327 | 0.393 | 0.185 |

In the top-10, 17.1% of the chunks come from the query's own thread and 82.9% from other documents: most retrieved context is noise for the generator, which is what the relevance filter targets.

### RRF tuning

Score = `w / (RRF_K + bm25_rank) + 1 / (RRF_K + dense_rank)`, tuned on 200 threads drawn with seed 43 and explicitly disjoint from the 300 evaluation threads; selection by MRR@10.

| BM25 weight | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| **0.0** | **0.085** | **0.395** | **0.465** | **0.210** |
| 0.25 | 0.070 | 0.360 | 0.455 | 0.195 |
| 0.5 | 0.075 | 0.350 | 0.430 | 0.193 |
| 1.0 | 0.050 | 0.340 | 0.430 | 0.182 |

BM25 lowers the ranking at every weight, so `BM25_WEIGHT = 0` and the default retrieval mode is dense.

### Synthetic queries (articles)

1,345 accepted questions written by `qwen2.5:3b` for 1,500 Wikipedia chunks (89.7% acceptance after the copy, context-reference, duplicate and cross-encoder filters). The target is the source chunk.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.642 | 0.878 | 0.931 | 0.744 |
| Dense (bge-small) | 0.607 | 0.883 | 0.927 | 0.725 |

These questions are much easier than real queries: they stay lexically close to their chunk, which also explains why BM25 is slightly ahead here while dense wins on forum titles.

## Relevance dataset

32,594 (query, chunk) pairs from 4,000 forum titles and 1,345 synthetic questions. Positives are accepted-answer or source chunks; negatives are retrieved, same-thread question and random chunks. Splits are grouped by positive document.

| Split | Queries | Pairs | Positives | Negatives |
|---|---|---|---|---|
| Train | 3,745 | 22,840 | 5,100 | 17,740 |
| Val | 795 | 4,859 | 1,091 | 3,768 |
| Test | 805 | 4,895 | 1,086 | 3,809 |

Construction rules, statistics and limitations: [reports/data_card.md](reports/data_card.md).

## Relevance filter

The model used by the application is trained by `notebooks/03_train_bert_mini.ipynb` (3 epochs, batch size 32, learning rate 5e-5, 512 tokens).
A pair is kept only when its automatic label and the score of `cross-encoder/ms-marco-MiniLM-L-6-v2` agree: 15,527 of the 22,840 training pairs.
The decision threshold, 0.90, was chosen on 30 validation questions.

Results on 30 test questions with their 15 retrieved chunks (450 chunks, labelled by Gemini, not checked by a human):

| Method | AUC | Useful chunks kept | Noise removed |
|---|---|---|---|
| FAISS similarity | 0.712 | 79% | 52% |
| ms-marco cross-encoder | 0.722 | 73% | 50% |
| Distillation trial (not used) | 0.787 | 77% | 53% |
| **BERT-mini (used)** | **0.801** | **80%** | **61%** |

Model weights and training archives are not versioned. Place the trained model in `models/bert_mini/final model/`.

## Application

```bash
streamlit run app.py
```

Each question is answered twice, side by side: with the 15 chunks retrieved by FAISS, and with only the chunks kept by BERT-mini.
The answers are written by Gemini. The application needs `data/processed/faiss.index`, `data/processed/chunks.parquet` and the trained model.

## Evaluation with and without the filter

20 test questions (10 articles, 10 forum) are answered by both versions. A local judge, `qwen2.5:3b` through Ollama, checks each claim of an answer against its chunks, without knowing the version. Gemini is a control judge.

| Mean over 20 questions | Without filter | With filter |
|---|---|---|
| Words sent to the generator | 1,592 | 734 |
| Faithfulness / 5 (local judge) | 4.10 | 4.00 |
| Usefulness / 5 (local judge) | 4.35 | 4.10 |
| Questions left without any chunk | 0 | 2 |

The filter halves the context, but no improvement in faithfulness was measured (paired Wilcoxon, p = 0.75). The local judge rejected all 41 false claims of the control answers, but it is too strict on correct ones.

```bash
python -m src.evaluation.generate_answers               # the 40 answers
python -m src.evaluation.judge_answers                  # local judge, about 2 h on CPU
python -m src.evaluation.judge_answers --judge gemini   # control judge
python -m src.evaluation.analyze                        # evaluation/results.json
```

The evaluated answers were produced before the prompt was changed to always answer in English.
Grid, scores and answers: `evaluation/`. Full reports in French: `docs/`.

## First training script (Kaggle)

`src/train_filter.py` is an earlier version of the training. It did not produce the model used by the application.


The filter is a `prajjwal1/bert-mini` cross-encoder with one logit, trained with a weighted binary cross-entropy. `src/train_filter.py` runs unchanged on CPU and GPU.

1. Run `python -m src.make_kaggle_bundle` and upload `kaggle_bundle.zip` as a private Kaggle dataset.
2. Import its notebook in Kaggle (no longer in the project, available as `notebooks/02_train_filter_kaggle.ipynb` in commit `c8c8c19`) and add that dataset as input.
3. In the settings, choose the **GPU T4 x2** accelerator and turn **Internet** on (the base models come from the Hugging Face Hub).
4. Run all cells, then download `filter_outputs.zip` from the Output tab and extract it into `runs/filter/`.

The best epoch is the one with the highest validation PR-AUC, and the decision threshold maximises F2 on validation. The test split is only used for the final comparison with three baselines (bge-small cosine, ms-marco cross-encoder, random), each with its own validation threshold.

## Project status

- [x] 0. Project structure, config and dependencies
- [x] 1. Data ingestion — Wikipedia
- [x] 2. Data ingestion — Stack Exchange
- [x] 3. Chunking & indexing
- [x] 4. RRF tuning & synthetic queries
- [x] 5. Relevance dataset
- [x] 6. Relevance filter training
- [x] 7. RAG pipeline
- [x] 8. Evaluation
- [x] 9. Report

## Credits

The RAG application (retriever, filter inference, Gemini client and interface) was developed with Ismail (ismail-elahmar) in the team project [ReleRag](https://github.com/ismail-elahmar/ReleRag).
