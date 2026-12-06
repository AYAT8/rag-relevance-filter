# RAG with Chunk Relevance Filtering

Retrieval-augmented generation over a heterogeneous Data Science / Machine Learning corpus.
A small fine-tuned cross-encoder (`prajjwal1/bert-mini`) predicts whether each retrieved chunk is relevant to the query and drops noise before generation.
The project measures answer faithfulness with and without the filter.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp .env.example .env            # then set WIKI_CONTACT_EMAIL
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
python -m src.eval_retrieval              # retrieval baseline -> reports/retrieval_baseline.json
pytest -q
```

Corpus exploration: `notebooks/01_eda_corpus.ipynb` (figures in `reports/figures/`).

Embedding the full corpus with `bge-small-en-v1.5` takes about 2 hours on a 4-core laptop CPU; shards of 2,000 chunks are saved as they are computed, so an interrupted run resumes where it stopped.

## Retrieval baseline

300 forum threads sampled with seed 42. The query is the question title; a hit is any chunk of the accepted answer of the same thread. Chunk texts never contain titles (titles stay in metadata), so this measures retrieval without title leakage.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.053 | 0.243 | 0.297 | 0.138 |
| Dense (bge-small) | 0.077 | 0.327 | 0.393 | 0.185 |
| Hybrid (RRF) | 0.060 | 0.310 | 0.373 | 0.165 |

In the hybrid top-10, 16.4% of the chunks come from the query's own thread and 83.6% from other documents: most retrieved context is noise for the generator, which is what the relevance filter targets.

## Project status

- [x] 0. Project structure, config and dependencies
- [x] 1. Data ingestion — Wikipedia
- [x] 2. Data ingestion — Stack Exchange
- [x] 3. Chunking & indexing
- [ ] 4. Query generation
- [ ] 5. Dataset builder
- [ ] 6. Relevance filter training
- [ ] 7. RAG pipeline
- [ ] 8. Evaluation
- [ ] 9. Report
