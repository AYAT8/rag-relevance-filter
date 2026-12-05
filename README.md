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
pytest -q
```

Corpus exploration: `notebooks/01_eda_corpus.ipynb` (figures in `reports/figures/`).

## Project status

- [x] 0. Project structure, config and dependencies
- [x] 1. Data ingestion — Wikipedia
- [x] 2. Data ingestion — Stack Exchange
- [ ] 3. Chunking and indexing
- [ ] 4. Query generation
- [ ] 5. Dataset builder
- [ ] 6. Relevance filter training
- [ ] 7. RAG pipeline
- [ ] 8. Evaluation
- [ ] 9. Report
