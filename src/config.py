"""Central configuration: paths, hyperparameters and model names."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
EVAL = ROOT / "eval"
NOTEBOOKS = ROOT / "notebooks"
APP = ROOT / "app"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42

load_dotenv(ROOT / ".env")
WIKI_CONTACT_EMAIL = os.getenv("WIKI_CONTACT_EMAIL", "unknown@example.com")
USER_AGENT = f"rag-relevance-filter/0.1 (academic project; {WIKI_CONTACT_EMAIL})"

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_CATEGORIES = [
    "Machine_learning",
    "Machine_learning_algorithms",
    "Classification_algorithms",
    "Cluster_analysis_algorithms",
    "Regression_analysis",
    "Dimension_reduction",
    "Ensemble_learning",
    "Deep_learning",
    "Artificial_neural_networks",
]
WIKI_MIN_WORDS = 300

SE_DUMP_URL = "https://archive.org/download/stackexchange/datascience.stackexchange.com.7z"
SE_N_THREADS = 6000
SE_MIN_SCORE = 1
SE_SITE = "datascience.stackexchange.com"
SE_DUMP_DATE = "2024-04"
SE_MAX_OTHER_ANSWERS = 5
SE_MIN_ACCEPTED_WORDS = 20
SE_MAX_CODE_LINES = 30

CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 30
FORUM_MIN_POST_WORDS = 10

CHUNKS_PATH = PROCESSED / "chunks.parquet"
CHUNKS_STATS_PATH = PROCESSED / "chunks_stats.json"
EMBEDDINGS_PATH = PROCESSED / "embeddings.npy"
FAISS_INDEX_PATH = PROCESSED / "faiss.index"
BM25_PATH = PROCESSED / "bm25.pkl"
EMB_SHARDS_DIR = PROCESSED / "emb_shards"
EMBED_SHARD_SIZE = 2000
EMBED_BATCH_SIZE = 32
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RETRIEVAL_CANDIDATES = 50
RETRIEVAL_EVAL_QUERIES = 300
RETRIEVAL_REPORT_PATH = REPORTS / "retrieval_baseline.json"
RRF_TUNING_QUERIES = 200
RRF_TUNING_SEED = 43
RRF_WEIGHT_GRID = [0.0, 0.25, 0.5, 1.0]
BM25_WEIGHT = 0.0
RETRIEVAL_MODE = "dense" if BM25_WEIGHT == 0 else "hybrid"

SYNTH_N_CHUNKS = 1500
SYNTH_MAX_PER_DOC = 3
SYNTH_MIN_CHUNK_WORDS = 60
SYNTH_TEMPERATURE = 0.3
SYNTH_MAX_TOKENS = 48
SYNTH_PATH = PROCESSED / "synthetic_queries.jsonl"
SYNTH_SAMPLE_PATH = PROCESSED / "synthetic_sample.json"
SYNTH_STATS_PATH = PROCESSED / "synthetic_stats.json"
SYNTH_MIN_WORDS = 6
SYNTH_MAX_WORDS = 30
SYNTH_COPY_NGRAM = 6
CE_MIN_SCORE = 1.0

TRAIN_N_FORUM_QUERIES = 4000
NEG_CANDIDATES = 20
N_HARD_NEG = 3
N_HARD_NEG_MAX_QUESTIONS = 1
CE_FN_FLOOR = 3.0
COPY_NGRAM = 5
COPY_MIN_COVERAGE = 0.7
N_SAME_THREAD_Q_NEG = 1
N_RANDOM_NEG = 1
MAX_POS_PER_QUERY = 3
SPLIT_RATIOS = (0.70, 0.15, 0.15)
AUDIT_N = 150
AUDIT_EXCLUDED_PAIRS = {"p_d27efb48d805", "p_d80a0ed5ed23"}  # text unsuitable for a versioned file
CE_BATCH_SIZE = 1
PAIRS_DIR = PROCESSED / "pairs"
PAIRS_STATS_PATH = PAIRS_DIR / "stats.json"
AUDIT_PATH = EVAL / "label_audit.csv"
AUDIT_KEY_PATH = EVAL / "label_audit_key.csv"
AUDIT_JUDGE_PATH = PROCESSED / "label_audit_judge.jsonl"
DATA_CARD_PATH = REPORTS / "data_card.md"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
FILTER_BASE_MODEL = "prajjwal1/bert-mini"
CROSS_ENCODER_REF = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEN_MODEL = "qwen2.5:3b"
JUDGE_MODEL = "llama3.1:8b"
JUDGE_NUM_CTX = 4096
JUDGE_MAX_TOKENS = 150

TOP_K = 10
RRF_K = 60
FILTER_MAX_LEN = 256
FILTER_LR = 5e-5
FILTER_BATCH_SIZE = 32
FILTER_EVAL_BATCH_SIZE = 128
FILTER_EPOCHS = 4
FILTER_WARMUP_RATIO = 0.1
FILTER_WEIGHT_DECAY = 0.01
FILTER_MAX_GRAD_NORM = 1.0
FILTER_BETA = 2.0
EMBED_MAX_LEN = 512
FILTER_OUTPUT_DIR = RUNS / "filter"
FILTER_SMOKE_DIR = RUNS / "filter_smoke"

KAGGLE_BUNDLE_PATH = ROOT / "kaggle_bundle.zip"
KAGGLE_REQUIREMENTS = ["python-dotenv>=1.0"]

PROJECT_DIRS = [DATA, RAW, INTERIM, PROCESSED, MODELS, RUNS, EVAL, NOTEBOOKS, APP]


def ensure_dirs() -> None:
    """Create project directories, each with a .gitkeep file."""
    for directory in PROJECT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".gitkeep").touch(exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    for directory in PROJECT_DIRS:
        print(directory.relative_to(ROOT).as_posix())
