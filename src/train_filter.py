"""Fine-tune the relevance filter and compare it with its baselines on the same test pairs."""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from src.config import (
    BGE_QUERY_INSTRUCTION,
    CROSS_ENCODER_REF,
    EMBED_MAX_LEN,
    EMBED_MODEL,
    FILTER_BASE_MODEL,
    FILTER_BATCH_SIZE,
    FILTER_BETA,
    FILTER_EPOCHS,
    FILTER_EVAL_BATCH_SIZE,
    FILTER_LR,
    FILTER_MAX_GRAD_NORM,
    FILTER_MAX_LEN,
    FILTER_OUTPUT_DIR,
    FILTER_SMOKE_DIR,
    FILTER_WARMUP_RATIO,
    FILTER_WEIGHT_DECAY,
    PAIRS_DIR,
    SEED,
)

METHODS = {
    "bert_mini": "BERT-mini (fine-tuned)",
    "bge_cosine": "bge-small cosine",
    "cross_encoder": "ms-marco cross-encoder",
    "random": "random",
}
COLORS = {"bert_mini": "#257de0", "bge_cosine": "#f47230", "cross_encoder": "#00b894", "random": "#8a8a8a"}
ID_COLUMNS = ["pair_id", "query_id", "query", "query_source", "chunk_id", "chunk_role", "pair_type", "label"]


def set_seed() -> None:
    """Seed every random generator."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_split(pairs_dir: Path, split: str, limit: int | None) -> pd.DataFrame:
    """Pairs of one split, or a seeded sample of them."""
    pairs = pd.read_json(pairs_dir / f"{split}.jsonl", lines=True)
    if limit is not None and limit < len(pairs):
        pairs = pairs.sample(limit, random_state=SEED)
    return pairs.reset_index(drop=True)


def batches_by_length(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Index batches of similar length, to limit padding during inference."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def tokenize_pairs(tokenizer: BertTokenizerFast, pairs: pd.DataFrame) -> list[dict]:
    """Token ids of (query, text), cutting only the text."""
    encoded = tokenizer(
        pairs["query"].tolist(), pairs["text"].tolist(), truncation="only_second", max_length=FILTER_MAX_LEN
    )
    return [{name: values[i] for name, values in encoded.items()} for i in range(len(pairs))]


def collate(tokenizer: BertTokenizerFast, features: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    """Pad a batch to its longest item."""
    return tokenizer.pad(features, return_tensors="pt").to(device)


def make_optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    """AdamW without weight decay on biases and normalisation weights."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": FILTER_WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=FILTER_LR)


@torch.no_grad()
def predict_logits(model, tokenizer: BertTokenizerFast, features: list[dict], device: torch.device) -> np.ndarray:
    """Logits in the order of the features."""
    model.eval()
    logits = np.empty(len(features), dtype=np.float64)
    for batch in batches_by_length([len(f["input_ids"]) for f in features], FILTER_EVAL_BATCH_SIZE):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            output = model(**collate(tokenizer, [features[i] for i in batch], device)).logits
        logits[batch] = output.float().squeeze(-1).cpu().numpy()
    return logits


def train_epoch(model, tokenizer, features, labels, loss_fn, optimizer, scheduler, scaler, device, desc) -> float:
    """One pass over the shuffled training pairs; return the mean loss."""
    model.train()
    total = 0.0
    batches = torch.randperm(len(features)).split(FILTER_BATCH_SIZE)
    for batch in tqdm(batches, desc=desc):
        rows = batch.tolist()
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            logits = model(**collate(tokenizer, [features[i] for i in rows], device)).logits.squeeze(-1)
            loss = loss_fn(logits.float(), labels[batch].to(device))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), FILTER_MAX_GRAD_NORM)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:  # a lower scale means the optimizer step was skipped
            scheduler.step()
        total += loss.item() * len(rows)
    return total / len(features)


def train(train_pairs: pd.DataFrame, val_pairs: pd.DataFrame, epochs: int, output_dir: Path, device) -> list[dict]:
    """Train, log every epoch and keep on disk the model with the best validation PR-AUC."""
    tokenizer = BertTokenizerFast.from_pretrained(FILTER_BASE_MODEL)
    model = BertForSequenceClassification.from_pretrained(FILTER_BASE_MODEL, num_labels=1).float().to(device)
    features, val_features = tokenize_pairs(tokenizer, train_pairs), tokenize_pairs(tokenizer, val_pairs)
    labels = torch.tensor(train_pairs["label"].to_numpy(), dtype=torch.float32)
    val_labels = torch.tensor(val_pairs["label"].to_numpy(), dtype=torch.float32)
    pos_weight = (labels == 0).sum() / (labels == 1).sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = make_optimizer(model)
    steps = math.ceil(len(features) / FILTER_BATCH_SIZE) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(FILTER_WARMUP_RATIO * steps), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    log: list[dict] = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        loss = train_epoch(model, tokenizer, features, labels, loss_fn, optimizer, scheduler, scaler, device,
                           f"epoch {epoch}/{epochs}")
        logits = predict_logits(model, tokenizer, val_features, device)
        pr_auc = average_precision_score(val_pairs["label"], logits)
        if not log or pr_auc > max(row["val_pr_auc"] for row in log):
            model.save_pretrained(output_dir / "bert-mini-filter")
            tokenizer.save_pretrained(output_dir / "bert-mini-filter")
        log.append({
            "epoch": epoch,
            "train_loss": loss,
            "val_loss": loss_fn(torch.tensor(logits, device=device).float(), val_labels.to(device)).item(),
            "val_pr_auc": float(pr_auc),
            "val_roc_auc": float(roc_auc_score(val_pairs["label"], logits)),
            "seconds": round(time.perf_counter() - start, 1),
        })
        print(", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in log[-1].items()))
        write_log(output_dir / "train_log.csv", log)
    return log


def write_log(path: Path, log: list[dict]) -> None:
    """Training log as CSV."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


def score_filter(model_dir: Path, pairs: pd.DataFrame, device: torch.device) -> np.ndarray:
    """Relevance probabilities of the saved filter."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir).float().to(device)
    logits = predict_logits(model, tokenizer, tokenize_pairs(tokenizer, pairs), device)
    return 1 / (1 + np.exp(-logits))


@torch.no_grad()
def embed_texts(model, tokenizer, texts: list[str], device: torch.device) -> dict[str, np.ndarray]:
    """Normalised CLS embeddings of the distinct texts."""
    distinct = list(dict.fromkeys(texts))
    vectors: dict[str, np.ndarray] = {}
    batches = batches_by_length([len(t) for t in distinct], FILTER_EVAL_BATCH_SIZE if device.type == "cuda" else 16)
    for batch in tqdm(batches, desc="bge-small"):
        rows = [distinct[i] for i in batch]
        inputs = tokenizer(rows, padding=True, truncation=True, max_length=EMBED_MAX_LEN, return_tensors="pt")
        cls = model(**inputs.to(device)).last_hidden_state[:, 0]
        vectors.update(zip(rows, torch.nn.functional.normalize(cls, dim=1).cpu().numpy()))
    return vectors


def score_cosine(pairs: pd.DataFrame, device: torch.device) -> np.ndarray:
    """Cosine similarity between query and chunk, the query carrying the BGE instruction as in retrieval."""
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).float().to(device).eval()
    queries = (BGE_QUERY_INSTRUCTION + pairs["query"]).tolist()
    texts = pairs["text"].tolist()
    vectors = embed_texts(model, tokenizer, queries + texts, device)
    return np.array([float(vectors[q] @ vectors[t]) for q, t in zip(queries, texts)])


def score_all(model_dir: Path, val: pd.DataFrame, test: pd.DataFrame, device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of the four methods on val and test; the cross-encoder scores were stored with the pairs."""
    both = pd.concat([val, test], ignore_index=True)
    scored = both[ID_COLUMNS].copy()
    scored["bert_mini"] = score_filter(model_dir, both, device)
    scored["bge_cosine"] = score_cosine(both, device)
    scored["cross_encoder"] = both["ce_score"]
    scored["random"] = np.random.default_rng(SEED).random(len(both))
    return scored.iloc[:len(val)].reset_index(drop=True), scored.iloc[len(val):].reset_index(drop=True)


def choose_tau(labels: np.ndarray, scores: np.ndarray, beta: float = FILTER_BETA) -> float:
    """Threshold maximising F-beta when keeping scores >= tau; the highest one in case of a tie."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta**2 * precision + recall
    f_beta = np.divide((1 + beta**2) * precision * recall, denominator, out=np.zeros_like(recall), where=denominator > 0)
    return float(thresholds[np.flatnonzero(np.isclose(f_beta, f_beta.max()))[-1]])


def classification_metrics(labels: np.ndarray, scores: np.ndarray, tau: float) -> dict:
    """Threshold metrics at tau and ranking metrics."""
    kept = (scores >= tau).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, kept, labels=[0, 1]).ravel())
    both_classes = len(np.unique(labels)) == 2
    return {
        "n": len(labels),
        "precision": float(precision_score(labels, kept, zero_division=0)),
        "recall": float(recall_score(labels, kept, zero_division=0)),
        "f1": float(fbeta_score(labels, kept, beta=1, zero_division=0)),
        "f2": float(fbeta_score(labels, kept, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "pr_auc": float(average_precision_score(labels, scores)) if both_classes else None,
        "pct_kept": float(kept.mean()),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def pair_type_metrics(scored: pd.DataFrame, method: str, tau: float) -> dict:
    """Recall of the positives and rejection rate of each negative type, retrieved ones also by chunk role."""
    kept = scored[method] >= tau
    result = {}
    for pair_type, rows in scored.groupby("pair_type"):
        rate = float(kept[rows.index].mean())
        name, value = ("recall", rate) if pair_type == "positive" else ("rejection_rate", 1 - rate)
        result[pair_type] = {"n": len(rows), name: value}
    hard = scored[scored["pair_type"] == "hard_retrieved"]
    if len(hard):
        result["hard_retrieved"]["by_chunk_role"] = {
            role: {"n": len(rows), "rejection_rate": float(1 - kept[rows.index].mean())}
            for role, rows in hard.groupby(hard["chunk_role"].fillna("article"))
        }
    return result


def evaluate(scored: pd.DataFrame, method: str, tau: float) -> dict:
    """Metrics of one method: overall, by query source and by pair type."""
    def metrics(rows: pd.DataFrame) -> dict:
        return classification_metrics(rows["label"].to_numpy(), rows[method].to_numpy(), tau)

    return {
        **metrics(scored),
        "by_query_source": {source: metrics(rows) for source, rows in scored.groupby("query_source")},
        "by_pair_type": pair_type_metrics(scored, method, tau),
    }


def style_axes(ax: plt.Axes) -> None:
    """Light grid, no box."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pr_curves(test: pd.DataFrame, path: Path) -> None:
    """Precision-recall curves of the four methods on the test pairs."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, name in METHODS.items():
        precision, recall, _ = precision_recall_curve(test["label"], test[method])
        pr_auc = average_precision_score(test["label"], test[method])
        ax.plot(recall, precision, color=COLORS[method], linewidth=2, label=f"{name}: PR-AUC {pr_auc:.2f}",
                linestyle="--" if method == "random" else "-")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title="Precision-recall on the test pairs")
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss(log: list[dict], path: Path) -> None:
    """Training and validation loss per epoch."""
    epochs = [row["epoch"] for row in log]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [row["train_loss"] for row in log], color="#257de0", linewidth=2, marker="o", label="train")
    ax.plot(epochs, [row["val_loss"] for row in log], color="#f47230", linewidth=2, marker="o", label="validation")
    ax.set(xlabel="Epoch", ylabel="Weighted BCE loss", xticks=epochs, title="Loss per epoch")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(pairs_dir: Path, output_dir: Path, epochs: int, limit: int | None, force: bool) -> dict:
    """Train the filter, choose every threshold on val, evaluate on test and write all outputs."""
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists() and limit is None and not force:
        print(f"{metrics_path} exists, skipping (use --force to retrain)")
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {split: load_split(pairs_dir, split, limit) for split in ("train", "val", "test")}
    print(f"device: {device}; pairs: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))

    log = train(splits["train"], splits["val"], epochs, output_dir, device)
    model_dir = output_dir / "bert-mini-filter"
    val, test = score_all(model_dir, splits["val"], splits["test"], device)
    taus = {method: choose_tau(val["label"].to_numpy(), val[method].to_numpy()) for method in METHODS}
    best = max(log, key=lambda row: row["val_pr_auc"])
    metrics = {
        "config": {
            "base_model": FILTER_BASE_MODEL, "cross_encoder": CROSS_ENCODER_REF, "embed_model": EMBED_MODEL,
            "max_len": FILTER_MAX_LEN, "lr": FILTER_LR, "batch_size": FILTER_BATCH_SIZE, "epochs": epochs,
            "warmup_ratio": FILTER_WARMUP_RATIO, "weight_decay": FILTER_WEIGHT_DECAY, "seed": SEED, "limit": limit,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__,
        },
        "n_pairs": {split: len(pairs) for split, pairs in splits.items()},
        "best_epoch": best["epoch"],
        "tau": taus,
        "val": {method: evaluate(val, method, taus[method]) for method in METHODS},
        "test": {method: evaluate(test, method, taus[method]) for method in METHODS},
    }
    tau_info = {"tau": taus["bert_mini"], "score": "sigmoid(logit)", "keep_if": "score >= tau",
                "criterion": f"max F{FILTER_BETA:g} on val", "max_len": FILTER_MAX_LEN}
    (model_dir / "tau.json").write_text(json.dumps(tau_info, indent=2), encoding="utf-8")
    val.to_parquet(output_dir / "predictions_val.parquet", index=False)
    test.to_parquet(output_dir / "predictions_test.parquet", index=False)
    plot_pr_curves(test, output_dir / "pr_curves.png")
    plot_loss(log, output_dir / "loss_curve.png")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print_summary(metrics)
    return metrics


def print_summary(metrics: dict) -> None:
    """Test results of every method, one line each."""
    columns = ("precision", "recall", "f1", "f2", "roc_auc", "pr_auc", "pct_kept")
    print(f"\n{'test':<24}{'tau':>9}" + "".join(f"{c:>11}" for c in columns))
    for method, name in METHODS.items():
        row = metrics["test"][method]
        print(f"{name:<24}{metrics['tau'][method]:>9.3f}" + "".join(f"{row[c]:>11.3f}" for c in columns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-dir", type=Path, default=PAIRS_DIR)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: runs/filter, or runs/filter_smoke with --limit")
    parser.add_argument("--epochs", type=int, default=FILTER_EPOCHS)
    parser.add_argument("--limit", type=int, default=None, help="quick test on N pairs per split")
    parser.add_argument("--force", action="store_true", help="retrain even if metrics.json exists")
    args = parser.parse_args()
    default_dir = FILTER_OUTPUT_DIR if args.limit is None else FILTER_SMOKE_DIR
    main(args.pairs_dir, args.output_dir or default_dir, args.epochs, args.limit, args.force)
