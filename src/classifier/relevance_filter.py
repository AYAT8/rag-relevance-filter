from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "bert_mini" / "final model"

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.eval()

# Seuil choisi sur 30 questions de validation : garde environ 80 % des chunks utiles
THRESHOLD = 0.90


def predict_relevance(question, chunk):
    """
    Retourne :
        label : 1 (pertinent) ou 0 (non pertinent)
        score : probabilité de pertinence
    """

    inputs = tokenizer(
        question,
        chunk,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    score = probabilities[0][1].item()
    label = 1 if score >= THRESHOLD else 0

    return label, score


def filter_chunks(question, chunks):
    relevant_chunks = []

    for i, chunk in enumerate(chunks):

        if isinstance(chunk, str):
            chunk_text = chunk
        elif isinstance(chunk, dict):
            chunk_text = chunk.get("text", "")
        else:
            continue

        if not chunk_text or not chunk_text.strip():
            continue

        label, score = predict_relevance(question, chunk_text)

        print(f"\nChunk {i + 1}")
        print("Label :", label)
        print("Score :", score)
        print("Texte :", chunk_text[:200])

        if label == 1:
            relevant_chunks.append({
                "text": chunk_text,
                "score": score
            })

    print("\nTotal chunks :", len(chunks))
    print("Chunks pertinents :", len(relevant_chunks))

    return relevant_chunks
