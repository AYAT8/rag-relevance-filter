import time
import faiss
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"

INDEX_PATH = DATA_DIR / "faiss.index"
METADATA_PATH = DATA_DIR / "chunks.parquet"


# Même modèle que celui utilisé pour construire faiss.index
MODEL_NAME = "BAAI/bge-small-en-v1.5"


if not INDEX_PATH.exists():
    raise FileNotFoundError(
        f"Index FAISS introuvable : {INDEX_PATH}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Fichier metadata introuvable : {METADATA_PATH}"
    )


print("Chargement du modèle :", MODEL_NAME)

model = SentenceTransformer(MODEL_NAME)

model_dimension = model.get_sentence_embedding_dimension()

print("Dimension du modèle :", model_dimension)


print("Chargement de l'index FAISS...")

index = faiss.read_index(str(INDEX_PATH))

print("Index chargé avec succès.")
print("Nombre de vecteurs :", index.ntotal)
print("Dimension de l'index :", index.d)


metadata = pd.read_parquet(METADATA_PATH).to_dict("records")


if index.ntotal != len(metadata):
    raise ValueError(
        "Incohérence entre FAISS et les métadonnées : "
        f"{index.ntotal} vecteurs contre "
        f"{len(metadata)} métadonnées."
    )

if model_dimension != index.d:
    raise ValueError(
        "\nDimensions incompatibles !\n"
        f"Dimension du modèle : {model_dimension}\n"
        f"Dimension de FAISS : {index.d}\n\n"
        "Utilise le modèle exact ayant servi à construire "
        "cet index, ou reconstruis l'index avec le modèle actuel."
    )


def retrieve(question, top_k=5):

    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    if index.ntotal == 0:
        return {
            "results": [],
            "search_time_seconds": 0.0
        }

    k = min(top_k, index.ntotal)

    start_time = time.perf_counter()

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            f"Dimension question : {query_embedding.shape[1]}, "
            f"dimension FAISS : {index.d}"
        )

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = metadata[int(idx)].copy()

        chunk["similarity_score"] = float(score)

        results.append(chunk)

    search_time = time.perf_counter() - start_time

    return {
        "results": results,
        "search_time_seconds": search_time
    }


if __name__ == "__main__":

    question = "What is machine learning?"

    print("\n========== TEST RETRIEVAL ==========")
    print("Question :", question)

    output = retrieve(question, top_k=5)

    print("\nNombre de résultats :", len(output["results"]))

    for i, chunk in enumerate(output["results"], 1):

        print(f"\n========== CHUNK {i} ==========")

        print("ID :", chunk.get("chunk_id"))
        print("Titre :", chunk.get("title"))
        print("Source :", chunk.get("source"))
        print("Score :", chunk.get("similarity_score"))

        print(
            "Texte :",
            chunk.get("text", "")[:300]
        )

    print(
        "\nTemps de recherche :",
        round(output["search_time_seconds"], 4),
        "secondes"
    )
