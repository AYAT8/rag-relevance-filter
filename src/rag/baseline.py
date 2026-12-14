"""RAG classique, sans filtre : Question -> FAISS -> Gemini.

Version de référence pour mesurer l'effet de BERT-mini : même recherche, même prompt et
même modèle Gemini que relerag.py, mais tous les chunks trouvés sont transmis.
"""

import sys

from src.retrieval.retriever import retrieve
from src.rag.gemini_client import generate_answer


def ask_baseline(question, top_k=15):

    retrieval_output = retrieve(question, top_k=top_k)
    retrieved_chunks = retrieval_output["results"]

    # Pas de filtrage. Seul le texte est transmis, comme après filter_chunks,
    # pour que les deux versions ne diffèrent que par le choix des chunks.
    context_chunks = [{"text": chunk["text"]} for chunk in retrieved_chunks]

    answer = generate_answer(question, context_chunks)

    return {
        "question": question,
        "retrieved_chunks": retrieved_chunks,
        "search_time": retrieval_output["search_time_seconds"],
        "answer": answer
    }


if __name__ == "__main__":

    question = " ".join(sys.argv[1:]) or "What is overfitting?"
    result = ask_baseline(question)

    print("\nQuestion :", question)
    print("Chunks transmis :", len(result["retrieved_chunks"]))
    print("\nRéponse :\n", result["answer"])
