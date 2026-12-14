import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY est absente du fichier .env")

client = genai.Client(api_key=API_KEY)


def generate_answer(question, chunks):

    if not chunks:
        return "I could not find enough information in the documents to answer this question."

    context = ""

    for i, chunk in enumerate(chunks, start=1):

        text = chunk.get("text", "")
        title = chunk.get("title", "Document sans titre")
        source = chunk.get("source", "Source inconnue")
        url = chunk.get("url", "")

        context += f"""
        [Document {i}]
        Titre : {title}
        Source : {source}
        URL : {url}
        Contenu : {text}
        """

    prompt = f"""
Tu es un assistant spécialisé dans les domaines de
l'intelligence artificielle, du Machine Learning,
du Deep Learning et de la programmation.

Tu dois répondre à la question en utilisant EXCLUSIVEMENT
les informations présentes dans le contexte documentaire.

QUESTION :
{question}

CONTEXTE DOCUMENTAIRE :
{context}

INSTRUCTIONS :
1. Utilise uniquement les informations du contexte.
2. Ne fabrique aucune information.
3. Si le contexte ne permet pas de répondre, indique-le clairement.
4. Donne une réponse claire, structurée et pédagogique.
5. Cite les documents utilisés avec leur numéro [Document 1],
   [Document 2], etc.
6. Réponds toujours en anglais, même si ces instructions sont en français.

RÉPONSE :
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
