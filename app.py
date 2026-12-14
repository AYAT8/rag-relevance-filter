
import streamlit as st
import traceback
from src.rag.baseline import ask_baseline
from src.rag.relerag import ask_relerag

st.set_page_config(
    page_title="ReleRAG",
    layout="wide"
)


def show_result(title, ask, question, chunks_key, chunks_title):
    st.markdown(f"## {title}")

    with st.spinner("Searching and generating the answer..."):

        # Une erreur d'une version (ex. Gemini surchargé) n'empêche pas l'autre de s'afficher.
        try:
            result = ask(question)

        except Exception as e:
            st.error(f"Error: {repr(e)}")
            with st.expander("Error details"):
                st.code(traceback.format_exc())
            return

    chunks = result[chunks_key]
    words = sum(len(chunk["text"].split()) for chunk in chunks)

    st.caption(f"{len(chunks)} chunks sent to Gemini ({words} words)")
    st.write(result["answer"])

    with st.expander(f"{chunks_title} ({len(chunks)})"):
        for i, chunk in enumerate(chunks, 1):
            st.write(f"### Chunk {i}")
            st.write(chunk.get("text", ""))


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;700&display=swap');
    .app-header { text-align: center; padding-bottom: 2rem; }
    .app-header div { font-family: 'Poppins', 'Segoe UI', sans-serif; }
    .app-title { font-size: 3.6rem; font-weight: 700; letter-spacing: -0.04em; line-height: 1.2; }
    .app-subtitle { font-size: 1.1rem; opacity: 0.65; }
    .stTextArea label p { font-size: 1.35rem; font-weight: 600; }
    .stTextArea textarea { font-size: 1.1rem; }
    .stButton button { padding: 0.7rem 1.8rem; }
    .stButton button p { font-size: 1.15rem; font-weight: 600; }
    </style>
    <div class="app-header">
        <div class="app-title">ReleRAG</div>
        <div class="app-subtitle">Intelligent Chunk Relevance Filtering for RAG</div>
    </div>
    """,
    unsafe_allow_html=True
)

question = st.text_area(
    "Ask your question:",
    placeholder="Example: What is BERT and how does it work?"
)

if st.button("Send question"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        left, right = st.columns(2, gap="large")

        with left:
            show_result(
                "Without filter", ask_baseline, question,
                "retrieved_chunks", "Chunks retrieved by FAISS"
            )

        with right:
            show_result(
                "With BERT-mini", ask_relerag, question,
                "relevant_chunks", "Chunks kept by BERT-mini"
            )
