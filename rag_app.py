import uuid
import chromadb
import ollama
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_WORDS = 80  # characters (not tokens) - say this honestly in the interview
OVERLAP_WORDS = 20
TOP_K = 5
LLM = "llama3.2"

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_text(pdf_file):
    """Return a list of (page_number, text)."""
    reader = PdfReader(pdf_file)
    return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]


def chunk_pages(pages):
    chunks, metas = [], []
    for page_no, text in pages:
        words = text.split()
        step = CHUNK_WORDS - OVERLAP_WORDS
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + CHUNK_WORDS])
            if piece:
                chunks.append(piece)
                metas.append({"page": page_no})
    return chunks, metas

def build_index(pdf_file, embedder):
    pages = extract_text(pdf_file)
    chunks, metas = chunk_pages(pages)
    client = chromadb.Client()  # in-memory
    col = client.create_collection(
        name=f"pdf_{uuid.uuid4().hex[:8]}",
        metadata={"hnsw:space": "cosine"},
    )
    embeddings = embedder.encode(chunks).tolist()
    col.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=metas,
    )
    return col


def retrieve(col, embedder, question):
    q_emb = embedder.encode([question]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=TOP_K)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def answer(question, hits):
    context = "\n\n".join(f"[Page {m['page']}] {doc}" for doc, m in hits)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, reply exactly: "
        "\"Not found in the document.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    resp = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return resp["message"]["content"]


# ---------------- UI ----------------
st.title("Chat with your PDF")
embedder = load_embedder()

uploaded = st.file_uploader("Upload a PDF", type="pdf")
if uploaded and st.session_state.get("file_name") != uploaded.name:
    with st.spinner("Reading and indexing..."):
        st.session_state.col = build_index(uploaded, embedder)
        st.session_state.file_name = uploaded.name
    st.success("Ready. Ask a question.")

question = st.text_input("Your question")
if question and "col" in st.session_state:
    hits = retrieve(st.session_state.col, embedder, question)
    with st.spinner("Thinking..."):
        st.write(answer(question, hits))
    with st.expander("Top-5 source chunks"):
        for doc, m in hits:
            st.markdown(f"**Page {m['page']}**")
            st.write(doc)
