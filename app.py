import os

import faiss
import pymupdf
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 800
OVERLAP = 100
TOP_K = 5

st.set_page_config(page_title="PDF Q&A Assistant")
st.title("PDF Question-Answering Assistant")
st.caption(
    "Upload a text-based PDF and ask questions. "
    "Answers come only from the document, with page citations."
)


# ---------- helpers ----------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def read_pdf(data):
    doc = pymupdf.open(stream=data, filetype="pdf")
    return [{"page": n, "text": p.get_text()} for n, p in enumerate(doc, start=1)]


def make_chunks(pages):
    chunks = []
    for p in pages:
        text = p["text"].replace("\n", " ")
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if len(piece) > 50:
                chunks.append({"page": p["page"], "text": piece})
            start += CHUNK_SIZE - OVERLAP
    return chunks


def build_index(chunks, embedder):
    emb = embedder.encode(
        [c["text"] for c in chunks], normalize_embeddings=True
    ).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def answer_question(question, embedder, client, model):
    q = embedder.encode([question], normalize_embeddings=True).astype("float32")
    _, ids = st.session_state.index.search(q, TOP_K)
    hits = [st.session_state.chunks[i] for i in ids[0]]
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in hits)
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the document."
Mention the page numbers you used.

Context:
{context}

Question: {question}"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text, hits


def show_sources(hits):
    with st.expander("Sources used"):
        pages = sorted({c["page"] for c in hits})
        st.write("Pages:", ", ".join(str(p) for p in pages))
        for c in hits:
            st.markdown(f"**Page {c['page']}**")
            st.caption(c["text"][:300] + "...")


# ---------- sidebar: API key and model ----------
api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY")

with st.sidebar:
    st.header("Settings")
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password")
    model_name = st.text_input("Gemini model", value="gemini-3.1-flash-lite")
    st.caption("If you get a 404 error, change the model name to a current one.")

# ---------- upload and index the PDF ----------
uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to get started.")
    st.stop()

embedder = load_embedder()
file_id = (uploaded.name, uploaded.size)

if st.session_state.get("file_id") != file_id:
    with st.spinner("Reading and indexing the PDF..."):
        pages = read_pdf(uploaded.getvalue())
        chunks = make_chunks(pages)
        if not chunks:
            st.error(
                "No text found. This PDF may be a scan (images of text). "
                "Please upload a text-based PDF."
            )
            st.stop()
        st.session_state.index = build_index(chunks, embedder)
        st.session_state.chunks = chunks
        st.session_state.n_pages = len(pages)
        st.session_state.file_id = file_id
        st.session_state.history = []

st.success(
    f"Ready: {st.session_state.n_pages} pages, "
    f"{len(st.session_state.chunks)} chunks indexed."
)

# ---------- chat ----------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask a question about your PDF")

if question:
    if not api_key:
        st.warning("Please enter your Gemini API key in the sidebar.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.history.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            client = genai.Client(api_key=api_key)
            with st.spinner("Thinking..."):
                answer, hits = answer_question(question, embedder, client, model_name)
            st.markdown(answer)
            show_sources(hits)
            st.session_state.history.append(
                {"role": "assistant", "content": answer, "sources": hits}
            )
        except Exception as e:
            st.error(f"Something went wrong: {str(e)[:300]}")
