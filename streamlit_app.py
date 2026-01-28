import time
import streamlit as st
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.documents import Document

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Chat With Multiple PDFs",
    layout="wide",
)

# -------------------------------------------------
# Session state
# -------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "warmed_models" not in st.session_state:
    st.session_state.warmed_models = set()

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.title("📄 Your Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

process_btn = st.sidebar.button("Process Documents")

st.sidebar.divider()

mode = st.sidebar.radio(
    "⚡ Model Mode",
    ["Fast", "Balanced", "Accurate"],
)

st.sidebar.caption("💻 Optimized for i7-1255U · 16 GB RAM")

# -------------------------------------------------
# Helper: normalize question (grammar / typos safe)
# -------------------------------------------------
def normalize_question(q: str) -> str:
    return " ".join(q.lower().strip().split())

# -------------------------------------------------
# Helper: model warm-up
# -------------------------------------------------
def warm_up_model(model_name: str):
    if model_name in st.session_state.warmed_models:
        return
    try:
        llm = OllamaLLM(model=model_name)
        llm.invoke("Say OK")
        st.session_state.warmed_models.add(model_name)
    except Exception:
        pass

# -------------------------------------------------
# Helper: extract PDF text with metadata
# -------------------------------------------------
def extract_text_from_pdfs(files):
    docs = []
    for file in files:
        reader = PdfReader(file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file.name,
                            "page": page_num
                        }
                    )
                )
    return docs

# -------------------------------------------------
# Process PDFs
# -------------------------------------------------
if process_btn:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Indexing documents…"):
            raw_docs = extract_text_from_pdfs(uploaded_files)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=600,
                chunk_overlap=100
            )

            split_docs = []
            for doc in raw_docs:
                for chunk in splitter.split_text(doc.page_content):
                    split_docs.append(
                        Document(
                            page_content=chunk,
                            metadata=doc.metadata
                        )
                    )

            embeddings = OllamaEmbeddings(
                model="nomic-embed-text"
            )

            st.session_state.vectorstore = FAISS.from_documents(
                split_docs, embeddings
            )

        st.sidebar.success(f"Indexed {len(split_docs)} chunks")

# -------------------------------------------------
# Model selection (hardware-aware)
# -------------------------------------------------
if mode == "Fast":
    MODEL_NAME = "gemma:2b"
    K = 2
elif mode == "Balanced":
    MODEL_NAME = "phi3:mini"
    K = 3
else:
    MODEL_NAME = "llama3"
    K = 4

# -------------------------------------------------
# Warm-up model (once)
# -------------------------------------------------
with st.sidebar:
    with st.spinner(f"⚡ Warming up {MODEL_NAME}..."):
        warm_up_model(MODEL_NAME)

# -------------------------------------------------
# Main UI
# -------------------------------------------------
st.title("Chat with multiple PDFs")
st.write("Answers are generated **only** from your uploaded documents.")

for role, msg in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(msg)

question = st.chat_input("Ask a question about your documents…")

# -------------------------------------------------
# Handle question
# -------------------------------------------------
if question:
    if st.session_state.vectorstore is None:
        st.warning("Please upload and process documents first.")
    else:
        st.chat_message("user").write(question)
        st.session_state.chat_history.append(("user", question))

        start_time = time.time()

        with st.chat_message("assistant"):
            thinking = st.empty()
            thinking.markdown("🧠 *Thinking…*")

            normalized_q = normalize_question(question)

            docs = st.session_state.vectorstore.similarity_search(
                normalized_q, k=K
            )

            context = "\n\n".join(doc.page_content for doc in docs)

            prompt = f"""
You are a document-grounded assistant.

Rules:
- Use ONLY the information below.
- Do NOT use outside knowledge.
- If the answer is NOT found:
  - Start with exactly: NO_ANSWER
  - Politely say the information is not available in the uploaded documents.
  - Suggest asking something related to the PDFs.
  - Do NOT mention technical terms.

Information:
{context}

Question:
{question}

Answer:
"""

            llm = OllamaLLM(
                model=MODEL_NAME,
                temperature=0.3
            )

            response_box = st.empty()
            full_answer = ""

            for chunk in llm.stream(prompt):
                token = chunk.content if hasattr(chunk, "content") else str(chunk)
                full_answer += token
                response_box.markdown(full_answer)

        elapsed = time.time() - start_time

        # -------------------------------
        # NO_ANSWER handling
        # -------------------------------
        is_no_answer = full_answer.strip().startswith("NO_ANSWER")

        if is_no_answer:
            full_answer = full_answer.replace("NO_ANSWER", "").strip()
            response_box.markdown(full_answer)

        st.caption(
            f"⏱️ {elapsed:.2f}s | Mode: {mode} | Model: {MODEL_NAME}"
        )

        # -------------------------------
        # Show sources ONLY if grounded
        # -------------------------------
        if not is_no_answer:
            sources = set()
            for doc in docs:
                src = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "?")
                sources.add(f"{src} — page {page}")

            if sources:
                st.markdown("### 🔖 Sources")
                for s in sorted(sources):
                    st.markdown(f"- 📄 {s}")

        st.session_state.chat_history.append(("assistant", full_answer))
