from flask import Flask, render_template, request, jsonify
from flask import Response, stream_with_context

import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

from utils import extract_text

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

vectorstore = None
llm = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    global vectorstore, llm

    files = request.files.getlist("files")
    model_name = request.form.get("model")

    if not files:
        return jsonify({"error": "No files selected"}), 400

    documents = []

    for file in files:
        if file.filename == "":
            continue

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        text = extract_text(file_path)

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": file.filename}
                )
            )

    if not documents:
        return jsonify({
            "error": "Files uploaded, but NO TEXT could be extracted"
        }), 400

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    split_docs = splitter.split_documents(documents)

    if len(split_docs) == 0:
        return jsonify({
            "error": "Text found, but chunking failed"
        }), 400

    embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


    vectorstore = FAISS.from_documents(split_docs, embeddings)

    llm = OllamaLLM(
        model=model_name,
        temperature=0.3
    )

    print(f"[INFO] Indexed {len(split_docs)} chunks")

    return jsonify({
        "status": "Upload successful",
        "files": len(documents),
        "chunks": len(split_docs)
    })


@app.route("/chat", methods=["POST"])
def chat():
    if vectorstore is None or llm is None:
        return jsonify({"answer": "⚠️ Please upload documents first."})

    user_input = request.json.get("message", "").strip()
    if not user_input:
        return jsonify({"answer": "⚠️ Empty question."})

    docs = vectorstore.similarity_search(user_input, k=4)

    if not docs:
        return jsonify({"answer": "❌ No relevant information found."})

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer strictly using the context below.
If not found, say "I don't know".

Context:
{context}

Question:
{user_input}

Answer:
"""

    def generate():
        for chunk in llm.stream(prompt):
            text = chunk.content if hasattr(chunk, "content") else str(chunk)
            yield f"data:{text}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream"
    )




if __name__ == "__main__":
    app.run(debug=True)
