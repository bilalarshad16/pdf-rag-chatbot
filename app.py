import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="PDF Chatbot using RAG",
    page_icon="📄",
    layout="wide"
)


# -----------------------------
# Load Embedding Model
# -----------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------------
# Load LLM Model
# -----------------------------
@st.cache_resource
def load_llm():
    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return tokenizer, model


# -----------------------------
# Generate Answer
# -----------------------------
def generate_answer(prompt, tokenizer, model):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        min_new_tokens=40,
        do_sample=False,
        num_beams=4,
        length_penalty=1.5,
        early_stopping=True 
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# -----------------------------
# Build Prompt
# -----------------------------
def build_prompt(context, question):
    return f"""
You are a helpful AI assistant.

Use only the PDF context below to answer the question.

Instructions:
- Give a clear and complete answer.
- Do not answer in one word.
- Explain the answer in 2 to 4 sentences.
- If the answer is not found in the PDF context, say:
"I don't know based on the provided PDF."

PDF Context:
{context}

Question:
{question}

Answer in complete sentences:
"""


# -----------------------------
# Format Retrieved Documents
# -----------------------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# -----------------------------
# Create Source Citations
# -----------------------------
def get_sources(docs):
    sources = []

    for doc in docs:
        source = doc.metadata.get("source", "Uploaded PDF")
        page = doc.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page = page + 1

        sources.append({
            "source": os.path.basename(source),
            "page": page
        })

    # Remove duplicate source/page pairs
    unique_sources = []
    seen = set()

    for item in sources:
        key = (item["source"], item["page"])
        if key not in seen:
            seen.add(key)
            unique_sources.append(item)

    return unique_sources


# -----------------------------
# Process Uploaded PDF
# -----------------------------
def process_pdf(uploaded_file):
    # Save uploaded PDF temporarily because PyPDFLoader needs a file path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_pdf_path = temp_file.name

    loader = PyPDFLoader(temp_pdf_path)
    documents = loader.load()

    # Add original uploaded file name to metadata
    for doc in documents:
        doc.metadata["source"] = uploaded_file.name

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store, len(documents), len(chunks)


# -----------------------------
# Main App UI
# -----------------------------
st.title("📄 PDF Chatbot using RAG")
st.write(
    "Upload a PDF, ask questions, and get answers based only on the document content."
)

with st.sidebar:
    st.header("Project Info")
    st.write("**Version:** Single PDF RAG Chatbot")
    st.write("**Features:** PDF upload, semantic search, answer generation, source citations")
    st.write("**Tech Stack:** Streamlit, LangChain, FAISS, Hugging Face")

uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)

if uploaded_file is not None:
    if "vector_store" not in st.session_state or st.session_state.get("uploaded_file_name") != uploaded_file.name:
        with st.spinner("Processing PDF..."):
            vector_store, total_pages, total_chunks = process_pdf(uploaded_file)

            st.session_state.vector_store = vector_store
            st.session_state.total_pages = total_pages
            st.session_state.total_chunks = total_chunks
            st.session_state.uploaded_file_name = uploaded_file.name

        st.success("PDF processed successfully.")

    st.info(
        f"Uploaded file: **{st.session_state.uploaded_file_name}** | "
        f"Pages: **{st.session_state.total_pages}** | "
        f"Chunks: **{st.session_state.total_chunks}**"
    )

    question = st.text_input(
        "Ask a question from the PDF",
        placeholder="Example: What is this document about?"
    )

    if st.button("Get Answer"):
        if question.strip() == "":
            st.warning("Please enter a question.")
        else:
            tokenizer, model = load_llm()

            with st.spinner("Searching PDF and generating answer..."):
                retrieved_docs = st.session_state.vector_store.similarity_search(
                    question,
                    k=5
                )

                context = format_docs(retrieved_docs)
                prompt = build_prompt(context, question)
                answer = generate_answer(prompt, tokenizer, model)
                sources = get_sources(retrieved_docs)

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Sources")
            for i, source in enumerate(sources, start=1):
                st.write(
                    f"{i}. **{source['source']}** — Page **{source['page']}**"
                )

            with st.expander("View retrieved context"):
                for i, doc in enumerate(retrieved_docs, start=1):
                    page = doc.metadata.get("page", "Unknown")
                    if isinstance(page, int):
                        page = page + 1

                    st.markdown(f"**Chunk {i} — Page {page}**")
                    st.write(doc.page_content)
                    st.divider()

else:
    st.warning("Please upload a PDF file to start.")