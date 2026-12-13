import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
import requests

# ==================================================
# CONFIG
# ==================================================

DB_FOLDER = "chroma_db_v2"
COLLECTION_NAME = "pdf_collection"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "phi3:mini"

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="RBI RAG Assistant",
    page_icon="📚",
    layout="wide"
)

# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def initialize():

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    return embedding_model, collection

# ==================================================
# DOCUMENT UTILITIES
# ==================================================

@st.cache_resource
def get_all_sources():

    _, collection = initialize()

    results = collection.get(
        include=["metadatas"]
    )

    sources = set()

    for metadata in results["metadatas"]:
        sources.add(metadata["source"])

    return sorted(list(sources))

def detect_document(query, sources):

    query_lower = query.lower()

    for source in sources:

        source_lower = (
            source
            .replace(".pdf", "")
            .lower()
        )

        words = source_lower.split()

        matches = 0

        for word in words:

            if len(word) < 4:
                continue

            if word in query_lower:
                matches += 1

        if matches >= 3:
            return source

    return None

# ==================================================
# QUERY TYPE DETECTION
# ==================================================

def is_summary_query(query):

    query = query.lower()

    summary_keywords = [
        "summarize",
        "summary",
        "overview",
        "what is this document about",
        "brief of",
        "describe the document"
    ]

    return any(
        keyword in query
        for keyword in summary_keywords
    )

# ==================================================
# RETRIEVAL
# ==================================================

def retrieve_context(
    query,
    embedding_model,
    collection,
    detected_document=None,
    summary_mode=False
):

    if summary_mode:
        top_k = 4
    else:
        top_k = 3

    max_context_chars = 2500

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    if detected_document:

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={
                "source": detected_document
            },
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

    else:

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

    distances = results["distances"][0]

    best_distance = distances[0]

    RELEVANCE_THRESHOLD = 0.75

    if best_distance > RELEVANCE_THRESHOLD:
        return None, None, None

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []
    sources = []

    current_length = 0

    for doc, metadata in zip(
        documents,
        metadatas
    ):

        if current_length + len(doc) > max_context_chars:
            break

        context_parts.append(doc)

        current_length += len(doc)

        sources.append(
            (
                metadata["source"],
                metadata["page"]
            )
        )

    context = "\n\n".join(context_parts)

    print("\n" + "=" * 80)
    print("RETRIEVED CONTEXT")
    print("=" * 80)
    print(context)
    print("=" * 80)

    return context, sources, distances

# ==================================================
# GENERATION
# ==================================================

def generate_answer(
    query,
    context,
    summary_mode=False
):

    if summary_mode:

        prompt = f"""
You are summarizing an RBI document.

Provide:

1. Purpose of the document
2. Applicability / Scope
3. Key provisions
4. Important compliance requirements
5. Key takeaways

Use ONLY the provided context.

Context:

{context}

Question:

{query}
"""

    else:

        prompt = f"""
You are answering questions using RBI documents.

Rules:

1. Answer ONLY from the provided context.
2. Do NOT use outside knowledge.
3. If the answer is not explicitly present, say:

"I could not find this information in the document collection."

4. Quote the relevant conditions, requirements, limits, exceptions, or criteria exactly when possible.
5. Give a complete answer, not a short paraphrase.

Context:

{context}

Question:

{query}

Answer:
"""

    try:

        print("\nPrompt Length:")
        print(len(prompt))

        print("\nModel:")
        print(LLM_MODEL)

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=300
        )

        if response.status_code != 200:

            print("\n======================")
            print("OLLAMA ERROR RESPONSE")
            print("======================")
            print(response.text)

            return f"""
HTTP {response.status_code}

{response.text}
"""

        return response.json()["response"]

    except Exception as e:

        return f"ERROR: {str(e)}"

# ==================================================
# UI
# ==================================================

st.title("📚 RBI RAG Assistant")

embedding_model, collection = initialize()
all_sources = get_all_sources()

query = st.text_input(
    "Ask a question about RBI documents"
)

if st.button("Ask"):

    if query.strip():

        with st.spinner("Searching documents..."):

            summary_mode = is_summary_query(
                query
            )

            detected_document = detect_document(
                query,
                all_sources
            )

            context, sources, distances = retrieve_context(
                query,
                embedding_model,
                collection,
                detected_document,
                summary_mode
            )

        if context is None:

            st.error(
                "I could not find this information in the document collection."
            )

        else:

            answer = generate_answer(
                query,
                context,
                summary_mode
            )

            st.subheader("Answer")

            st.write(answer)

            st.subheader("Sources")

            unique_sources = []

            seen = set()

            for source, page in sources:

                key = (source, page)

                if key not in seen:
                    seen.add(key)
                    unique_sources.append(key)

            for source, page in unique_sources:

                st.write(
                    f"• {source} (Page {page})"
                )

            with st.expander(
                "Debug Information"
            ):

                st.write(
                    "Detected Document:",
                    detected_document
                )

                st.write(
                    "Summary Mode:",
                    summary_mode
                )

                st.write(
                    "Distances:",
                    distances
                )