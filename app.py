from sentence_transformers import SentenceTransformer
import chromadb
import requests

DB_FOLDER = "chroma_db_v2"
COLLECTION_NAME = "pdf_collection"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "phi3:mini"


def initialize():

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    return embedding_model, collection

def get_all_sources(collection):

    results = collection.get(
        include=["metadatas"]
    )

    sources = set()

    for metadata in results["metadatas"]:

        sources.add(
            metadata["source"]
        )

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

def is_summary_query(query):

    query = query.lower()

    summary_keywords = [
        "summarize",
        "summary",
        "overview",
        "explain this document",
        "what is this document about",
        "brief of",
        "describe the document"
    ]

    return any(
        keyword in query
        for keyword in summary_keywords
    )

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

    print("\nDistances:")
    print(distances)

    best_distance = distances[0]

    RELEVANCE_THRESHOLD = 0.75

    if best_distance > RELEVANCE_THRESHOLD:

        return None, None

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []
    sources = []

    current_length = 0
    MAX_CONTEXT_CHARS = 2500

    for doc, metadata in zip(
        documents,
        metadatas
    ):

        if current_length + len(doc) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(doc)

        current_length += len(doc)

        sources.append(
            (
                metadata["source"],
                metadata["page"]
            )
        )

    context = "\n\n".join(
        context_parts
    )

    print(
        f"\nFinal Context Length: {len(context)}"
    )

    print("\n" + "=" * 80)
    print("RETRIEVED CONTEXT")
    print("=" * 80)
    print(context)
    print("=" * 80)

    return context, sources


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

If the context does not contain enough information, clearly state that.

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

        print("\nPrompt Length:", len(prompt))
        print("Model:", LLM_MODEL)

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

            print("\n========================")
            print("OLLAMA ERROR RESPONSE")
            print("========================")
            print(response.text)

            return f"""
HTTP {response.status_code}

{response.text}
"""

        return response.json()["response"]

    except Exception as e:

        return f"ERROR: {str(e)}"


def main():

    embedding_model, collection = initialize()

    all_sources = get_all_sources(
        collection
    )

    print(
        f"Loaded {len(all_sources)} document names"
    )

    print("\nRAG System Ready")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("Question: ")

        if query.lower() == "exit":
            break

        detected_document = detect_document(
            query,
            all_sources
        )

        summary_mode = is_summary_query(
            query
        )

        if summary_mode:

            print(
                "\nQuery Type: SUMMARY"
            )

        else:

            print(
                "\nQuery Type: FACT"
            )

        if detected_document:

            print(
                f"\nDetected document:\n{detected_document}"
            )

        context, sources = retrieve_context(
            query,
            embedding_model,
            collection,
            detected_document,
            summary_mode
        )

        if context is None:

            print(
                "\nAnswer:\n"
                "I could not find this information in the document collection."
            )

            print("\nNo relevant sources found.")

            print("\n" + "=" * 80 + "\n")

            continue

        print("\nContext Preview:")
        print("=" * 80)
        print(context[:3000])
        print("=" * 80)

        answer = generate_answer(
            query,
            context,
            summary_mode
        )

        print("\nAnswer:\n")
        print(answer)

        unique_sources = []

        seen = set()

        for source, page in sources:

            key = (source, page)

            if key not in seen:

                seen.add(key)

                unique_sources.append(key)

        print("\nSources:\n")

        for source, page in unique_sources:

            print(
                f"- {source} (Page {page})"
            )

        print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()