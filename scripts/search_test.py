from sentence_transformers import SentenceTransformer
import chromadb


DB_FOLDER = "chroma_db"


def main():

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    collection = client.get_collection(
        "pdf_collection"
    )

    while True:

        query = input("\nQuestion: ")

        if query.lower() == "exit":
            break

        query_embedding = model.encode(
            query
        ).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        documents = results["documents"][0]
        sources = results["metadatas"][0]

        print("\nTop Results:\n")

        for i, (doc, source) in enumerate(
            zip(documents, sources),
            start=1
        ):

            print("=" * 80)

            print(f"Result {i}")
            print(f"Source: {source['source']}")

            print()

            print(doc[:1000])

            print("\n")


if __name__ == "__main__":
    main()