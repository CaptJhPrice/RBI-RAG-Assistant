import chromadb

client = chromadb.PersistentClient(
    path="chroma_db_v2"
)

collection = client.get_collection(
    "pdf_collection"
)

results = collection.get(
    where={
        "source":
        "Digital Payments – E-mandate Framework, 2026.pdf"
    },
    limit=5
)

print("Found:", len(results["documents"]))

for metadata in results["metadatas"]:
    print(metadata)