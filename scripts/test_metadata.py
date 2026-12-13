import chromadb

client = chromadb.PersistentClient(
    path="chroma_db_v2"
)

collection = client.get_collection(
    "pdf_collection"
)

results = collection.get(
    limit=5
)

for metadata in results["metadatas"]:
    print(metadata)