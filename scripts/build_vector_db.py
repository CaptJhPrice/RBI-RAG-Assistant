from pathlib import Path
import fitz
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import chromadb


PDF_FOLDER = Path("data/pdfs")
DB_FOLDER = "chroma_db"


def extract_pdf_text(pdf_path):

    text = ""

    try:
        doc = fitz.open(pdf_path)

        for page in doc:
            text += page.get_text()

        doc.close()

    except Exception as e:
        print(f"Error reading {pdf_path.name}: {e}")

    return text


def load_documents():

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    documents = []

    for pdf_file in tqdm(pdf_files, desc="Loading PDFs"):

        text = extract_pdf_text(pdf_file)

        documents.append(
            {
                "source": pdf_file.name,
                "text": text
            }
        )

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for doc in documents:

        split_chunks = splitter.split_text(doc["text"])

        for chunk in split_chunks:

            chunks.append(
                {
                    "source": doc["source"],
                    "text": chunk
                }
            )

    return chunks


def main():

    print("\nLoading embedding model...\n")

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    docs = load_documents()

    chunks = create_chunks(docs)

    print(f"\nChunks created: {len(chunks)}")

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    try:
        client.delete_collection("pdf_collection")
    except:
        pass

    collection = client.create_collection(
        name="pdf_collection"
    )

    batch_size = 100

    for start in tqdm(
        range(0, len(chunks), batch_size),
        desc="Creating embeddings"
    ):

        end = start + batch_size

        batch = chunks[start:end]

        texts = [c["text"] for c in batch]

        embeddings = model.encode(
            texts,
            show_progress_bar=False
        ).tolist()

        ids = [
            f"chunk_{i}"
            for i in range(start, start + len(batch))
        ]

        metadatas = [
            {"source": c["source"]}
            for c in batch
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    print("\nVector database created successfully")


if __name__ == "__main__":
    main()