from pathlib import Path
import fitz
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb


PDF_FOLDER = Path("data/pdfs")
DB_FOLDER = "chroma_db_v2"


def extract_pdf_pages(pdf_path):

    pages = []

    try:

        doc = fitz.open(pdf_path)

        for page_num in range(len(doc)):

            page = doc[page_num]

            text = page.get_text()

            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_num + 1,
                    "text": text
                }
            )

        doc.close()

    except Exception as e:

        print(
            f"Error reading {pdf_path.name}: {e}"
        )

    return pages


def load_documents():

    pdf_files = list(
        PDF_FOLDER.glob("*.pdf")
    )

    documents = []

    for pdf_file in tqdm(
        pdf_files,
        desc="Loading PDFs"
    ):

        pages = extract_pdf_pages(
            pdf_file
        )

        documents.extend(
            pages
        )

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for doc in documents:

        split_chunks = splitter.split_text(
            doc["text"]
        )

        for chunk in split_chunks:

            chunks.append(
                {
                    "source": doc["source"],
                    "page": doc["page"],
                    "text": chunk
                }
            )

    return chunks


def main():

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    docs = load_documents()

    chunks = create_chunks(
        docs
    )

    print(
        f"\nTotal chunks: {len(chunks)}"
    )

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    try:

        client.delete_collection(
            "pdf_collection"
        )

    except:
        pass

    collection = client.create_collection(
        name="pdf_collection"
    )

    batch_size = 100

    for start in tqdm(
        range(
            0,
            len(chunks),
            batch_size
        ),
        desc="Embedding"
    ):

        end = start + batch_size

        batch = chunks[start:end]

        texts = [
            c["text"]
            for c in batch
        ]

        embeddings = model.encode(
            texts,
            show_progress_bar=False
        ).tolist()

        ids = [
            f"chunk_{i}"
            for i in range(
                start,
                start + len(batch)
            )
        ]

        metadatas = []

        for c in batch:

            metadatas.append(
                {
                    "source": c["source"],
                    "page": c["page"]
                }
            )

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    print(
        "\nDatabase created successfully"
    )


if __name__ == "__main__":
    main()