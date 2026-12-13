from pathlib import Path
import fitz
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_FOLDER = Path("data/pdfs")


def extract_pdf_text(pdf_path):

    text = ""

    try:
        doc = fitz.open(pdf_path)

        for page in doc:
            text += page.get_text()

        doc.close()

    except Exception as e:
        print(f"Error: {e}")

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

    print(f"\nTotal chunks: {len(chunks)}")

    sample_text = chunks[0]["text"]

    embedding = model.encode(sample_text)

    print("\nEmbedding generated successfully")

    print(f"\nEmbedding dimension: {len(embedding)}")


if __name__ == "__main__":
    main()