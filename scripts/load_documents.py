from pathlib import Path
import fitz
from tqdm import tqdm

PDF_FOLDER = Path("data/pdfs")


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

    for pdf_file in tqdm(pdf_files):

        text = extract_pdf_text(pdf_file)

        documents.append(
            {
                "source": pdf_file.name,
                "text": text
            }
        )

    return documents


if __name__ == "__main__":

    docs = load_documents()

    print(f"\nLoaded {len(docs)} documents")

    print("\nFirst document:")

    print(docs[0]["source"])

    print("\nCharacter count:")

    print(len(docs[0]["text"]))