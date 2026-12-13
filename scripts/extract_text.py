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


def main():

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    print(f"\nFound {len(pdf_files)} PDF files\n")

    total_characters = 0

    for pdf_file in tqdm(pdf_files):

        text = extract_pdf_text(pdf_file)

        total_characters += len(text)

    print("\nExtraction completed")
    print(f"Total characters extracted: {total_characters:,}")


if __name__ == "__main__":
    main()