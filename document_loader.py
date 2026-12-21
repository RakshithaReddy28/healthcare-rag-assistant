from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "documents"


def load_and_split_documents(pdf_name=None):

    # 1. Validate documents directory
    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {DOCS_DIR}"
        )

    # 2. Find PDF files
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside: {DOCS_DIR}"
        )

    # 3. Select PDF
    if pdf_name:
        pdf_path = DOCS_DIR / pdf_name

        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )
    else:
        pdf_path = pdf_files[0]

    print(f"Loading PDF: {pdf_path.name}")

    # 4. Load PDF
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    if not documents:
        raise ValueError(
            "The PDF contains no readable pages."
        )

    print(f"Total pages loaded: {len(documents)}")

    # 5. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    print(f"Total chunks created: {len(chunks)}")

    # 6. Display first 3 chunks
    for i, chunk in enumerate(chunks[:3]):

        page = chunk.metadata.get("page")

        page_number = (
            page + 1 if isinstance(page, int) else "Unknown"
        )

        print("\n-------------------------")
        print("Chunk Number:", i + 1)
        print("Page Number:", page_number)
        print("Metadata:", chunk.metadata)
        print("Content:", chunk.page_content[:200])
        print("-------------------------")

    return chunks


if __name__ == "__main__":

    chunks = load_and_split_documents(
        "sample_policy.pdf"
    )
