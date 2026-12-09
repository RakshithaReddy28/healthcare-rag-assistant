# Display first 3 chunks with their page numbers

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Look inside the 'documents' subfolder
docs_dir = Path(__file__).parent / "documents"
pdf_files = list(docs_dir.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(f"No PDF files found inside: {docs_dir}")

pdf_path = pdf_files[0]
print(f"Loading PDF: {pdf_path.name}")

# 2. Load the PDF pages into LangChain Document objects
loader = PyPDFLoader(str(pdf_path))
documents = loader.load()
print(f"Total pages loaded: {len(documents)}")

# 3. Configure the text splitter and split pages into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

# 4. Display the first 3 chunks with their human-readable page numbers
for i, chunk in enumerate(chunks[:3]):
    print("\n-------------------------")
    print("Chunk Number:", i + 1)
    print("Page Number:", chunk.metadata["page"] + 1)
    print("Content:", chunk.page_content[:200])
    print("-------------------------")