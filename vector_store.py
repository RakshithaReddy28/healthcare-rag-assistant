from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Load and split the PDF (same as before)
pdf_path = Path(__file__).parent / "documents" / "sample_policy.pdf"
loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)
print(f"Loaded {len(chunks)} chunks.")

# 2. Initialize the embedding model (downloads once ~90MB, then runs locally)
print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Convert chunks to vectors and store in FAISS
print("Creating FAISS vector index...")
vector_db = FAISS.from_documents(chunks, embeddings)

# 4. Save the FAISS index locally to disk
index_path = Path(__file__).parent / "faiss_index"
vector_db.save_local(str(index_path))
print(f"FAISS index saved successfully at: {index_path}")

# 5. Test a similarity search!
query = "What is the document control and implementation policy?"
results = vector_db.similarity_search(query, k=2)

print("\n--- Test Search Results ---")
for i, doc in enumerate(results):
    print(f"\nResult {i + 1} (Page {doc.metadata['page'] + 1}):")
    print(doc.page_content)
