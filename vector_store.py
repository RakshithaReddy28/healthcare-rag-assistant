from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from document_loader import load_and_split_documents


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).parent
INDEX_PATH = BASE_DIR / "faiss_index"


# ==========================================
# 2. CREATE VECTOR STORE
# ==========================================

def create_vector_store():

    # Load and split PDF using document_loader.py
    print("Loading and splitting policy document...")

    chunks = load_and_split_documents("sample_policy.pdf")

    # Initialize embeddings
    print("\nLoading HuggingFace embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Create FAISS database
    print("\nCreating FAISS vector database...")

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Save FAISS index
    INDEX_PATH.mkdir(parents=True, exist_ok=True)

    vector_db.save_local(str(INDEX_PATH))

    print("\nFAISS index created successfully!")
    print(f"Total indexed chunks: {len(chunks)}")
    print(f"Saved location: {INDEX_PATH}")

    return vector_db


# ==========================================
# 3. TEST VECTOR SEARCH
# ==========================================

if __name__ == "__main__":

    vector_db = create_vector_store()

    query = "What is the document ID?"

    results = vector_db.similarity_search(
        query,
        k=3
    )

    print("\n--- TEST SEARCH RESULTS ---")

    for i, doc in enumerate(results):

        page = doc.metadata.get("page")

        page_number = (
            page + 1 if isinstance(page, int) else "Unknown"
        )

        print(f"\nResult {i + 1}")
        print(f"Page Number: {page_number}")
        print("Content:")
        print(doc.page_content)
        print("-" * 50)