import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. LOAD GROQ API KEY
# ==========================================

BASE_DIR = Path(__file__).parent

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# ==========================================
# 2. LOAD HUGGINGFACE EMBEDDINGS
# ==========================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# ==========================================
# 3. LOAD FAISS VECTOR DATABASE
# ==========================================

index_path = BASE_DIR / "faiss_index"

if not (index_path / "index.faiss").exists():
    raise FileNotFoundError("FAISS index file is missing.")

if not (index_path / "index.pkl").exists():
    raise FileNotFoundError("FAISS metadata file is missing.")

print("Loading FAISS vector database...")

vector_db = FAISS.load_local(
    str(index_path),
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS database loaded successfully!")


# ==========================================
# 4. CREATE RETRIEVER
# ==========================================

retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 20,
        "lambda_mult": 0.7
    }
)


# ==========================================
# 5. INITIALIZE GROQ LLM
# ==========================================

print("Initializing Groq model...")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=api_key,
    temperature=0

)


# ==========================================
# 6. CREATE STRICT RAG PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_template("""

You are a Healthcare Policy Assistant.

Answer questions using ONLY the information
provided in the retrieved policy context.

IMPORTANT RULES:

1. Do not use external knowledge to answer policy questions.

2. Never invent document IDs, policy numbers, dates,
   approval authorities or other document details.

3. If the requested information is not available
   in the context, respond:

   "I cannot find this information in the policy manual."

4. If the context contains partial information,
   provide only the information actually available.

5. Explain relevant document control requirements
   when asked about document control.

6. Distinguish between policy requirements and
   actual values assigned to this document.

7. Always mention relevant page numbers.

8. If the question is unrelated to the policy manual,
   explain that it is outside the scope of the document.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:

""")


# ==========================================
# 7. CREATE RAG CHAIN
# ==========================================

chain = prompt | llm


# ==========================================
# 8. ASK POLICY QUESTION FUNCTION
# ==========================================

def ask_policy(question: str):

    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    print("\nRetrieving relevant documents...")

    # Retrieve more relevant policy chunks
    docs = vector_db.similarity_search(
        question,
        k=10
    )

    if not docs:
        return "I cannot find this information in the policy manual."

    context_parts = []

    for doc in docs:

        page = doc.metadata.get("page")

        page_number = (
            page + 1 if isinstance(page, int) else "Unknown"
        )

        context_parts.append(
            f"[Page {page_number}]\n{doc.page_content}"
        )

    context_text = "\n\n".join(context_parts)

    response = chain.invoke({
        "context": context_text,
        "question": question
    })

    answer = response.content

    print(f"\nQuestion: {question}")
    print(f"\nAnswer:\n{answer}")
    print("-" * 60)

    return answer


# ==========================================
# 9. TEST RAG ASSISTANT
# ==========================================

if __name__ == "__main__":

    ask_policy(
        "Who approves the final dental healthcare policy manual?"
    )

    ask_policy(
        "What are the rules for document control?"
    )

    ask_policy(
        "Does this policy cover heart surgery?"
    )

    ask_policy(
        "What is the document ID?"
    )