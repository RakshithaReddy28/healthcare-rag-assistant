import os
from pathlib import Path
from dotenv import load_dotenv
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Load API key from .env
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
if not api_key:
    raise ValueError(f"No API key found in {env_path}")

# 2. Load the saved FAISS index from disk
index_path = Path(__file__).parent / "faiss_index"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.load_local(
    str(index_path),
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# 3. Initialize Gemini (auto-enables vertexai=True if using an AQ.* Vertex Express key)
is_vertex_express_key = api_key.startswith("AQ.")
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    vertexai=is_vertex_express_key
)

# 4. Strict RAG prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful healthcare policy assistant. Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I cannot find this information in the policy manual."
Always cite the Page Number(s) at the end of your answer.

Context:
{context}

Question: {question}
""")


def ask_policy(question: str):
    docs = retriever.invoke(question)
    context_text = "\n\n".join(
        f"[Page {doc.metadata['page'] + 1}]: {doc.page_content}"
        for doc in docs
    )
    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": question})

    print(f"\nQuestion: {question}")
    print(f"Answer:\n{response.content}")
    print("-" * 50)

if __name__ == "__main__":
    ask_policy("Who approves the final dental healthcare policy manual?")
    ask_policy("What are the rules for document control?")
    ask_policy("Does this policy cover heart surgery?")