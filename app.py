import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Page config
st.set_page_config(
    page_title="DentAssure Policy Assistant",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Pure Black & White CSS
st.markdown("""
<style>
    .stApp,
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }
    [data-testid="stChatInput"] {
        border: 1px solid #000000 !important;
        border-radius: 8px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #666666 !important;
        -webkit-text-fill-color: #666666 !important;
    }

    [data-testid="stChatMessage"] {
        background-color: #F5F5F5 !important;
        border: 1px solid #E0E0E0 !important;
        color: #000000 !important;
    }

    h1, h2, h3, p, span, div, label, li, strong {
        color: #000000 !important;
    }

    button {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #000000 !important;
    }

    #MainMenu, footer, .stAppDeployButton {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# Load API key
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)
api_key = os.getenv("GROQ_API_KEY", "").strip()

@st.cache_resource(show_spinner="Loading FAISS vector store and embedding model...")
def load_rag_pipeline():
    index_path = Path(__file__).parent / "faiss_index"
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # Auto-detect active chat model enabled on your Groq API key
    client = Groq(api_key=api_key)
    available_models = [
        m.id for m in client.models.list().data
        if not any(skip in m.id.lower() for skip in ["whisper", "guard", "tts", "vision", "embed"])
    ]
    if not available_models:
        raise ValueError("No active text models found on this Groq API key.")

    selected_model = next(
        (m for m in available_models if "llama" in m.lower() or "qwen" in m.lower() or "gemma" in m.lower()),
        available_models[0]
    )

    llm = ChatGroq(model=selected_model, groq_api_key=api_key, temperature=0)
    prompt = ChatPromptTemplate.from_template("""
You are a healthcare policy assistant for DentAssure Health Plans Pvt. Ltd.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I cannot find this information in the policy manual."
Always cite the Page Number(s) at the end of your answer.

Context:
{context}

Question: {question}
""")
    return retriever, prompt | llm, selected_model

if not api_key:
    st.error("GROQ_API_KEY missing in .env file.")
    st.stop()

# Load pipeline FIRST so active_model is ready for the sidebar
retriever, chain, active_model = load_rag_pipeline()

# Sidebar (with your active_model line placed right here)
with st.sidebar:
    st.title("🦷 DentAssure RAG")
    st.caption("Healthcare Policy Manual Q&A")
    st.markdown("---")
    st.markdown("**Indexed Document:** `sample_policy.pdf` (26 pages)")
    st.markdown("**Vector Store:** FAISS (`all-MiniLM-L6-v2`)")
    st.markdown(f"**LLM:** `{active_model}` via Groq")
    st.markdown("---")
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Healthcare Policy Assistant")
st.write("Ask any question about the Dental Healthcare Policy Manual. Answers are strictly grounded in the policy document with page citations.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Retrieved Policy Chunks"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}:** {src['text']}")

# Handle user input
if user_query := st.chat_input("e.g., Who approves the final dental healthcare policy manual?"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        cleaned_query = user_query.strip().lower().rstrip("!.?,")
        greetings = {"hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon", "good evening"}

        if cleaned_query in greetings:
            answer = "Hello! I am the DentAssure Healthcare Policy Assistant. Ask me any question about the Dental Healthcare Policy Manual."
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            with st.spinner("Searching policy manual..."):
                docs = retriever.invoke(user_query)
                context_text = "\n\n".join(
                    f"[Page {doc.metadata['page'] + 1}]: {doc.page_content}"
                    for doc in docs
                )
                response = chain.invoke({"context": context_text, "question": user_query})
                answer = response.content

                st.markdown(answer)

                sources = [
                    {"page": doc.metadata["page"] + 1, "text": doc.page_content}
                    for doc in docs
                ]
                with st.expander("View Retrieved Policy Chunks"):
                    for src in sources:
                        st.markdown(f"**Page {src['page']}:** {src['text']}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })