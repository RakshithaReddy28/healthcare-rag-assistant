import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DentAssure Policy Assistant",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. BLACK AND WHITE CSS
# ==========================================

st.markdown("""
<style>

    /* Main application background */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }

    /* Header and bottom section */
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
    }

    [data-testid="stBottom"]::before {
        background: #FFFFFF !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }

    /* Chat input */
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

    /* Placeholder */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #666666 !important;
        -webkit-text-fill-color: #666666 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #F5F5F5 !important;
        border: 1px solid #E0E0E0 !important;
        color: #000000 !important;
    }

    /* Text */
    h1, h2, h3, p, span, div, label, li, strong {
        color: #000000 !important;
    }

    /* Buttons */
    button {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #000000 !important;
    }

    /* Loading spinner */
    [data-testid="stSpinner"] p {
        color: #000000 !important;
    }

    /* Hide Streamlit branding */
    #MainMenu,
    footer,
    .stAppDeployButton {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)



# ==========================================
# 3. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).parent

env_path = BASE_DIR / ".env"

load_dotenv(
    dotenv_path=env_path,
    override=True
)

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key:
    st.error("GROQ_API_KEY missing in .env file.")
    st.stop()


# ==========================================
# 4. LOAD RAG PIPELINE
# ==========================================

@st.cache_resource(show_spinner="Loading FAISS vector store and embedding model...")

def load_rag_pipeline():

    # Check FAISS index
    index_path = BASE_DIR / "faiss_index"

    if not (index_path / "index.faiss").exists():
        raise FileNotFoundError(
            "FAISS index not found. Run vector_store.py first."
        )

    if not (index_path / "index.pkl").exists():
        raise FileNotFoundError(
            "FAISS metadata file index.pkl is missing."
        )

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(

        model_name="sentence-transformers/all-MiniLM-L6-v2",

        model_kwargs={
            "device": "cpu"
        },

        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    # Load FAISS database
    vector_db = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Create retriever
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 10,

        }
    )

    # Initialize Groq
    client = Groq(api_key=api_key)

    # Detect available text models
    available_models = [
        model.id
        for model in client.models.list().data
        if not any(
            skip in model.id.lower()
            for skip in [
                "whisper",
                "guard",
                "tts",
                "vision",
                "embed"
            ]
        )
    ]

    if not available_models:
        raise ValueError(
            "No active text models found on your Groq API key."
        )

    # Select preferred model
    selected_model = next(
        (
            model for model in available_models
            if any(
                name in model.lower()
                for name in ["llama", "qwen", "gemma"]
            )
        ),
        available_models[0]
    )

    selected_model = "openai/gpt-oss-120b"

    llm = ChatGroq(
        model=selected_model,
        groq_api_key=api_key,
        temperature=0
    )

    # RAG prompt
    prompt = ChatPromptTemplate.from_template("""

    You are a Healthcare Policy Assistant for
    DentAssure Health Plans Pvt. Ltd.

    Your task is to answer questions using ONLY
    the information explicitly present in the provided
    policy document context.

    STRICT ACCURACY RULES:

    1. Every statement in your answer must be directly
       supported by the provided context.

    2. Never add information based on general knowledge,
       assumptions, or your own interpretation.

    3. Do not invent requirements, responsibilities,
       procedures, recommendations, or policy rules.

    4. Do not expand short statements into additional
       requirements that are not explicitly documented.

    5. You may combine information from multiple retrieved
       chunks, but every point must be supported by the context.

    6. Cite the actual page number associated with each
       piece of information.

    7. Never attribute information to a page unless that
       information is present in the retrieved content
       from that page.

    8. If the context does not contain enough information,
       clearly state:
       "I cannot find this information in the policy manual."

    9. Preserve the original meaning of the policy.

    10. Do not provide unsupported medical or legal advice.

    CONTEXT:

    {context}

    QUESTION:

    {question}

    ANSWER:

    """)

    chain = prompt | llm

    return vector_db, retriever, chain, selected_model


# ==========================================
# 5. INITIALIZE PIPELINE
# ==========================================

try:
    vector_db, retriever, chain, active_model = load_rag_pipeline()


except Exception as e:

    st.error(f"Failed to initialize RAG pipeline: {e}")

    st.stop()


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🦷 DentAssure RAG")

    st.caption("Healthcare Policy Manual Q&A")

    st.markdown("---")

    st.markdown(
        "**Indexed Document:** `sample_policy.pdf` (26 pages)"
    )

    st.markdown(
        "**Vector Store:** FAISS"
    )

    st.markdown(
        "**Embedding:** `all-MiniLM-L6-v2`"
    )

    st.markdown(
        f"**LLM:** `{active_model}` via Groq"
    )

    st.markdown("---")

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# 7. MAIN INTERFACE
# ==========================================

st.title("Healthcare Policy Assistant")

st.write(
    "Ask any question about the Dental Healthcare Policy Manual. "
    "Answers are grounded in the policy document with page citations."
)


# ==========================================
# 8. INITIALIZE CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==========================================
# 9. DISPLAY PREVIOUS MESSAGES
# ==========================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])

        if msg.get("sources"):

            with st.expander("View Retrieved Policy Chunks"):

                for src in msg["sources"]:

                    st.markdown(
                        f"**Page {src['page']}:** {src['text']}"
                    )


# ==========================================
# 10. HANDLE USER QUESTIONS
# ==========================================

if user_query := st.chat_input(
    "e.g., Who approves the final dental healthcare policy manual?"
):

    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):

        st.markdown(user_query)


    with st.chat_message("assistant"):

        cleaned_query = (
            user_query.strip().lower().rstrip("!.?,")
        )

        greetings = {
            "hi",
            "hello",
            "hey",
            "hii",
            "hiii",
            "good morning",
            "good afternoon",
            "good evening"
        }

        # Handle greetings
        if cleaned_query in greetings:

            answer = (
                "Hello! I am the DentAssure Healthcare "
                "Policy Assistant. Ask me any question "
                "about the Dental Healthcare Policy Manual."
            )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        else:

            try:

                with st.spinner("Searching policy manual..."):

                    # Retrieve relevant documents
                    docs = vector_db.similarity_search(
                        user_query,
                        k=10
                    )
                    print("\n========== RETRIEVED DOCUMENTS ==========")

                    for doc in docs:
                        print("PAGE:", doc.metadata.get("page", "Unknown"))
                        print("CONTENT:", doc.page_content)
                        print("----------------------------------------")
                    docs = retriever.invoke(user_query)

                    if not docs:

                        answer = (
                            "I cannot find this information "
                            "in the policy manual."
                        )

                        sources = []

                    else:

                        # Prepare context
                        context_parts = []

                        sources = []

                        for doc in docs:

                            page = doc.metadata.get("page")

                            page_number = (
                                page + 1
                                if isinstance(page, int)
                                else "Unknown"
                            )

                            context_parts.append(
                                f"[Page {page_number}]\n"
                                f"{doc.page_content}"
                            )

                            sources.append({
                                "page": page_number,
                                "text": doc.page_content
                            })

                        context_text = "\n\n".join(
                            context_parts
                        )

                        # Generate answer
                        response = chain.invoke({
                            "context": context_text,
                            "question": user_query
                        })

                        answer = response.content

                # Display answer
                st.markdown(answer)

                # Display sources
                if sources:

                    with st.expander(
                        "View Retrieved Policy Chunks"
                    ):

                        for src in sources:

                            st.markdown(
                                f"**Page {src['page']}:** "
                                f"{src['text']}"
                            )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    f"Something went wrong while generating "
                    f"the response: {str(e)}"
                )