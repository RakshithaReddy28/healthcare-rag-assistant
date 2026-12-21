# Healthcare RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) assistant built using Python, Streamlit, LangChain, HuggingFace and Groq.

The application retrieves relevant information from a dental healthcare policy manual and generates context-based answers using a Large Language Model (LLM).

## Features

- **Document-Grounded Q&A:** Retrieves relevant information from healthcare policy documents.
- **Semantic Search:** Uses FAISS to find relevant document sections.
- **HuggingFace Embeddings:** Converts document chunks into numerical vector representations.
- **Groq Integration:** Uses Groq LLMs for fast response generation.
- **Streamlit Interface:** Provides a clean, minimalist black-and-white chat interface.
- **Source References:** Displays relevant policy page numbers and retrieved document chunks.
- **Error Handling:** Handles missing API keys, missing documents and vector database errors.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Provider | Groq |
| LLM Integration | LangChain Groq |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Processing | PyPDF |
| Document Processing | LangChain |
| Environment Management | python-dotenv |

## Project Structure

```text
healthcare-rag-project/
│
├── documents/
│   └── sample_policy.pdf
│
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
│
├── app.py
├── document_loader.py
├── vector_store.py
├── rag_chain.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/RakshithaReddy28/healthcare-rag-assistant.git

cd healthcare-rag-assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API Key

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get an API key from the Groq Console:

https://console.groq.com/

**Important:** Never upload your `.env` file or expose your API key publicly.

### 5. Build the FAISS Vector Database

Run:

```bash
python vector_store.py
```

This process:

1. Loads the healthcare policy PDF.
2. Extracts text from the document.
3. Splits the text into smaller chunks.
4. Generates embeddings using HuggingFace.
5. Creates and saves the FAISS vector database.

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Loading:** Loads the healthcare policy PDF using PyPDFLoader.
2. **Text Splitting:** Divides the document into smaller chunks using RecursiveCharacterTextSplitter.
3. **Embedding Generation:** Converts text chunks into vector embeddings using HuggingFace.
4. **Vector Storage:** Stores the embeddings in the FAISS vector database.
5. **Information Retrieval:** Retrieves relevant document chunks based on the user's question.
6. **Answer Generation:** Sends the retrieved context and user question to the Groq LLM.
7. **Response Display:** Displays the generated answer with relevant page references through Streamlit.

## Example Questions

Users can ask questions such as:

- Who approves the final dental healthcare policy manual?
- What are the rules for document control?
- What are the implementation tools mentioned in the policy?
- What is the document ID?

The assistant is designed to answer using the available policy context rather than inventing unsupported information.

## Limitations

- Answers depend on the content and quality of the uploaded policy document.
- Information not available in the document may not be answerable.
- The assistant is intended for healthcare policy information retrieval, not medical diagnosis or treatment recommendations.
- The sample policy manual is a template and should not be treated as an approved legal or clinical document.

## Future Improvements

- Support for multiple PDF documents.
- Hybrid search combining semantic and keyword retrieval.
- Improved conversational memory.
- Document upload functionality.
- Enhanced source citations.
- Deployment to a cloud platform.

## Author

**Rakshitha Reddy**

GitHub: https://github.com/RakshithaReddy28

---

*Built as a Healthcare Policy Retrieval-Augmented Generation project using Python, LangChain, HuggingFace, FAISS, Groq and Streamlit.*