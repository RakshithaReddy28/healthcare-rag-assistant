# Healthcare RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) assistant built with **Python**, **Streamlit**, **LangChain**, and **Groq**. It retrieves relevant context from healthcare documents to generate grounded, low-latency answers.

---

## Features

* **Document-Grounded Q&A:** Retrieves relevant passages from medical and healthcare knowledge bases before generating responses to minimize hallucinations.
* **High-Speed Inference:** Powered by `langchain-groq` for fast LLM response generation.
* **Minimalist Interface:** Clean, distraction-free black-and-white Streamlit UI designed for focused querying.
* **Session Chat History:** Maintains conversational context across follow-up questions.

---

## Tech Stack

* **Frontend:** Streamlit
* **Orchestration:** LangChain (`langchain`, `langchain-groq`, `langchain-community`)
* **LLM Provider:** Groq API
* **Embeddings & Vector Store:** HuggingFace / FAISS (or ChromaDB)
* **Language:** Python 3.10+

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
