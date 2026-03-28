# Enterprise RAG Engine for Document Intelligence

A highly optimized Retrieval-Augmented Generation (RAG) pipeline built to extract insights from complex, unstructured PDFs. This project leverages local vector embeddings for privacy and high-speed cloud inference for accurate answer generation.

## 🚀 Architecture & Tech Stack
* **Framework:** LangChain
* **Embeddings (Local):** Hugging Face (`all-MiniLM-L6-v2`)
* **Vector Database (Local):** ChromaDB
* **LLM / Inference (Cloud):** Meta Llama 3.1 via Groq API
* **Backend:** FastAPI

## ⚙️ Features
* **Semantic Search:** Converts dense document text into mathematical vectors for highly accurate, context-aware retrieval.
* **Optimized Prompt Engineering:** Custom system prompts designed to successfully parse and interpret tabular data and lists stripped from PDFs.
* **Production-Ready Microservice:** Wrapped the entire pipeline in a FastAPI endpoint (`/ask`), delivering inference with an average latency under 200ms.

## 🛠️ Setup Instructions
1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment: `venv\Scripts\activate`
4. Install dependencies: `pip install -r requirements.txt` *(Note: ensure you freeze your requirements!)*
5. Create a `.env` file and add your Groq API key: `GROQ_API_KEY=your_key_here`
6. Run the server: `uvicorn api:app --reload`