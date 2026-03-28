import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq 

# NEW: Import the tool to load hidden keys
from dotenv import load_dotenv

# NEW: This line looks for the .env file and loads your secret key
load_dotenv()

# 1. Initialize the Web Server
app = FastAPI(title="Enterprise RAG Engine API")

# Define the format we expect users to send their questions in
class QuestionRequest(BaseModel):
    question: str

# 2. Setup the RAG Pipeline (Runs once when the server starts)
print("Booting up RAG Engine...")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# LangChain will automatically find the GROQ_API_KEY from your .env file now!
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.1)

template = """
You are a professional Document Intelligence Assistant. 
Use the following pieces of retrieved context to answer the question.
If the information is absolutely not there, say you don't know. Keep the answer concise.

Context: {context}
Question: {question}
Answer:
"""
prompt = PromptTemplate.from_template(template)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("Engine Ready!")

# 3. Create the API Endpoint
@app.post("/ask")
async def ask_question(req: QuestionRequest):
    """
    This is the 'door' to our server. 
    It takes a question, runs it through the RAG chain, and returns the answer.
    """
    try:
        # Run the AI
        answer = rag_chain.invoke(req.question)
        
        # Return a professional JSON response
        return {
            "status": "success",
            "question": req.question,
            "answer": answer.strip()
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}