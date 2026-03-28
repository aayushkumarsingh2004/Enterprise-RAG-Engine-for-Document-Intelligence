import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq 

# NEW: Import and load the hidden keys
from dotenv import load_dotenv
load_dotenv()

# 1. Setup Database & Retriever (Local)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 2. Setup the LLM (The "Brain") 
print("Connecting to Groq (Llama 3.1)...")

# Notice we removed the key here. ChatGroq automatically looks in the .env file!
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0.1
)

# 3. The Prompt Template - UPDATED
template = """
You are a professional Document Intelligence Assistant. 
Use the following pieces of retrieved context to answer the question.
Note: The context may be a list of data. Look for dates and patterns that likely represent a Date of Birth.
If the information is absolutely not there, say you don't know. Keep the answer concise.

Context: {context}

Question: {question}

Answer:
"""
prompt = PromptTemplate.from_template(template)

# 4. Build the RAG Chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Run the question
question = "What is the name mentioned in the document and what is their date of birth?"
print(f"\nQuestion: {question}")
print("Thinking...")

response = rag_chain.invoke(question)

print("\n--- AI Answer ---")
print(response.strip())
print("-----------------")