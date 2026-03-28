from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# NEW: Import our embedding and database tools
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load the PDF
print("Loading PDF...")
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()
print(f"Successfully loaded {len(documents)} pages.")

# 2. Chop it up (Chunking)
print("Chunking text...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

# 3. Show the results
print(f"Split the document into {len(chunks)} chunks.")

# ----------------- NEW CODE BELOW -----------------

# 4. Create Embeddings (Translating text to numbers)
print("Downloading Embedding Model (this might take a minute)...")
# We use a fast, free, and popular model for this translation
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 5. Store in Vector Database (ChromaDB)
print("Saving text and numbers into ChromaDB...")
# This creates a local folder called 'chroma_db' to save our data permanently
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Success! Document ingested and saved to the database.")