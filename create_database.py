# ============================================================
# STEP 1: Load environment variables from .env file
# ============================================================
# This is useful when using API keys (Gemini, OpenAI, etc.)
# Example:
# GOOGLE_API_KEY=xxxxxxxx
# ============================================================

from dotenv import load_dotenv
load_dotenv()


# ============================================================
# STEP 2: Import required libraries
# ============================================================

# Loads PDF files and converts each page into a LangChain Document
from langchain_community.document_loaders import PyPDFLoader

# Splits large documents into smaller chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Gemini embedding model (currently not being used)
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Local Hugging Face embedding model
from langchain_huggingface import HuggingFaceEmbeddings

# Chroma vector database
from langchain_community.vectorstores import Chroma


# ============================================================
# STEP 3: Load the PDF document
# ============================================================
# PyPDFLoader reads the PDF and converts each page into a
# LangChain Document object.
#
# Example:
# docs[0] -> Page 1
# docs[1] -> Page 2
# docs[2] -> Page 3
# ============================================================

loader = PyPDFLoader("documents/deeplearning.pdf")

docs = loader.load()

print(f"Number of PDF pages: {len(docs)}")


# ============================================================
# STEP 4: Create a Text Splitter
# ============================================================
# LLMs and vector databases work better with smaller chunks
# instead of huge pages.
#
# chunk_size:
#   Maximum characters per chunk.
#
# chunk_overlap:
#   Overlapping text between chunks.
#
# Why overlap?
#
# Chunk 1:
# "Word2Vec is a neural network model..."
#
# Chunk 2:
# "...neural network model used to learn..."
#
# Overlap helps preserve context between chunks.
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


# ============================================================
# STEP 5: Split PDF pages into chunks
# ============================================================
# Input:
#   Large PDF pages
#
# Output:
#   Smaller chunks suitable for embeddings
#
# Example:
#
# Page 1
#    ↓
# Chunk 1
# Chunk 2
# Chunk 3
#
# Page 2
#    ↓
# Chunk 4
# Chunk 5
# ============================================================

chunks = splitter.split_documents(docs)

print(f"Number of chunks created: {len(chunks)}")


# ============================================================
# STEP 6: Create an Embedding Model
# ============================================================
# Embeddings convert text into numerical vectors.
#
# Example:
#
# "Artificial Intelligence"
#       ↓
# [0.12, -0.45, 0.88, ...]
#
# Similar texts produce similar vectors.
#
# We are using:
# sentence-transformers/all-MiniLM-L6-v2
#
# Features:
# - Runs locally
# - No API key required
# - No usage limits
# - Embedding dimension = 384
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# ALTERNATIVE (Cloud Embeddings)
# ============================================================
# If you want to use Gemini embeddings instead:
#
# embedding_model = GoogleGenerativeAIEmbeddings(
#     model="models/gemini-embedding-001"
# )
#
# IMPORTANT:
# Use the SAME embedding model for:
#   1. Creating the database
#   2. Querying the database
#
# Never mix embedding models.
# ============================================================


# ============================================================
# STEP 7: Create and Store Vectors in ChromaDB
# ============================================================
# What happens here?
#
# Chunk
#   ↓
# Embedding Model
#   ↓
# Vector
#   ↓
# Chroma Database
#
# Chroma stores:
# - Original text
# - Embedding vectors
# - Metadata
#
# persist_directory:
#   Folder where the database is saved.
#
# After creation:
#
# chroma-db/
# ├── chroma.sqlite3
# └── ...
#
# This allows us to reuse the database later without
# recreating embeddings.
# ============================================================

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db"
)


# ============================================================
# STEP 8: Success Message
# ============================================================

print("Vector Database Created Successfully!")
print(f"Stored {len(chunks)} chunks in ChromaDB.")