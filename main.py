# ============================================================
# STEP 1: Import Required Libraries
# ============================================================

from dotenv import load_dotenv

# LLM (Large Language Model)
from langchain_mistralai import ChatMistralAI

# Prompt Templates
from langchain_core.prompts import ChatPromptTemplate

# Embedding Models
from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Vector Database
from langchain_community.vectorstores import Chroma


# ============================================================
# STEP 2: Load Environment Variables
# ============================================================
# Loads API keys from .env file
#
# Example:
# MISTRAL_API_KEY=xxxx
# GOOGLE_API_KEY=xxxx
# ============================================================

load_dotenv()


# ============================================================
# STEP 3: Create Embedding Model
# ============================================================
# Embeddings convert text into numerical vectors.
#
# Example:
# "Artificial Intelligence"
#      ↓
# [0.12, 0.45, -0.22, ...]
#
# IMPORTANT:
# The same embedding model must be used for:
#   1. Creating the Chroma database
#   2. Querying the Chroma database
#
# We created our database using all-MiniLM-L6-v2,
# so we must use the same model here.
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Gemini Alternative
#
# embedding_model = GoogleGenerativeAIEmbeddings(
#     model="models/gemini-embedding-001"
# )


# ============================================================
# STEP 4: Connect to Existing Chroma Database
# ============================================================
# This loads the vector database that was previously created
# by create_database.py
#
# Chroma contains:
# - Document chunks
# - Embeddings
# - Metadata
# ============================================================

vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)


# ============================================================
# STEP 5: Create Retriever
# ============================================================
# The retriever searches the vector database and returns
# the most relevant chunks.
#
# We are using:
# search_type = "mmr"
#
# MMR = Maximum Marginal Relevance
#
# Benefits:
# - Finds relevant chunks
# - Avoids duplicate chunks
# - Provides more diverse context
# ============================================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,             # Return 4 chunks
        "fetch_k": 10,      # Initially retrieve 10 chunks
        "lambda_mult": 0.5  # Balance relevance vs diversity
    }
)


# ============================================================
# STEP 6: Create the LLM
# ============================================================
# This model generates the final answer.
#
# Flow:
#
# User Question
#       ↓
# Retriever
#       ↓
# Context
#       ↓
# Mistral LLM
#       ↓
# Final Answer
# ============================================================

llm = ChatMistralAI(
    model="mistral-small-2506"
)


# ============================================================
# STEP 7: Create Prompt Template
# ============================================================
# The prompt tells the LLM:
#
# 1. Use ONLY the retrieved context
# 2. Do not hallucinate
# 3. If answer is missing, say so
#
# This is the heart of a RAG application.
# ============================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful AI assistant.

            Use ONLY the provided context to answer the question.

            If the answer is not present in the context,
            say:

            "I could not find the answer in the document."
            """
        ),
        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}
            """
        )
    ]
)


# ============================================================
# STEP 8: Start RAG Chat System
# ============================================================

print("RAG System Created Successfully")
print("Enter 0 to Exit")


# ============================================================
# STEP 9: Chat Loop
# ============================================================

while True:

    # Take user input
    query = input("\nYou: ")

    # Exit condition
    if query == "0":
        break

    # ========================================================
    # Retrieve relevant chunks from ChromaDB
    # ========================================================

    docs = retriever.invoke(query)

    # ========================================================
    # Combine retrieved chunks into one context string
    # ========================================================

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    # ========================================================
    # Build final prompt
    # ========================================================

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # ========================================================
    # Send prompt to Mistral
    # ========================================================

    response = llm.invoke(final_prompt)

    # ========================================================
    # Display answer
    # ========================================================

    print(f"\nAI: {response.content}")