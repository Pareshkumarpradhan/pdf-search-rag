# 📄 PDF Search RAG

A simple **Retrieval-Augmented Generation (RAG)** application that lets you **chat with a PDF**.
It reads a PDF, converts it into searchable vectors, stores them in a local vector
database (ChromaDB), and answers your questions using only the content of that PDF.

The LLM is grounded in the document, so it **does not hallucinate** — if the answer
isn't in the PDF, it says so.

---

## 🧠 How RAG Works (in this project)

```
                 ┌─────────────────────────────────────────────┐
                 │              create_database.py             │
                 │             (run this ONCE)                 │
                 └─────────────────────────────────────────────┘

   PDF file ──► Split into chunks ──► Embed each chunk ──► Store in ChromaDB
 (documents/)      (text splitter)     (MiniLM model)        (chroma-db/)


                 ┌─────────────────────────────────────────────┐
                 │                  main.py                    │
                 │            (run to chat)                    │
                 └─────────────────────────────────────────────┘

   Your question ──► Embed question ──► Search ChromaDB for
                                        the 4 most relevant chunks
                                                 │
                                                 ▼
                              Build a prompt (context + question)
                                                 │
                                                 ▼
                                Mistral LLM generates the answer
                                                 │
                                                 ▼
                                       Answer printed to you
```

---

## 🗂️ Project Structure

```
pdf-search-rag/
├── create_database.py   # Step 1: build the vector database from a PDF
├── main.py              # Step 2: ask questions about the PDF
├── documents/           # Put your source PDF(s) here
├── chroma-db/           # Auto-generated vector database (git-ignored)
├── requirements.txt     # Python dependencies
├── .env                 # Your API keys (git-ignored — never commit!)
├── .env.example         # Template for the .env file
└── README.md            # This file
```

---

## 🧩 Tech Stack

| Component        | Tool                                          |
| ---------------- | --------------------------------------------- |
| Framework        | [LangChain](https://www.langchain.com/)       |
| PDF Loader       | `PyPDFLoader` (pypdf)                          |
| Embeddings       | `sentence-transformers/all-MiniLM-L6-v2` (local, free, no API key) |
| Vector Database  | [ChromaDB](https://www.trychroma.com/)        |
| Retrieval        | MMR (Maximum Marginal Relevance)              |
| LLM (answering)  | Mistral (`mistral-small-2506`)                |

---

## ⚙️ Setup — Step by Step

### 1. Clone & enter the project

```bash
git clone <your-repo-url>
cd pdf-search-rag
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API keys

Copy the example file and fill in your own keys:

```bash
cp .env.example .env      # On Windows: copy .env.example .env
```

Then open `.env` and set at least your **`MISTRAL_API_KEY`** (used by `main.py`).
Get one free at <https://console.mistral.ai/>.

> 🔒 The `.env` file is git-ignored — never commit your real keys.

### 5. Add your PDF

Place the PDF you want to query inside the `documents/` folder.
By default the code looks for `documents/deeplearning.pdf` — either add a file
with that name, or update the path in [create_database.py](create_database.py).

---

## ▶️ Usage

### Step 1 — Build the vector database (run once per PDF)

```bash
python create_database.py
```

This reads the PDF, splits it into chunks, embeds them, and saves everything
into the `chroma-db/` folder. You'll see output like:

```
Number of PDF pages: 24
Number of chunks created: 96
Vector Database Created Successfully!
Stored 96 chunks in ChromaDB.
```

> Re-run this only when you change the PDF.

### Step 2 — Chat with your PDF

```bash
python main.py
```

Then ask questions in the terminal. Type `0` to exit.

```
RAG System Created Successfully
Enter 0 to Exit

You: What is Word2Vec?
AI: Word2Vec is a neural network model used to learn word embeddings...

You: 0
```

---

## 🔍 How the Code Works

### `create_database.py` — Indexing

1. **Load** the PDF — each page becomes a LangChain `Document`.
2. **Split** pages into ~1000-character chunks with 200-character overlap
   (overlap preserves context across chunk boundaries).
3. **Embed** each chunk into a 384-dimension vector using a local MiniLM model.
4. **Store** the vectors, text, and metadata in ChromaDB (`chroma-db/`).

### `main.py` — Querying

1. **Connect** to the existing ChromaDB database.
2. **Retrieve** the 4 most relevant chunks for your question using **MMR**
   (relevant *and* diverse results, no duplicates).
3. **Build** a prompt that injects the retrieved context + your question.
4. **Answer** using the Mistral LLM, constrained to the provided context.

> ⚠️ **Important:** You must use the **same embedding model** for both
> creating and querying the database. Mixing models will break retrieval.

---

## 🔁 Switching Embedding / LLM Providers

The code includes commented-out alternatives (e.g. Google Gemini embeddings).
To switch providers, update the model in **both** `create_database.py` and
`main.py`, then **rebuild** the database with `create_database.py`.

---

## 🛠️ Troubleshooting

| Problem                              | Fix                                                        |
| ------------------------------------ | ---------------------------------------------------------- |
| `chroma-db` not found in `main.py`   | Run `create_database.py` first.                            |
| Answers seem irrelevant / empty      | Rebuild the DB; ensure both files use the same embeddings. |
| `MISTRAL_API_KEY` error              | Add the key to your `.env` file.                           |
| First run is slow                    | The MiniLM model downloads once, then is cached locally.   |

---

## 📜 License

Add a license of your choice (e.g. MIT).
