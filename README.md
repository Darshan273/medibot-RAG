# MediBot RAG

ChatPDF is a medical document question-answering project built with Streamlit, LangChain, FAISS, Hugging Face embeddings, and Groq-hosted LLM inference. It ingests PDF files, converts them into searchable vector embeddings, retrieves the most relevant chunks for a user query, and generates a concise answer in a chat UI.

repository contains:

- A Streamlit app for interactive Q&A: `medibot.py`
- A vector store builder for PDF ingestion: `create_memory_for_llm.py`
- A CLI prototype that connects retrieval with a Hugging Face hosted model: `connect_memory_with_llm.py`
- A placeholder entry file: `main.py`

## Features

- Chat with content extracted from local PDF files
- Retrieval-augmented generation (RAG) using FAISS
- Sentence-transformer embeddings for semantic search
- Streamlit chat interface with session-based chat history
- Cached vector store and LLM client for faster repeated app runs
- Optional CLI workflow for testing retrieval outside the UI

## Use Case

This project is designed for domain-specific document Q&A, especially medical PDFs. Instead of asking a general-purpose chatbot and hoping it knows the source material, the application first retrieves the most relevant chunks from the local knowledge base and then uses those chunks to answer the question.

## System Architecture

```mermaid
flowchart TD
    A[PDF files in data/] --> B[PyPDFLoader / DirectoryLoader]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[HuggingFaceEmbeddings]
    D --> E[FAISS Vector Store]
    E --> F[Retriever k=3]
    G[User Question] --> F
    F --> H[Context Assembly]
    H --> I[PromptTemplate]
    I --> J[LLM via Groq or Hugging Face Endpoint]
    J --> K[Answer]
    K --> L[Streamlit Chat UI]
```

## Architecture Overview

### 1. Document ingestion

`create_memory_for_llm.py` scans the `data/` folder and loads all `*.pdf` files using `DirectoryLoader` and `PyPDFLoader`.

### 2. Chunking

The raw PDF text is split into smaller overlapping chunks using:

- `chunk_size=500`
- `chunk_overlap=50`

This improves retrieval quality by keeping chunks focused while preserving enough context between adjacent segments.

### 3. Embedding generation

Each chunk is converted into a dense vector using:

- `sentence-transformers/all-MiniLM-L6-v2`

These embeddings allow semantic similarity search instead of plain keyword matching.

### 4. Vector memory storage

The embeddings are stored in a local FAISS index at:

- `vectorstore/db_faiss`

This is the project's long-term knowledge memory for the ingested documents.

### 5. Retrieval

When a user asks a question, the app retrieves the top 3 most relevant chunks from FAISS.

### 6. Answer generation

The retrieved chunks are inserted into a prompt template and passed to an LLM:

- Current Streamlit app: `ChatGroq` with model `openai/gpt-oss-120b`
- CLI prototype: `HuggingFaceEndpoint` with `mistralai/Mistral-7B-Instruct-v0.3`

### 7. UI layer

`medibot.py` provides a Streamlit chat interface and stores the visible conversation in `st.session_state`.

## Project Structure

```text
ChatPDF/
|- data/
|  |- medical.pdf
|- vectorstore/
|  |- db_faiss/
|     |- index.faiss
|     |- index.pkl
|- create_memory_for_llm.py
|- connect_memory_with_llm.py
|- medibot.py
|- main.py
|- pyproject.toml
|- requirements.txt
|- README.md
```

## Technologies Used

### Core framework

- Python 3.11+
- Streamlit

### LLM and orchestration

- LangChain
- LangChain Community
- LangChain Hugging Face
- LangChain Groq

### Embeddings and retrieval

- Hugging Face sentence-transformers
- FAISS (`faiss-cpu`)

### Document parsing

- PyPDF

### Environment management

- `python-dotenv`
- `uv` lockfile support via `uv.lock`

## Memory Management

This project uses multiple kinds of "memory." They serve different purposes:

### 1. Knowledge memory: FAISS vector store

Purpose:
Store semantic representations of PDF content so the app can retrieve relevant knowledge later.

How it works:

- PDF text is split into chunks
- Each chunk is embedded into a vector
- Vectors are stored in FAISS on disk
- At query time, similar chunks are retrieved using vector search

Why it matters:
This is what makes the application a RAG system instead of a plain chatbot.

Persistence:

- Persistent across runs
- Saved locally in `vectorstore/db_faiss`

### 2. Runtime cache: Streamlit resource cache

In `medibot.py`, these functions are decorated with `@st.cache_resource`:

- `get_vectorstore()`
- `get_llm()`

Purpose:

- Avoid reloading the FAISS index on every interaction
- Avoid recreating the LLM client repeatedly

Benefit:

- Faster response time
- Lower repeated initialization overhead

### 3. Session memory: chat history in Streamlit

The app stores messages in:

- `st.session_state.messages`

Purpose:

- Preserve the visible chat within a single browser session
- Re-render previous user and assistant messages in the UI

Important limitation:

- This is UI/session memory only
- It is not fed back into retrieval as long-term conversational memory
- If the session resets, this history is lost

### 4. Prompt context memory

For each user question, the app builds a temporary context by joining the retrieved documents and injecting them into the prompt template.

Purpose:

- Give the LLM grounded context for the current answer

Lifetime:

- Exists only for the current request
- Not stored after the response is generated

## Installation Guide

### Prerequisites

Make sure you have:

- Python 3.11 or newer
- `pip` or `uv`
- A Groq API key for the Streamlit app
- Optionally, a Hugging Face token for the CLI prototype

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ChatPDF
```

### 2. Create and activate a virtual environment

Using Python:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Using `pip`:

```bash
pip install -r requirements.txt
```

Or using `uv`:

```bash
uv sync
```

### 4. Create the environment file

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
```

Notes:

- `GROQ_API_KEY` is required for `medibot.py`
- `HF_TOKEN` is only needed for `connect_memory_with_llm.py`

### 5. Add your PDF files

Place one or more PDF files inside:

```text
data/
```

### 6. Build the vector store

Run:

```bash
python create_memory_for_llm.py
```

This will:

- Load PDFs from `data/`
- Split them into chunks
- Generate embeddings
- Save the FAISS index in `vectorstore/db_faiss`

### 7. Start the Streamlit app

```bash
streamlit run medibot.py
```

Then open the local URL shown by Streamlit in your browser.

## Usage Guide

### Streamlit app

Use the chat box to ask questions about the ingested PDF content.

Example questions:

- What are the common symptoms described in this document?
- Summarize the treatment guidance from the PDF.
- What does the document say about diagnosis?

### CLI prototype

If you want to test the retrieval chain from the terminal:

```bash
python connect_memory_with_llm.py
```

Then type a query when prompted.

## File Responsibilities

### `medibot.py`

Main application file.

Responsibilities:

- Loads environment variables
- Loads FAISS vector store
- Creates Groq LLM client
- Retrieves relevant context
- Generates answers
- Renders the Streamlit chat interface

### `create_memory_for_llm.py`

Offline ingestion script.

Responsibilities:

- Loads PDFs from the `data/` directory
- Splits text into chunks
- Generates embeddings
- Saves the FAISS vector database locally

### `connect_memory_with_llm.py`

Command-line prototype / alternate retrieval path.

Responsibilities:

- Loads the saved FAISS index
- Connects it to a Hugging Face hosted LLM
- Runs a RetrievalQA chain
- Prints the answer and source documents

### `main.py`

Currently a placeholder file and not part of the main application flow.

## Data Flow

### Index creation flow

1. PDFs are loaded from `data/`
2. Documents are split into chunks
3. Chunks are embedded
4. Embeddings are stored in FAISS

### Question-answer flow

1. User enters a question in Streamlit
2. FAISS retrieves the top relevant chunks
3. Retrieved text is inserted into a prompt
4. The LLM generates a grounded answer
5. The answer is shown in the chat interface

## Configuration Details

### Embedding model

- `sentence-transformers/all-MiniLM-L6-v2`

### Retrieval configuration

- Top-k retrieval: `3`

### Chunking configuration

- Chunk size: `500`
- Chunk overlap: `50`

### LLM configuration in `medibot.py`

- Provider: Groq
- Model: `openai/gpt-oss-120b`
- Temperature: `0.0`

### LLM configuration in `connect_memory_with_llm.py`

- Provider: Hugging Face Endpoint
- Model: `mistralai/Mistral-7B-Instruct-v0.3`
- Temperature: `0.5`

## Troubleshooting

### `GROQ_API_KEY is missing from the environment`

Cause:
The Streamlit app could not find your Groq API key.

Fix:

- Add `GROQ_API_KEY` to `.env`
- Restart the app after updating the file

### FAISS index not found

Cause:
The vector store has not been created yet.

Fix:

```bash
python create_memory_for_llm.py
```

### No PDFs are being indexed

Cause:
The `data/` folder is empty or contains files that do not match `*.pdf`.

Fix:

- Place valid PDF files in `data/`
- Re-run the ingestion script

### Slow first run

Cause:

- Embedding model download
- FAISS load
- LLM client initialization

Fix:

- This is expected on first setup
- Later runs are faster because Streamlit caches resources

## Current Limitations

- The chat history is session-based and not true conversational memory
- The system does not currently cite source passages in the Streamlit UI
- The app is tuned for local PDFs and not for live document updates
- There are no automated tests in the repository yet
- `main.py` is not wired into the actual app flow

## Recommended Next Improvements

- Add source citation display in the Streamlit response
- Add a document re-index button in the UI
- Add support for multiple document collections
- Add tests for ingestion and retrieval behavior
- Add Docker support for easier deployment
- Add stronger error handling for empty retrieval results

## Summary

This project is a compact RAG-based medical PDF assistant. Its core workflow is:

1. Ingest PDFs
2. Convert them into embeddings
3. Store them in FAISS
4. Retrieve relevant chunks for a user question
5. Ask an LLM to answer using that retrieved context

If you want to run the project today, the main path is:

1. Install dependencies
2. Set `GROQ_API_KEY` in `.env`
3. Put PDFs into `data/`
4. Run `python create_memory_for_llm.py`
5. Start the UI with `streamlit run medibot.py`
