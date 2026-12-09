<div align="center">

# Pedro

### *A small RAG system, built from the ground up.*

A lightweight, terminal-based document assistant that turns your `.txt` files into searchable vector embeddings and answers questions using only the retrieved document context.

<br />

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vector%20Search-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111111?style=for-the-badge)
![Project](https://img.shields.io/badge/Project-Learning%20%26%20Exploration-8A2BE2?style=for-the-badge)

</div>

---

## 🧭 Table of Contents

- [💡 Why Pedro?](#-why-pedro)
- [✨ Features](#-features)
- [🧩 How It Works](#-how-it-works)
- [🛠️ Engineering Decisions](#️-engineering-decisions)
- [📁 Project Structure](#-project-structure)
- [🚀 Getting Started](#-getting-started)
- [💬 Usage](#-usage)
- [⚙️ Configuration](#️-configuration)
- [🧪 Pipeline Testing & Performance Evaluation](#-pipeline-testing--performance-evaluation)
- [🔮 Possible Next Steps](#-possible-next-steps)

---

## 💡 Why Pedro?

RAG frameworks make it possible to build document-question-answering systems quickly. They provide ready-made components for loading documents, splitting text, generating embeddings, retrieving relevant content, and connecting everything to an LLM.

But when you're learning how RAG actually works, those abstractions can hide the mechanics that make the system function.

**Pedro started with a different goal: build the core RAG workflow yourself.**

Instead of using a prebuilt orchestration framework or vector database, Pedro implements the basic pipeline directly with Python, NumPy, and Ollama APIs. Building each step made the relationship between document processing, embeddings, similarity search, retrieval, and generation much easier to understand.

### The basic idea

A conventional framework can make the pipeline feel like a collection of ready-made calls:

```text
Documents → Framework Components → Retriever → LLM → Answer
```

Pedro makes those steps explicit:

```text
TXT Documents
     │
     ▼
Read & Split into Chunks
     │
     ▼
Generate Embeddings with Ollama
     │
     ▼
Store Vectors in a NumPy Array
     │
     ▼
Embed the User's Question
     │
     ▼
Cosine Similarity Search
     │
     ▼
Retrieve Top 3 Chunks
     │
     ▼
Build Context-Constrained Prompt
     │
     ▼
Generate Answer with Qwen 2.5
```

The result is intentionally small: a practical learning project that exposes the essential mechanics of a basic Retrieval-Augmented Generation workflow.

---

## ✨ Features

| Feature | Description |
| :--- | :--- |
| **Automatic TXT Loading** | Reads `.txt` files from the root-level `docs/` directory when the application starts. |
| **Paragraph-Based Chunking** | Splits each document at blank lines and prepares the resulting text chunks. |
| **Embedding Generation** | Uses Ollama's embedding API with `nomic-embed-text` to convert chunks into vectors. |
| **In-Memory Vector Storage** | Holds the generated embeddings in a NumPy array; no external vector database is required. |
| **Similarity-Based Retrieval** | Embeds each question and ranks document chunks using cosine similarity. |
| **Top-K Context Retrieval** | Selects the three highest-scoring chunks by default. |
| **Context-Grounded Responses** | Instructs the chat model to answer using the retrieved context and to report when the information is unavailable. |
| **Terminal Chat Interface** | Provides an interactive question-and-answer loop. |
| **Slash Commands** | Includes `/files` to list loaded documents and `/exit` to end the session. |
| **Windows Runner** | Includes `runner.bat` to create a virtual environment, install dependencies on first run, and launch the application. |

---

## 🧩 How It Works

Pedro follows a small, direct RAG pipeline. The retrieval and generation stages are separate: first it finds relevant document chunks, then it gives those chunks to the language model as context.

### 1. Document loading and chunking

At startup, Pedro scans the `docs/` directory for `.txt` files. Each file is split on blank lines (`\n\n`), producing paragraph-based chunks. Empty chunks are discarded, and remaining text is normalized by replacing internal newlines with spaces.

```python
for file in Path("docs").glob("*.txt"):
    chunks += [
        p.strip().replace("\n", ". ")
        for p in file.read_text(encoding="utf-8").split("\n\n")
        if p.strip()
    ]
```

This is a deliberately simple chunking strategy. It uses paragraph boundaries rather than token counts or overlapping windows.

### 2. Embedding generation

Each chunk is sent to Ollama's `/api/embed` endpoint using the `nomic-embed-text` model. The returned embeddings are converted into a NumPy array.

```python
chunk_vectors = embed(chunks)
```

The vectors remain in memory for the lifetime of the running process. Pedro does not currently persist an index between runs.

### 3. Similarity search

When a question arrives, Pedro generates an embedding for it and compares it against the stored document vectors using cosine similarity.

<p align="center">
  <strong>similarity(A, B) = (A · B) / (|A| × |B|)</strong>
</p>

The chunks are sorted by similarity score, and the top three are selected as the retrieval context.

```python
scores = chunk_vectors @ q / (
    np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q)
)

matching_chunks = [
    chunks[i] for i in np.argsort(scores)[::-1][:k]
]
```

### 4. Context-based answer generation

The retrieved chunks are joined into a context and included in a prompt sent to `qwen2.5:3b` through Ollama's `/api/chat` endpoint.

The prompt instructs the model to:

- Answer strictly using the supplied context.
- Say `I don't have information about it.` when the context does not contain the answer.
- Respond naturally to simple greetings and conversational messages.

This is a prompt-level grounding instruction, not a formal guarantee that an LLM can never produce unsupported information.

---

## 🛠️ Engineering Decisions

A few implementation choices are central to Pedro's learning-first design.

### 1. Implementing retrieval instead of hiding it behind a framework

**The decision:** The application directly handles embedding requests, vector storage, similarity scoring, ranking, and context construction.

**Why it matters:** These steps are the foundation of a basic RAG pipeline. Implementing them directly makes it easier to inspect what each stage receives and returns, and to understand how retrieval affects the final response.

### 2. NumPy for the vector index

**The decision:** Store all chunk embeddings in a NumPy array and calculate cosine similarity directly.

**Why it matters:** For a small collection of documents, this keeps the implementation compact and avoids introducing a separate vector database. It also makes the similarity calculation visible instead of hiding it behind a retriever abstraction.

**Trade-off:** The index is rebuilt at startup and kept in memory. This approach is intended for a small learning project, not a large or persistent document collection.

### 3. Ollama for embeddings and chat

**The decision:** Use Ollama's HTTP API for both embedding generation and text generation.

| Purpose | Model |
| :--- | :--- |
| Document and question embeddings | `nomic-embed-text` |
| Answer generation | `qwen2.5:3b` |

**Why it matters:** The application can keep its model interactions behind straightforward HTTP requests while the RAG pipeline itself remains implemented in Python.

### 4. Keep the pipeline small and inspectable

**The decision:** Use a single Python entry point and a small dependency set rather than introducing a larger application structure.

**Why it matters:** Pedro's main objective is to understand the moving parts of RAG. Keeping the code compact makes the complete flow easier to follow, modify, and experiment with.

---

## 📁 Project Structure

```text
Pedro/
├── 📁 docs/                  # Add the .txt documents to be indexed
├── 📄 main.py                # Document loading, RAG pipeline, and chat loop
├── 📄 requirements.txt       # Python dependencies
├── 📄 .env.example           # Environment variable template
├── 📄 runner.bat             # Windows setup and launch script
└── 📄 README.md              # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

Make sure you have:

- **Python** installed and available from your terminal.
- **Ollama** installed and running.
- The two models used by Pedro downloaded in Ollama:
  - `nomic-embed-text`
  - `qwen2.5:3b`

Pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

### 1. Clone the repository

Replace the placeholder with your repository URL:

```bash
git clone <YOUR_REPOSITORY_URL>
cd Pedro
```

### 2. Add your documents

Create a `docs/` directory in the project root and add the `.txt` files you want Pedro to search.

```text
Pedro/
└── docs/
    ├── company-info.txt
    ├── product-details.txt
    └── notes.txt
```

Pedro currently loads only `.txt` files directly inside `docs/`; it does not recursively scan subdirectories.

### 3. Configure the Ollama endpoint

Create a `.env` file in the project root by copying `.env.example`:

```ini
OLLAMA_URL_ENDPOINT=http://localhost:11434
```

Use the base URL of the Ollama server, without a trailing slash. If Ollama is running on another machine, set this variable to the reachable base URL of that server.

### 4. Install dependencies

Create and activate a virtual environment, then install the requirements:

```bash
python -m venv .venv
```

On Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
```

### 5. Run Pedro

On Windows, you can use the included runner:

```bat
runner.bat
```

The script creates `.venv` if it does not exist, installs dependencies when creating the environment for the first time, and runs `main.py`.

You can also launch the application manually after activating the virtual environment:

```bash
python main.py
```

---

## 💬 Usage

Once Pedro starts, ask questions about the documents in your `docs/` directory.

```text
-----------------------------------------------------------
    Hello, I'm Pedro, Your Personal Document Assistant.
-----------------------------------------------------------
    Commands :
        - "/exit"  : End Chat
        - "/files" : List Loaded Files
-----------------------------------------------------------

Ask : What is the company's headquarters?
Pedro : The headquarters is located in ...
```

### Available commands

| Command | Action |
| :--- | :--- |
| `/files` | Lists the `.txt` files loaded by Pedro. |
| `/exit` | Ends the chat session. |

### Asking questions

Ask natural-language questions about the indexed documents. Pedro retrieves the three most similar chunks by default and uses them as the context for the answer.

If the retrieved context does not contain the requested information, the prompt instructs the model to respond:

```text
I don't have information about it.
```

---

## ⚙️ Configuration

Pedro currently uses the following configuration:

| Setting | Value | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_URL_ENDPOINT` | Set in `.env` | Base URL for the Ollama API. |
| `CHAT_MODEL` | `qwen2.5:3b` | Generates the final response. |
| `EMBED_MODEL` | `nomic-embed-text` | Generates document and query embeddings. |
| Retrieval `k` | `3` | Number of chunks retrieved for each question. |

The model names and retrieval count are currently defined directly in `main.py`.

### Dependencies

The project uses a minimal Python dependency list:

```text
numpy
python-dotenv
requests
```

See [`requirements.txt`](requirements.txt) for the declared version constraints.

---

## 🧪 Pipeline Testing & Performance Evaluation

To evaluate Pedro beyond basic functionality, I created a sample company knowledge document containing factual information, numerical data, product descriptions, technical infrastructure, and intentionally missing information.

The document was indexed into **41 chunks**, followed by five test queries covering different retrieval and answer-generation scenarios.

### 1. Test Environment

| Parameter            | Configuration      |
| :------------------- | :----------------- |
| Indexed Documents    | 1 TXT file         |
| Total Indexed Chunks | **41**             |
| Embedding Model      | `nomic-embed-text` |
| Chat Model           | `qwen2.5:3b`       |
| Vector Storage       | NumPy Array        |
| Similarity Metric    | Cosine Similarity  |
| Retrieved Context    | Top 3 chunks       |

### 2. Test Cases & Results

| Test Scenario                     | Result | Evaluation                                                                                                 |
| :-------------------------------- | :----- | :--------------------------------------------------------------------------------------------------------- |
| Direct Factual Retrieval          | 10/10  | Correctly retrieved headquarters, founding year, and founders in one response.                             |
| Numerical & Eligibility Retrieval | 6/10   | Correctly identified the internship stipend but missed eligibility requirements available in the document. |
| Semantic & Comparative Retrieval  | 9/10   | Successfully compared two products across launch dates, purposes, and business functionalities.            |
| Cross-Section Knowledge Retrieval | 0/10   | Failed to retrieve relevant technical infrastructure information distributed across the document.          |
| Missing Information Detection     | 10/10  | Correctly rejected questions about undocumented employee benefits without inventing answers.               |

### 3. Overall Evaluation

<details> <summary><strong>Qualitative Performance Scores</strong></summary>

| Evaluation Category         |    Score   |
| :-------------------------- | :--------: |
| Direct Factual Retrieval    |    10/10   |
| Numerical Retrieval         |    6/10    |
| Semantic Retrieval          |    8/10    |
| Multi-Chunk Retrieval       |    5/10    |
| Hallucination Prevention    |    10/10   |
| **Overall RAG Performance** | **7.5/10** |

</details>

> **Overall Score: 7.5/10** — A qualitative assessment based on five manually tested queries, not a statistically measured benchmark.

### 4. Observations & Areas for Improvement

The testing revealed two interesting retrieval limitations:

**A. Partial Information Retrieval**

Pedro correctly retrieved the internship stipend but failed to include the eligibility requirements, even though they existed in the source document.

This suggests that relevant information may have been distributed across separate chunks, with the retriever selecting only the stipend-related content.

Potential improvements:

- Experiment with increasing `top_k` from 3 to 5.
- Introduce chunk overlap to preserve context across paragraph boundaries.
- Inspect retrieved chunks to identify which information is being missed.

**B. Cross-Section Retrieval**

Pedro failed to answer a question about NovaTech's existing technical infrastructure, despite the document containing relevant technologies and architectural information.

This highlights a potential limitation in retrieving information distributed across different sections of a document.

Potential areas to investigate:

- Similarity ranking and retrieval relevance.
- Chunk boundaries and document structure.
- Context construction before sending the prompt to the LLM.

### 5. Key Takeaway

The most interesting outcome wasn't the 7.5/10 score itself.

Pedro demonstrated that a relatively small, manually implemented RAG pipeline can retrieve direct facts, perform semantic comparisons, and reject questions when information is unavailable.

However, the failures also exposed an important distinction:

**Generating an accurate answer is only one part of RAG. Retrieving the right information in the first place is equally important.**

This experiment gave me a much clearer understanding of how chunking strategies, embedding similarity, retrieval depth, and context construction influence the final response—and where I can improve the pipeline next.

---

## 🔮 Possible Next Steps

These are potential improvements, not features currently implemented:

- [ ] Add configurable chunk size and chunk overlap.
- [ ] Persist embeddings and document metadata so the index does not need to be rebuilt on every launch.
- [ ] Add similarity-score thresholds to reduce irrelevant context retrieval.
- [ ] Add support for additional document formats such as PDF and DOCX.
- [ ] Improve request handling with timeouts and clearer Ollama connection errors.
- [ ] Make the chat model, embedding model, and retrieval count configurable through environment variables or CLI options.
- [ ] Add retrieval inspection to display the selected chunks and their similarity scores.

---

<div align="center">

**Built to understand RAG by building RAG.**

<sub>Pedro is a small, learning-focused project exploring the fundamentals of Retrieval-Augmented Generation without a prebuilt orchestration framework.</sub>

</div>
