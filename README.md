# RAG Knowledge Assistant

A full-stack Retrieval-Augmented Generation (RAG) application that enables users to ask natural-language questions about a collection of documents and receive context-grounded answers with source citations.

The project combines semantic search, keyword-based retrieval, hybrid ranking, context construction, and Large Language Model (LLM) generation to produce answers grounded in retrieved document evidence.

It features a Python-based RAG engine, a FastAPI backend, and a Next.js frontend.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
6. [Project Structure](#project-structure)
7. [Prerequisites](#prerequisites)
8. [Clone the Repository](#clone-the-repository)
9. [Backend Setup](#backend-setup)
10. [Frontend Setup](#frontend-setup)
11. [Running the Application](#running-the-application)
12. [Using the Application](#using-the-application)
13. [API Documentation](#api-documentation)
14. [Document Ingestion](#document-ingestion)
15. [Configuration](#configuration)
16. [Testing](#testing)
17. [Updating an Existing Clone](#updating-an-existing-clone)
18. [Important Notes](#important-notes)
19. [Future Improvements](#future-improvements)
20. [Author](#author)

---

## Project Overview

Large language models can generate fluent answers, but they may produce inaccurate information or make claims that are not supported by the documents a user wants to investigate.

Retrieval-Augmented Generation addresses this limitation by retrieving relevant information from an external knowledge base before generating an answer.

This project implements a document-based RAG system that:

1. Processes and structures documents.
2. Divides document content into manageable chunks.
3. Generates dense vector embeddings for semantic retrieval.
4. Builds a BM25 keyword retrieval index.
5. Combines semantic and keyword retrieval through hybrid search.
6. Constructs a context from the most relevant retrieved evidence.
7. Sends the context and user question to a generative model.
8. Produces an answer with source references.
9. Validates citation identifiers against the retrieved evidence.

The system is designed to support multiple documents rather than relying on a single hardcoded source.

### Current knowledge base

The development corpus contains two PDF documents:

- `CCS00017022-JEREMIAH CCS413 (2).pdf`
- `TALES OF MULEMBE rag.pdf`

The retrieval artifacts are generated from the processed documents and stored locally.

The application can be extended to support additional documents through its ingestion and preprocessing pipeline.

---

## Key Features

### 1. Document Processing

- PDF document ingestion.
- Structured document extraction.
- Identification of headings and document elements.
- Text chunking for retrieval.
- Chunk metadata preservation.
- Support for processing multiple documents.

### 2. Dense Semantic Retrieval

The application uses the BGE-M3 embedding model:

`BAAI/bge-m3`

The model converts document chunks and user questions into dense numerical vectors.

Semantic retrieval compares these vectors to identify passages with similar meanings, even when they do not share exactly the same words.

### 3. BM25 Keyword Retrieval

The system also implements BM25 using `rank_bm25`.

BM25 retrieves passages based on lexical relevance, making it useful when a query contains specific technical terms, names, identifiers, or phrases.

### 4. Hybrid Retrieval

The application combines dense semantic retrieval and BM25 keyword retrieval.

The current retrieval configuration uses:

| Component | Weight |
|---|---:|
| Dense semantic retrieval | 0.70 |
| BM25 keyword retrieval | 0.30 |

The individual retrieval scores are normalized before weighted score fusion.

This approach combines the semantic understanding of dense embeddings with the exact-term matching strengths of BM25.

### 5. Context Construction

Retrieved passages are assembled into a context supplied to the language model.

The context builder:

- Includes source identifiers.
- Preserves relevant document metadata.
- Tracks token usage.
- Respects a configurable context budget.
- Excludes passages that cannot fit within the remaining budget.

The current context budget is 2,000 tokens.

### 6. Grounded Answer Generation

The application uses Google's Gemini API for answer generation.

The language model receives:

- The user's question.
- The retrieved document evidence.
- Instructions to answer using the provided evidence.
- Instructions to cite supporting sources.

The system is designed to abstain when the available evidence is insufficient to answer a question reliably.

### 7. Citation Validation

Generated answers are checked for citation identifier integrity.

For example:

`[S1]`, `[S2]`, `[S3]`

The validation process checks whether cited source identifiers exist in the source map provided to the generation process.

**Important:** Citation identifier validation confirms that references point to available sources. It does not independently establish that every cited passage semantically supports the associated claim.

### 8. FastAPI Backend

The RAG engine is exposed through a REST API.

The backend provides:

- Health-check functionality.
- Question submission.
- Answer generation.
- Source information.
- Retrieval and generation metrics.
- Citation validation information.

### 9. Next.js Frontend

The frontend provides an interactive chat interface with:

- Conversation management.
- New conversation functionality.
- Conversation deletion.
- Markdown answer rendering.
- Source inspection.
- Retrieval metrics.
- Backend connection status.
- Loading indicators.
- Local conversation persistence using browser local storage.
- Responsive layout.

---

## System Architecture

The application follows a modular architecture.

```text
                         USER
                           |
                           v
                  NEXT.JS FRONTEND
                           |
                           | HTTP Request
                           v
                    FASTAPI BACKEND
                           |
                           v
                    RAG APPLICATION
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
          BGE-M3          BM25        CONTEXT
         EMBEDDING       RETRIEVAL    BUILDER
             |             |             |
             +-------------+             |
                           |             |
                           v             v
                     HYBRID RANKING
                           |
                           v
                   RETRIEVED EVIDENCE
                           |
                           v
                    GEMINI GENERATION
                           |
                           v
                  CITATION VALIDATION
                           |
                           v
                    API RESPONSE
                           |
                           v
                   NEXT.JS FRONTEND
                           |
                           v
                         USER
```

### Offline document processing

Document processing is performed separately from normal question answering.

```text
             PDF DOCUMENTS
                    |
                    v
             DOCUMENT INGESTION
                    |
                    v
             DOCUMENT EXTRACTION
                    |
                    v
              PREPROCESSING
                    |
                    v
                CHUNKING
                    |
                    v
             DENSE EMBEDDINGS
                    |
                    +------------------+
                    |                  |
                    v                  v
              VECTOR STORE        BM25 INDEX
                    |                  |
                    +--------+---------+
                             |
                             v
                     SAVED ARTIFACTS
```

The generated artifacts are loaded by the application when it starts.

This avoids rebuilding document embeddings and retrieval indexes every time a user asks a question.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Dense embedding model | BGE-M3 |
| Embedding framework | Sentence Transformers |
| Keyword retrieval | BM25 |
| BM25 implementation | rank-bm25 |
| Numerical computation | NumPy |
| Model generation | Google Gemini API |
| Tokenization | Hugging Face Transformers |
| Backend | FastAPI |
| API server | Uvicorn |
| Backend validation | Pydantic |
| Frontend | Next.js |
| Frontend language | TypeScript |
| UI styling | Tailwind CSS |
| Markdown rendering | React Markdown |
| Markdown extensions | remark-gfm |
| Icons | Lucide React |
| Testing | pytest |
| Environment configuration | python-dotenv |

---

## How the RAG Pipeline Works

### Step 1: Document ingestion

Documents are supplied to the ingestion pipeline.

The pipeline extracts document content and converts it into a structured representation that can be processed further.

### Step 2: Document chunking

The extracted content is divided into smaller, overlapping chunks.

Current chunking configuration:

| Parameter | Value |
|---|---:|
| Maximum chunk size | 500 tokens |
| Chunk overlap | 50 tokens |
| Minimum chunk size | 100 tokens |

Chunking makes it possible to retrieve specific sections of a document instead of passing entire documents to the language model.

### Step 3: Embedding generation

BGE-M3 converts each document chunk into a 1,024-dimensional vector.

These vectors represent the semantic content of the chunks.

The resulting embedding matrix is stored locally and reused during retrieval.

### Step 4: Keyword indexing

The same document chunks are indexed using BM25.

This provides an independent retrieval mechanism based on lexical matching.

### Step 5: User query processing

When a user submits a question:

1. The question is embedded using BGE-M3.
2. Dense similarity scores are calculated.
3. BM25 calculates keyword relevance scores.
4. The two retrieval results are normalized.
5. Their scores are combined using weighted fusion.
6. The highest-ranked candidates are selected.

### Step 6: Context construction

The most relevant retrieved passages are assembled into a context.

The context builder observes the configured token budget and maintains source information for citation generation.

### Step 7: Answer generation

The question and retrieved context are sent to Gemini.

The model generates an answer based on the available evidence and includes source references where appropriate.

### Step 8: Citation integrity validation

The generated citation identifiers are checked against the source map.

The API then returns the answer, source information, and relevant execution metrics to the frontend.

---

## Project Structure

The repository is organized into backend, frontend, preprocessing, retrieval, and testing components.

```text
rag-knowledge-assistant/
│
├── data/
│   ├── raw/
│   │   └── Original documents
│   │
│   ├── processed/
│   │   ├── Structured documents
│   │   └── Generated chunks
│   │
│   └── artifacts/
│       ├── chunks.json
│       ├── Vector embeddings
│       ├── BM25 index
│       └── Retrieval metadata
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── app/
│   │   │   ├── globals.css
│   │   │   ├── layout.tsx
│   │   │   └── page.tsx
│   │   │
│   │   ├── components/
│   │   │   └── chat-interface.tsx
│   │   │
│   │   ├── lib/
│   │   │   └── api.ts
│   │   │
│   │   └── types/
│   │       └── chat.ts
│   │
│   ├── .env.local
│   ├── package.json
│   └── tsconfig.json
│
├── scripts/
│   └── Document processing and chunking scripts
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   │
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrievals.py
│   ├── generation.py
│   ├── evaluation.py
│   ├── api.py
│   │
│   └── Other supporting modules
│
├── tests/
│   └── Automated test suite
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: The tree illustrates the main project organization. Individual artifact filenames and supporting scripts may differ depending on the repository version and the documents processed.*

---

## Prerequisites

Before installing the project, ensure your machine has the following:

| Requirement | Purpose |
|---|---|
| Git | Clone and update the repository |
| Python 3.11+ | Run the backend and RAG engine |
| Node.js 22+ | Run the Next.js frontend |
| npm | Install frontend dependencies |
| Google Gemini API key | Enable LLM answer generation |
| Internet connection | Install dependencies and download model files |

The project was developed and tested using Python 3.14.5 and Node.js 22.22.2.

A machine with sufficient RAM is recommended because BGE-M3 is loaded locally.

The embedding model can run on CPU; a dedicated GPU is not required.

---

## Clone the Repository

Open a terminal and navigate to the directory where you want to store the project.

```bash
git clone https://github.com/switchtech254-crypto/rag-knowledge-assistant.git
```

Navigate into the project:

```bash
cd rag-knowledge-assistant
```

Replace `YOUR_USERNAME` with the actual GitHub username and repository URL.

If you already have a local clone, update it instead:

```bash
cd rag-knowledge-assistant
git pull origin main
```

If your default branch has a different name, replace `main` with the correct branch.

---

## Backend Setup

### 1. Create a Python virtual environment

From the project root:

```bash
python -m venv venv
```

Activate it on Linux:

```bash
source venv/bin/activate
```

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root.

```bash
touch .env
```

Add the following configuration:

```env
GEMINI_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace the placeholder with your own Gemini API key.

You can obtain an API key through Google AI Studio:

https://aistudio.google.com/apikey

**Security warning:** Never commit your `.env` file or expose your API key in frontend code, GitHub, or screenshots.

### 4. Prepare retrieval artifacts

The backend requires precomputed document-processing artifacts.

The expected artifacts include:

- Processed document chunks.
- Dense embedding vectors.
- BM25 retrieval index.
- Associated metadata and configuration files.

If the repository includes these artifacts, verify that they are present in the expected location.

If they are not included, run the document ingestion and preprocessing pipeline using the project's available scripts.

The application cannot retrieve information from documents whose chunks and retrieval indexes have not been generated.

### 5. Start the FastAPI backend

From the project root:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The API should become available at:

```text
http://127.0.0.1:8000
```

Verify the backend health endpoint:

```text
http://127.0.0.1:8000/health
```

---

## Frontend Setup

Open a second terminal window.

Navigate to the frontend directory:

```bash
cd rag-knowledge-assistant/frontend
```

### 1. Install Node.js dependencies

```bash
npm install
```

### 2. Configure the frontend API URL

Create or update `.env.local` inside the frontend directory:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

This tells the frontend where to send requests to the FastAPI backend.

### 3. Start the Next.js development server

```bash
npm run dev
```

The frontend should become available at:

```text
http://localhost:3000
```

Open the address in your browser.

---

## Running the Application

The application requires both the backend and frontend to be running.

### Terminal 1: Backend

```bash
cd rag-knowledge-assistant

source venv/bin/activate

uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### Terminal 2: Frontend

```bash
cd rag-knowledge-assistant/frontend

npm run dev
```

### Application URLs

| Service | URL |
|---|---|
| Next.js frontend | http://localhost:3000 |
| FastAPI backend | http://127.0.0.1:8000 |
| API health check | http://127.0.0.1:8000/health |
| Interactive API documentation | http://127.0.0.1:8000/docs |

---

## Using the Application

Once both services are running:

1. Open `http://localhost:3000`.
2. Confirm that the backend connection indicator shows that the API is available.
3. Enter a question related to the documents in the knowledge base.
4. Submit the question.
5. Wait for the retrieval and generation process to complete.
6. Review the generated answer.
7. Inspect the source references and retrieval information.
8. Start a new conversation when necessary.

Example questions:

```text
What is the proposed architecture of the network anomaly detection system?
```

```text
Which datasets are used to evaluate the network anomaly detection model?
```

```text
What are the main components of the proposed system?
```

```text
Explain the role of the feature engineering component.
```

The quality of answers depends on the contents of the ingested documents and the relevance of the retrieved evidence.

---

## API Documentation

The backend exposes a REST API through FastAPI.

### Health check

**Endpoint:**

```http
GET /health
```

Used to check whether the backend is available.

### Submit a question

**Endpoint:**

```http
POST /api/v1/chat
```

**Request body:**

```json
{
  "query": "What is the proposed architecture of the network anomaly detection system?"
}
```

**Response structure:**

The API returns a structured response containing fields such as:

- `answer`: Generated answer.
- `sources`: Retrieved source information.
- `answer_type`: Type of answer, such as a cited answer or abstention.
- `citation_integrity_passed`: Whether citation identifier validation succeeded.
- `invalid_citations`: Invalid citation identifiers, if any.
- `retrieval_metrics`: Information about retrieval results.
- `skipped_chunks`: Chunks excluded during context construction.
- `timings`: Retrieval, context construction, generation, and total execution times.

For the complete request and response schemas, start the backend and visit:

http://127.0.0.1:8000/docs

---

## Document Ingestion

The project separates document ingestion from question answering.

This is important because document processing and embedding generation can be computationally expensive.

When adding new documents:

1. Place the documents in the appropriate raw-data directory.
2. Run the document ingestion pipeline.
3. Extract and structure the document content.
4. Generate document chunks.
5. Generate dense embeddings.
6. Rebuild the BM25 index.
7. Update the associated retrieval artifacts.
8. Restart the backend.

The exact ingestion command depends on the available scripts and their arguments.

For the current development pipeline, inspect the scripts directory and the relevant command-line options before running ingestion.

**Important:** Whenever the knowledge base changes, ensure that all retrieval artifacts are rebuilt consistently. The chunks, embedding matrix, BM25 index, and metadata must refer to the same corpus.

---

## Configuration

The main configurable components include:

| Component | Current configuration |
|---|---|
| Embedding model | `BAAI/bge-m3` |
| Embedding dimensions | 1,024 |
| Dense retrieval weight | 0.70 |
| BM25 retrieval weight | 0.30 |
| Maximum chunk size | 500 tokens |
| Chunk overlap | 50 tokens |
| Minimum chunk size | 100 tokens |
| Context budget | 2,000 tokens |
| Candidate retrieval depth | 20 |
| Generation provider | Google Gemini |

These values are development configurations and can be adjusted as the application evolves.

Changing the embedding model or embedding dimensions requires regenerating the document embeddings. Do not simply replace the model while retaining incompatible vectors.

---

## Testing

The backend uses pytest for automated testing.

From the project root, activate the virtual environment and run:

```bash
python -m pytest
```

For more detailed output:

```bash
python -m pytest -v
```

To run a specific test file:

```bash
python -m pytest tests/test_generation.py -v
```

To check Python syntax:

```bash
python -m py_compile src/api.py main.py
```

For the frontend, navigate to `frontend/` and run:

```bash
npm run lint
```

Build the production frontend:

```bash
npm run build
```

These checks help identify backend regressions, frontend linting problems, and production-build errors.

---

## Updating an Existing Clone

If you have already cloned the repository and want to retrieve the latest changes:

```bash
cd rag-knowledge-assistant

git pull origin main
```

Update Python dependencies:

```bash
source venv/bin/activate

pip install -r requirements.txt
```

Update frontend dependencies:

```bash
cd frontend

npm install
```

Restart both the backend and frontend after updating.

If an update changes the retrieval pipeline, model configuration, or artifact format, check whether existing artifacts need to be regenerated.

---

## Important Notes

### 1. API key requirements

A valid Google Gemini API key is required for answer generation.

Without it, the backend cannot complete requests that depend on Gemini.

### 2. Local embedding model

BGE-M3 is loaded locally.

The first run may take longer because the model may need to be downloaded from Hugging Face.

Subsequent runs can use the locally cached model.

### 3. Retrieval artifacts

The backend expects precomputed retrieval artifacts.

Cloning the source code alone does not automatically create the knowledge base.

If the artifacts are excluded from version control, they must be generated locally using the ingestion pipeline.

### 4. Local development

The current configuration is intended for local development.

The backend and frontend are configured to communicate through localhost.

### 5. Security

Before deploying this application publicly, additional production safeguards should be implemented, including:

- Authentication and authorization.
- API rate limiting.
- Production-grade secret management.
- Restricted CORS origins.
- HTTPS.
- Appropriate logging and monitoring.
- Persistent server-side conversation storage.

---

## Future Improvements

Potential areas for further development include:

- Streaming responses for a more interactive chat experience.
- Document upload and ingestion through the frontend.
- Support for additional document formats.
- Persistent conversation storage.
- User authentication and account management.
- Improved citation-to-evidence verification.
- Retrieval optimization and reranking.
- Expanded evaluation datasets.
- Production deployment and monitoring.
- Support for multiple independent knowledge bases.

These are possible extensions rather than requirements for running the current application.

---

## Author

**Jeremiah Wambua**

Computer Science | Machine Learning | Artificial Intelligence | Backend Development

GitHub: https://github.com/switchtech254-crypto

---

## Project Status

The project has a working local full-stack implementation consisting of:

- A document ingestion and preprocessing pipeline.
- Dense and BM25 retrieval.
- Hybrid search and context construction.
- Gemini-powered answer generation.
- Citation identifier validation.
- A FastAPI backend.
- A Next.js and TypeScript frontend.

The project demonstrates the implementation of a complete Retrieval-Augmented Generation workflow, from document processing to user-facing question answering.

**Built through experimentation, evaluation, debugging, and continuous learning.**