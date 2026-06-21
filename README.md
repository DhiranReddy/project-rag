# RAG System Backend API Server

A high-performance FastAPI-based Retrieval-Augmented Generation (RAG) backend. It handles multi-format document reading, chunking, database insertion, and semantic querying utilizing custom JWT authentication and embeddings from sentence-transformers or Azure OpenAI.

---

## 🏗️ Technology Stack
* **FastAPI** & **Uvicorn** - Async REST API server
* **MongoDB** - Document chunk storage and distinct collection queries
* **LangChain Text Splitters** - Text chunking with custom overlaps
* **Sentence-Transformers** or **Azure OpenAI** - Dynamic vector embedding generation
* **PyPDF**, **python-docx**, **pandas**, **BeautifulSoup** - Custom file format parsers

---

## 📁 Project Structure
```
project-rag/
├── src/
│   ├── auth.py              # Cryptographic hash and JWT signature logic
│   ├── config.py            # Settings validation & directory builders
│   ├── processor.py         # Multi-format document parser and text splitter
│   └── vector_store.py      # MongoDB Atlas vector / Fallback cosine scans
├── documents/               # Storage for uploaded files (user-segregated)
├── .env.example             # Template for configuration environment variables
├── app.py                   # FastAPI main route registrations
├── Dockerfile               # Build configuration for API server container
├── docker-compose.yml       # Host orchestration for Docker environments
├── main.py                  # API dev server launcher with hot-reload
└── requirements.txt         # Project python dependencies
```

---

## ⚡ Setup & Launch

### 1. Configure the Environment
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

### 2. Local Startup
Ensure you have Python 3.9+ installed:
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
# .venv\Scripts\activate   # On Windows

# Install dependencies
pip install -r requirements.txt

# Run the FastAPI server
python main.py
```
The server will start at **http://localhost:8000**.
* **Interactive API docs (Swagger)**: http://localhost:8000/docs

### 3. Docker Startup
To spin up the service inside a container:
```bash
docker-compose up --build
```

---

## 🔧 REST API Endpoints

### Authentication
* `POST /auth/signup` - Register a new user account.
* `POST /auth/login` - Authenticate credentials and receive a JWT.
* `GET /auth/me` - Retrieve profile info for the authorized user.

### Document Management
* `GET /documents/list` - List metadata of all user documents.
* `POST /documents/upload` - Ingest and index new files.
* `DELETE /documents/{filename}` - Delete a document and purge its chunks.

### Querying
* `POST /query` - Input a question to fetch context and generate a RAG answer.
* `GET /health` - Fetch API health and provider check.
