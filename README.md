# Atlas

**Ask questions across your own documents and get answers that name their sources.**

[Live app](https://atlas.dhiranreddy.cyou) · [API docs](https://atlas-rag-docs.duckdns.org/docs) · [Frontend repo](https://github.com/DhiranReddy/rag-frontend) · [Run it locally](#setup--launch)

I built Atlas to learn what a RAG app needs beyond a single-user demo: accounts, private documents per user, usage limits, payments and predictable failure handling.

| | |
|---|---|
| **Backend** | FastAPI, 18 documented routes |
| **Retrieval** | Vector search in MongoDB Atlas, limited to the signed-in user's documents |
| **Models** | Embeddings from Sentence-Transformers or Azure OpenAI; answers from Groq, Hugging Face or Azure OpenAI |
| **Accounts** | Email with one-time code, plus OAuth through Auth0 |
| **Payments** | Razorpay, with signed webhooks |

## The problem

Basic RAG demonstrations often stop after document upload and similarity search. A usable product also needs tenant isolation, identity, ingestion controls, persistent conversations, usage limits, payment state, failure handling, and source-grounded responses.

Atlas was designed around those additional constraints.

## System overview

```mermaid
flowchart LR
    U[Web client] --> A[Authentication layer]
    A --> API[FastAPI application]
    API --> I[Document ingestion]
    I --> P[Parsing and chunking]
    P --> V[(Vector index)]
    P --> D[(Application database)]
    API --> R[Vector retrieval]
    R --> V
    R --> D
    R --> L[LLM answer generation]
    L --> C[Answer with source citations]
    API --> Q[Usage and quota service]
    API --> B[Subscription and webhook service]
```

The diagram is intentionally technology-level rather than deployment-specific. Production network details and configuration are not published.

## Core capabilities

- Upload and process PDF, DOCX, TXT, Markdown, and CSV files
- Find relevant passages with vector search and a similarity cutoff
- Answer from the retrieved passages and return the source file names
- Use recent messages as context for follow-up questions
- Isolate documents and usage by authenticated user or workspace
- Enforce weekly upload and question limits on the free plan
- Support email OTP and OAuth-based authentication flows
- Process Razorpay payment and subscription webhooks
- Expose the backend through a documented REST API

## Engineering decisions

### Retrieval that still works without the vector index

Search runs on MongoDB's vector index first. If the index is unavailable or returns nothing above the similarity cutoff, Atlas compares embeddings in memory instead, so a missing index slows a query down rather than breaking it.

The limit of this design is exact terms. Pure vector search can miss IDs, names and codes, so adding keyword search alongside it is the natural next step.

### Sources are part of the response

Each chunk keeps its source file from upload through retrieval, and every answer returns the files it drew on. Sources are tracked per file today, not per page.

### Documents are treated as untrusted input

Uploaded text can contain instructions aimed at the model. Atlas separates document text from its own instructions, escapes markup that could break out of that boundary, and rejects questions that match known override phrases. This lowers the risk of prompt injection; it doesn't remove it.

### Tenant context is established server-side

Document access, usage limits and subscription state are resolved from authenticated identity. Client-supplied ownership identifiers are not treated as authorization.

### Payments are event-driven

The server sets the Pro price and tags each order with the account that created it. Before upgrading anyone, it checks Razorpay's signature, then fetches the order and payment from Razorpay to confirm the price, the account and that the payment went through. Payment links upgrade accounts only through signed webhook events.

## Public interface

The public API documentation demonstrates implemented routes for:

- Account registration, login, OTP verification, and OAuth exchange
- Document upload, listing, and deletion
- Retrieval and question answering
- Usage reporting
- Payment creation, verification, and webhook handling
- Service health checks

The interactive documentation is evidence of the interface, not an invitation to exercise destructive or administrative operations.

## What isn't done yet

- **No published quality numbers.** They should come from a fixed question set covering retrieval relevance, source correctness and unsupported claims.
- **Only the payment checks have tests** so far (`tests/test_payments.py`).
- **No keyword search** next to vector search.
- **No page-level sources.**

## What I learned

- Most of the work in a RAG product is data handling, identity and evaluation, not the model call.
- Source details have to survive every step, or the citations mean nothing.
- Keeping users' data separate has to be designed into storage and queries from the start.
- Limits and failure messages shape the experience as much as answer quality does.

## Status

Atlas is an independent portfolio project. The live app can take a moment to wake after a quiet period.

---

## Technology Stack
* **FastAPI** & **Uvicorn** - Async REST API server
* **MongoDB** - Document chunk storage and distinct collection queries
* **LangChain Text Splitters** - Text chunking with custom overlaps
* **Sentence-Transformers** or **Azure OpenAI** - Dynamic vector embedding generation
* **Groq**, **Hugging Face**, or **Azure OpenAI** - Independently configurable answer generation
* **PyPDF**, **python-docx**, **pandas**, **BeautifulSoup** - Custom file format parsers

---

## Project Structure
```
project-rag/
├── src/
│   ├── auth.py              # Cryptographic hash and JWT signature logic
│   ├── config.py            # Settings validation & directory builders
│   ├── processor.py         # Multi-format document parser and text splitter
│   └── vector_store.py      # MongoDB Atlas vector / Fallback cosine scans
├── .env.example             # Template for configuration environment variables
├── app.py                   # FastAPI main route registrations
├── Dockerfile               # Build configuration for API server container
├── docker-compose.yml       # Host orchestration for Docker environments
├── main.py                  # API dev server launcher with hot-reload
└── requirements.txt         # Project python dependencies
```

---

## Setup & Launch

### 1. Configure the Environment
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

To use local Hugging Face embeddings with Groq for answers:

```env
MODEL_PROVIDER=huggingface
CHAT_PROVIDER=groq
HUGGINGFACE_USE_INFERENCE_API=false
HUGGINGFACE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b
```

### 2. Local Startup
Ensure you have Python 3.9+ installed:
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
# venv\Scripts\activate   # On Windows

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

## REST API Endpoints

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

---

## Production Deployment to Oracle Cloud Infrastructure (OCI)

The backend is configured for continuous deployment (CD) via GitHub Actions directly to a remote Oracle Cloud VM instance running Ubuntu 24.04.

### 1. VM Ingress Port Configuration
For the backend API to be accessible, you must open port `8000` on your OCI Virtual Cloud Network (VCN):
1. Navigate to the **OCI Console** > **Virtual Cloud Networks**.
2. Select your VCN and click on **Security Lists**.
3. Add an **Ingress Rule**:
   - **Source Type**: `CIDR`
   - **Source CIDR**: `0.0.0.0/0` (or your specific IP range for restricted access)
   - **IP Protocol**: `TCP`
   - **Destination Port Range**: `8000`
   - **Description**: Allow access to RAG Backend API

---

### 2. Docker Setup on the VM
Before the CI/CD pipeline can build and deploy the container, Docker must be installed and configured on the VM to run without `sudo` privileges:

1. **Connect to your VM via SSH**:
   ```bash
   chmod 400 /path/to/your/ssh-key.key
   ssh -i /path/to/your/ssh-key.key ubuntu@<YOUR_VM_PUBLIC_IP>
   ```

2. **Install Docker Engine**:
   Use the official Docker convenience script to install Docker in one command:
   ```bash
   curl -fsSL https://get.docker.com | sh
   ```

3. **Grant Non-Sudo Permissions to User**:
   Add the default `ubuntu` user to the `docker` group so that the GitHub Action SSH runner can execute docker commands:
   ```bash
   sudo usermod -aG docker $USER && newgrp docker
   ```

4. **Verify Installation**:
   Ensure Docker is active and accessible:
   ```bash
   docker ps
   ```

---

### 3. GitHub Secrets Configuration
To enable the GitHub Actions workflow to log into the VM and push updates, go to your GitHub Repository > **Settings** > **Secrets and variables** > **Actions** and create the following repository secrets:

| Secret Name | Description |
| :--- | :--- |
| `OCI_SSH_KEY` | The full private key contents of your SSH key (`.key` or `.pem` file). |
| `OCI_HOST` | The public IP address of your Oracle VM instance. |
| `OCI_USERNAME` | The login user for the VM (usually `ubuntu`). |

---

### 4. CI/CD Deployment Architecture
On every push/pull-request to `main`, `master`, or `dev`, the GitHub Action workflow (`.github/workflows/ci.yml`) executes the following deployment steps:

1. **Local Security Scan**: Checks Python syntax and runs static security scans.
2. **Build and Tag Image**: Builds the Docker image on the fast GitHub Actions runner (7 GB RAM) and tags it safely with a lowercased name: `ghcr.io/<owner>/<repo>/rag-backend:latest`.
3. **Scan Built Image**: Runs the Trivy scanner against the built image to audit system packages and libraries.
4. **Push to GHCR**: Logs in to GitHub Container Registry (GHCR) and pushes the built image.
5. **VM Deploy (SSH)**: Connects to the remote Oracle VM over SSH and:
   - Logs in to `ghcr.io` using the temporary `GITHUB_TOKEN`.
   - Pulls the pre-built image (`docker pull`).
   - Stops and removes the existing `rag-backend` container if one is running.
   - Starts the container bound to host port `8000` using the local `.env` configuration file (`~/.env`).
   - Logs out of `ghcr.io`.
