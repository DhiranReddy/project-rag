# RAG System Backend API Server

A high-performance FastAPI-based Retrieval-Augmented Generation (RAG) backend. It handles multi-format document reading, chunking, database insertion, and semantic querying utilizing custom JWT authentication and embeddings from sentence-transformers or Azure OpenAI.

---

## 🏗️ Technology Stack
* **FastAPI** & **Uvicorn** - Async REST API server
* **MongoDB** - Document chunk storage and distinct collection queries
* **LangChain Text Splitters** - Text chunking with custom overlaps
* **Sentence-Transformers** or **Azure OpenAI** - Dynamic vector embedding generation
* **Groq**, **Hugging Face**, or **Azure OpenAI** - Independently configurable answer generation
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

---

## 🚀 Production Deployment to Oracle Cloud Infrastructure (OCI)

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
