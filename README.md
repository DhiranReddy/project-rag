# 🚀 Azure RAG System with MongoDB & LangGraph# 🚀 Azure RAG System - Modular Architecture



A powerful Retrieval-Augmented Generation (RAG) system that combines **Azure OpenAI**, **MongoDB Atlas Vector Search**, and **LangGraph workflows** to answer questions about your documents.A production-ready Retrieval-Augmented Generation (RAG) system built with **Azure OpenAI**, **MongoDB Atlas**, and modular Python architecture for enterprise deployment.



## ✨ Features## 🏗️ Technology Stack



- 📄 **Local Document Processing**: Automatically processes documents from your local `documents/` folder- **Azure OpenAI Service** - GPT-3.5 Turbo & Text Embedding Ada-002

- 🧠 **Azure OpenAI Integration**: Uses GPT-3.5-turbo and text-embedding-ada-002 for intelligent responses- **MongoDB Atlas** - Vector database with cosine similarity search

- 🗄️ **MongoDB Vector Storage**: Efficient vector search with MongoDB Atlas- **LangGraph** - Advanced AI workflow orchestration

- 🔄 **LangGraph Workflows**: Structured workflows for reliable document processing- **Python 3.8+** - Core application framework

- 🌐 **Web Interface**: FastAPI-based REST API with interactive web UI

- 📊 **Real-time Monitoring**: Background service monitors for new documents every 5 minutes## 📁 Project Structure

- 🎯 **High Accuracy**: Context-aware answers with confidence scoring

```

## 📋 Supported File Formatsproject-rag/

├── 📁 src/                    # Modular source code

- `.txt` - Text files│   ├── 🔧 config.py          # Azure configuration & environment management

- `.pdf` - PDF documents│   ├── 📄 document_processor.py # Multi-format document reading & chunking  

- `.docx` - Word documents│   ├── 🗄️ vector_store.py    # MongoDB operations & similarity search

- `.csv` - CSV files│   ├── 🔄 workflow.py        # LangGraph workflows & state management

- `.html`, `.htm` - HTML files│   ├── ⚡ system_check.py    # System diagnostics & health checks

- `.md` - Markdown files│   └── 📋 __init__.py        # Package initialization

├── 🌐 app.py                 # FastAPI web server & REST API

## 🚦 Quick Start├── 🚀 main.py                # CLI interface (alternative)

├── 📚 documents/             # Document storage folder

### 1. Prerequisites├── 🔐 .env.example           # Environment template (SAFE TO COMMIT)

├── 📦 requirements.txt       # Python dependencies

- **Python 3.8+**├── 🗃️ .gitignore            # Security-focused Git exclusions

- **Azure Subscription** with OpenAI Service└── 📖 README.md              # This documentation

- **MongoDB Atlas** account (free tier available)```



### 2. Installation## ⚡ Quick Start



```powershell### 1. **Prerequisites**

# Clone the repository

git clone <your-repo-url>You'll need:

cd rag- **Azure Subscription** with OpenAI Service access

- **Azure OpenAI Service** deployed with:

# Create virtual environment  - `text-embedding-ada-002` model

python -m venv .venv  - `gpt-35-turbo` model (or `gpt-4`)

.\.venv\Scripts\Activate.ps1  # Windows PowerShell- **MongoDB Atlas** account (free tier available) or local MongoDB

# source .venv/bin/activate   # Linux/Mac

### 2. **Installation**

# Install dependencies

pip install -r requirements.txt```powershell

```# Clone the repository

git clone https://github.com/DhiranReddy/project-rag.git

### 3. Configurationcd project-rag



Create a `.env` file with your credentials:# Create virtual environment

python -m venv .venv

```env.\.venv\Scripts\Activate.ps1  # Windows

# Azure OpenAI Configuration# source .venv/bin/activate   # Linux/Mac

AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/

AZURE_OPENAI_API_KEY=your-api-key# Install dependencies

AZURE_OPENAI_API_VERSION=2024-08-01-previewpip install -r requirements.txt

AZURE_DEPLOYMENT_NAME=text-embedding-ada-002```

AZURE_CHAT_DEPLOYMENT_NAME=gpt-35-turbo

### 3. **Configuration**

# MongoDB Atlas Configuration

MONGODB_CONNECTION_STRING=mongodb+srv://username:password@cluster.mongodb.net/Copy `.env.example` to `.env` and configure:

MONGODB_DATABASE_NAME=rag_documents

MONGODB_COLLECTION_NAME=document_chunks```env

# Azure OpenAI Configuration

# Local Documents FolderAZURE_OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com/

DOCUMENTS_FOLDER=./documentsAZURE_OPENAI_API_KEY=your-azure-openai-api-key

AZURE_OPENAI_API_VERSION=2024-08-01-preview

# Processing SettingsAZURE_DEPLOYMENT_NAME=text-embedding-ada-002

CHUNK_SIZE=1000AZURE_CHAT_DEPLOYMENT_NAME=gpt-35-turbo

CHUNK_OVERLAP=200

TOP_K=5# MongoDB Atlas Configuration

SIMILARITY_THRESHOLD=0.7MONGODB_CONNECTION_STRING=mongodb+srv://username:password@cluster.mongodb.net/?appName=rag-system

```MONGODB_PASSWORD=your-database-password

MONGODB_DATABASE_NAME=rag_documents

### 4. Add Your DocumentsMONGODB_COLLECTION_NAME=document_chunks



```powershell# GitHub Document Storage (Optional)

# Add your documents to the documents folderGITHUB_DOCS_REPO=DhiranReddy/project-rag

copy "C:\path\to\your\file.pdf" documents\GITHUB_DOCS_BRANCH=main

copy "C:\path\to\your\file.docx" documents\GITHUB_DOCS_FOLDER=documents

copy "C:\path\to\your\file.txt" documents\```

```

### 4. **Usage**

### 5. Run the System

#### Option 1: Simple RAG (Recommended for Quick Start)

**Option A: Web Interface (Recommended)**```powershell

# Add your documents to the documents/ folder

```powershell# Then run:

python app.pypython simple_rag.py

```

# The system will:

Then open your browser to:# 1. Auto-discover all documents in the folder

- **Web Interface**: http://localhost:8000# 2. Chunk and embed them to MongoDB

- **API Docs**: http://localhost:8000/docs# 3. Start an interactive Q&A session

```

**Option B: Simple CLI**

#### Option 2: Web Interface

```powershell```powershell

python simple_rag.py# Start the FastAPI web server

```python app.py



**Option C: Interactive CLI**# Access the web interface at: http://localhost:8000

# API documentation at: http://localhost:8000/docs

```powershell```

python main.py

```#### Option 3: Command Line Interface

```powershell

## 📚 Usage Examples# Run the interactive RAG system

python main.py

### Web Interface```



1. Open http://localhost:8000 in your browser### 5. **Adding Documents**

2. Type your question in the text box

3. Click "Ask Question"Simply place your files in the `documents/` folder:

4. View the AI-powered answer with confidence scores and sources

```powershell

### API Usage# Copy your files to the documents folder

Copy-Item "path\to\your\file.pdf" ".\documents\"

```python

import requests# Or create text files directly

"Your content here" | Out-File ".\documents\mydoc.txt"

response = requests.post(```

    "http://localhost:8000/query",

    json={The system automatically processes:

        "question": "What are the main topics covered in the documents?",- **Text files** (.txt, .md)

        "max_results": 5- **PDF documents** (.pdf)

    }- **Word documents** (.docx)

)- **CSV files** (.csv)

- **HTML files** (.html, .htm)

result = response.json()

print(result["response"])## 🚀 Core Features

print(f"Confidence: {result['confidence_score']:.1%}")

```- **📁 Local Document Processing** - Automatic file discovery from documents folder

- **🔄 Multi-format Support** (PDF, DOCX, TXT, CSV, HTML, MD)

### CLI Usage- **🧠 Azure OpenAI Integration** for embeddings and chat completion

- **🗄️ MongoDB Vector Storage** with cosine similarity search

```powershell- **⚡ LangGraph Workflows** for advanced AI orchestration  

python simple_rag.py- **🔍 System Diagnostics** with startup health checks

```- **💬 Interactive Q&A** with confidence scoring

- **🌐 Web Interface** - Modern web UI for easy interaction

Then ask questions interactively:- **� REST API** - Full API with Swagger documentation

```- **🏗️ Modular Architecture** for easy maintenance and testing

❓ Your question: What are the main topics in my documents?

```## 🏆 Benefits of Modular Design



## 🏗️ Project Structure- **🔧 Maintainability** - Each component has single responsibility

- **🧪 Testability** - Individual modules tested in isolation  

```- **📈 Scalability** - Easy to extend or replace components

rag/- **♻️ Reusability** - Modules imported and used independently

├── src/- **🐛 Debugging** - Issues isolated to specific modules

│   ├── config.py              # Configuration management

│   ├── document_processor.py  # Document reading & chunking## 📊 Module Overview

│   ├── vector_store.py        # MongoDB vector operations

│   ├── workflow.py            # LangGraph RAG workflows### 🔧 `src/config.py`

│   └── system_check.py        # Health checks- Centralized configuration management

├── documents/                  # Your documents go here- Azure OpenAI client factory

├── app.py                      # FastAPI web server- Environment variable validation

├── main.py                     # Interactive CLI

├── simple_rag.py               # Simple CLI interface### 📄 `src/document_processor.py`

├── quick_test.py               # Testing utility- Multi-format document reading (PDF, DOCX, CSV, HTML, TXT)

├── requirements.txt            # Python dependencies- Intelligent text chunking with overlap

└── .env                        # Configuration (create this)- File hash generation for deduplication

```

### 🗄️ `src/vector_store.py`

## 🔧 API Endpoints- MongoDB Atlas integration

- Batch embedding generation

- `GET /` - Web interface- Cosine similarity search with thresholds

- `POST /query` - Ask a question

- `GET /system/status` - System health check### 🔄 `src/workflow.py`

- `GET /documents/list` - List all documents- LangGraph state machine workflows

- `GET /documents/status` - Processing status- Document processing pipeline

- `POST /documents/rechunk` - Manually re-process documents- Response generation with source attribution

- `GET /health` - Simple health check

- `GET /docs` - Interactive API documentation### ⚡ `src/system_check.py`

- Environment validation

## 🧪 Testing- Database connectivity testing

- Dependency verification

```powershell

# Quick system test## 🔧 Configuration Options

python quick_test.py

All settings configurable via environment variables:

# Run web server in test mode

python app.py- `CHUNK_SIZE`: Text chunk size (default: 1000)

```- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)  

- `DEFAULT_TOP_K`: Number of search results (default: 5)

## 📊 How It Works- `SIMILARITY_THRESHOLD`: Minimum similarity score (default: 0.7)

- `DOCUMENTS_FOLDER`: Path to documents (default: ./documents)

1. **Document Processing**: Files in `documents/` folder are read and split into chunks

2. **Embedding**: Each chunk is embedded using Azure OpenAI's text-embedding-ada-002## 📚 Supported File Formats

3. **Vector Storage**: Embeddings are stored in MongoDB Atlas with metadata

4. **Query Processing**: Questions are embedded and similar chunks are retrieved- **Text Files**: `.txt`, `.md`

5. **Answer Generation**: GPT-3.5-turbo generates answers based on relevant chunks- **Documents**: `.pdf`, `.docx`

6. **Monitoring**: Background service checks for new documents every 5 minutes- **Data Files**: `.csv`

- **Web Files**: `.html`, `.htm`

## 🔒 Security

## 🛡️ Security Best Practices

- Never commit `.env` file (it's in `.gitignore`)

- Use environment variables for all secrets- ✅ Environment variables for sensitive data

- MongoDB connection strings should use secure passwords- ✅ `.env` files excluded from version control

- Azure OpenAI API keys should be rotated regularly- ✅ Azure Key Vault integration ready

- ✅ No hardcoded credentials

## 🛠️ Troubleshooting- ✅ Production-ready logging



**No documents found:**## 📊 Performance Metrics

- Ensure documents are in the `documents/` folder

- Check supported file formatsThe system provides detailed analytics:

- Verify file permissions- **Confidence Score**: AI response confidence (0-100%)

- **Source Attribution**: Number of document chunks used

**MongoDB connection error:**- **Processing Time**: End-to-end response time

- Check `MONGODB_CONNECTION_STRING` in `.env`- **Document Coverage**: Files contributing to answers

- Verify network access to MongoDB Atlas

- Ensure database user has read/write permissions## 🚀 Deployment Options



**Azure OpenAI error:**### Local Development

- Verify `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT````powershell

- Check that models are deployed: `text-embedding-ada-002` and `gpt-35-turbo`python main.py

- Ensure API version matches: `2024-08-01-preview````



**Low confidence scores:**### Azure Container Instances

- Add more relevant documentsReady for containerization with Docker

- Reduce `SIMILARITY_THRESHOLD` in `.env`

- Increase `TOP_K` to retrieve more chunks### Azure Functions

Serverless deployment compatible

## 📝 Configuration Options

### Azure App Service

| Variable | Default | Description |Web application deployment ready

|----------|---------|-------------|

| `DOCUMENTS_FOLDER` | `./documents` | Local folder for documents |## 🆘 Troubleshooting

| `CHUNK_SIZE` | `1000` | Characters per chunk |

| `CHUNK_OVERLAP` | `200` | Overlap between chunks |### Common Issues

| `TOP_K` | `5` | Number of chunks to retrieve |

| `SIMILARITY_THRESHOLD` | `0.7` | Minimum similarity score |1. **Azure OpenAI Errors**: 

| `MONGODB_DATABASE_NAME` | `rag_documents` | Database name |   - Verify endpoint and API key

| `MONGODB_COLLECTION_NAME` | `document_chunks` | Collection name |   - Check model deployments exist

   - Ensure quota availability

## 🚀 Advanced Usage

2. **MongoDB Connection**:

### Manual Re-chunking   - Verify connection string format

   - Check network access rules

```python   - Test credentials

# Force re-process all documents

import requests3. **Missing Dependencies**:

response = requests.post("http://localhost:8000/documents/rechunk?force=true")   ```powershell

```   pip install -r requirements.txt

   ```

### Custom Chunking Strategy

4. **Document Processing**:

Edit `src/config.py` to adjust chunking parameters:   - Supported formats: PDF, DOCX, TXT, CSV, HTML

```python   - Check file permissions

chunk_size: int = 1500  # Larger chunks   - Verify file encoding

chunk_overlap: int = 300  # More overlap

```### Quick Diagnostics

```powershell

## 📄 License# Run system test to identify issues

python main.py --test

This project is licensed under the MIT License.```



## 🤝 Contributing## 💡 Example Usage



Contributions are welcome! Please ensure:### Interactive Session

- Code follows PEP 8 style guide```

- All tests pass❓ Ask a question about your documents (or 'quit' to exit): 

- Documentation is updated> What are the main topics covered in the documents?

- No secrets in commits

🔄 Processing...

## 📞 Support📊 Confidence: 85.2%

📚 Sources: 5 chunks from 3 documents

For issues and questions:

1. Check the troubleshooting section💬 The documents cover several key topics including:

2. Review API documentation at `/docs`1. Machine Learning fundamentals and best practices

3. Check system status at `/system/status`2. Python programming concepts and techniques

4. Review logs for detailed error messages3. AI system architecture and implementation...

```

---

### Adding Your Documents

**Made with ❤️ using Azure OpenAI, MongoDB Atlas, and LangGraph**1. **Place files** in the `documents/` folder:

   ```powershell
   Copy-Item "myfile.pdf" ".\documents\"
   ```
2. **Run the system** - it automatically processes new documents:
   ```powershell
   python simple_rag.py
   ```
3. **Ask questions** about your content!

## 📄 License

This project is provided for educational and development purposes.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

- **Azure OpenAI**: [Official Documentation](https://docs.microsoft.com/azure/cognitive-services/openai/)
- **MongoDB Atlas**: [Support Portal](https://support.mongodb.com/)
- **Issues**: [GitHub Issues](https://github.com/DhiranReddy/project-rag/issues)
