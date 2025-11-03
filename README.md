# 🚀 Azure RAG System - Modular Architecture

A production-ready Retrieval-Augmented Generation (RAG) system built with **Azure OpenAI**, **MongoDB Atlas**, and modular Python architecture for enterprise deployment.

## 🏗️ Technology Stack

- **Azure OpenAI Service** - GPT-3.5 Turbo & Text Embedding Ada-002
- **MongoDB Atlas** - Vector database with cosine similarity search
- **LangGraph** - Advanced AI workflow orchestration
- **Python 3.8+** - Core application framework

## 📁 Project Structure

```
project-rag/
├── 📁 src/                    # Modular source code
│   ├── 🔧 config.py          # Azure configuration & environment management
│   ├── 📄 document_processor.py # Multi-format document reading & chunking  
│   ├── 🗄️ vector_store.py    # MongoDB operations & similarity search
│   ├── 🔄 workflow.py        # LangGraph workflows & state management
│   ├── ⚡ system_check.py    # System diagnostics & health checks
│   └── 📋 __init__.py        # Package initialization
├── 🌐 app.py                 # FastAPI web server & REST API
├── 🚀 main.py                # CLI interface (alternative)
├── 📚 documents/             # Document storage folder
├── 🔐 .env.example           # Environment template (SAFE TO COMMIT)
├── 📦 requirements.txt       # Python dependencies
├── 🗃️ .gitignore            # Security-focused Git exclusions
└── 📖 README.md              # This documentation
```

## ⚡ Quick Start

### 1. **Prerequisites**

You'll need:
- **Azure Subscription** with OpenAI Service access
- **Azure OpenAI Service** deployed with:
  - `text-embedding-ada-002` model
  - `gpt-35-turbo` model (or `gpt-4`)
- **MongoDB Atlas** account (free tier available)

### 2. **Installation**

```powershell
# Clone the repository
git clone https://github.com/DhiranReddy/project-rag.git
cd project-rag

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows
# source .venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 3. **Configuration**

Copy `.env.example` to `.env` and configure:

```env
# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-azure-openai-api-key
AZURE_OPENAI_API_VERSION=2024-08-01-preview
AZURE_DEPLOYMENT_NAME=text-embedding-ada-002
AZURE_CHAT_DEPLOYMENT_NAME=gpt-35-turbo

# MongoDB Atlas Configuration
MONGODB_CONNECTION_STRING=mongodb+srv://username:password@cluster.mongodb.net/?appName=rag-system
MONGODB_PASSWORD=your-database-password
MONGODB_DATABASE_NAME=rag_documents
MONGODB_COLLECTION_NAME=document_chunks

# GitHub Document Storage (Optional)
GITHUB_DOCS_REPO=DhiranReddy/project-rag
GITHUB_DOCS_BRANCH=main
GITHUB_DOCS_FOLDER=documents
```

### 4. **Usage**

#### Option 1: Web Interface (Recommended)
```powershell
# Start the FastAPI web server
python app.py

# Access the web interface at: http://localhost:8000
# API documentation at: http://localhost:8000/docs
```

#### Option 2: Command Line Interface
```powershell
# Run the interactive RAG system
python main.py
```

### 5. **Adding Documents**

#### Local Documents:
Place files in the `documents/` folder

#### URL Documents (Free & Scalable):
- **GitHub**: Files from your repository are automatically accessible
- **Google Drive**: Share files publicly and use the URLs
- **Dropbox**: Create public links for your files
- **Direct URLs**: Any publicly accessible file URL

Use the web interface or API to add URL documents!

## 🚀 Core Features

- **🌐 Web Interface** - Modern web UI for easy interaction
- **🔗 REST API** - Full API with Swagger documentation
- **� URL Document Storage** - Load documents from GitHub, Google Drive, Dropbox
- **�🔄 Multi-format document processing** (PDF, DOCX, TXT, CSV, HTML)
- **🧠 Azure OpenAI integration** for embeddings and chat completion
- **🗄️ MongoDB vector storage** with cosine similarity search
- **⚡ LangGraph workflows** for advanced AI orchestration  
- **🔍 System diagnostics** with startup health checks
- **💬 Interactive Q&A** with confidence scoring
- **📤 Document upload** via web interface and URLs
- **💾 Smart caching** for remote documents
- **🏗️ Modular architecture** for easy maintenance and testing

## 🏆 Benefits of Modular Design

- **🔧 Maintainability** - Each component has single responsibility
- **🧪 Testability** - Individual modules tested in isolation  
- **📈 Scalability** - Easy to extend or replace components
- **♻️ Reusability** - Modules imported and used independently
- **🐛 Debugging** - Issues isolated to specific modules

## 📊 Module Overview

### 🔧 `src/config.py`
- Centralized configuration management
- Azure OpenAI client factory
- Environment variable validation

### 📄 `src/document_processor.py`
- Multi-format document reading (PDF, DOCX, CSV, HTML, TXT)
- Intelligent text chunking with overlap
- File hash generation for deduplication

### 🗄️ `src/vector_store.py`
- MongoDB Atlas integration
- Batch embedding generation
- Cosine similarity search with thresholds

### 🔄 `src/workflow.py`
- LangGraph state machine workflows
- Document processing pipeline
- Response generation with source attribution

### ⚡ `src/system_check.py`
- Environment validation
- Database connectivity testing
- Dependency verification

## 🔧 Configuration Options

All settings configurable via environment variables:

- `CHUNK_SIZE`: Text chunk size (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)  
- `DEFAULT_TOP_K`: Number of search results (default: 5)
- `SIMILARITY_THRESHOLD`: Minimum similarity score (default: 0.7)
- `DOCUMENTS_FOLDER`: Path to documents (default: ./documents)

## 📚 Supported File Formats

- **Text Files**: `.txt`, `.md`
- **Documents**: `.pdf`, `.docx`
- **Data Files**: `.csv`
- **Web Files**: `.html`, `.htm`

## 🛡️ Security Best Practices

- ✅ Environment variables for sensitive data
- ✅ `.env` files excluded from version control
- ✅ Azure Key Vault integration ready
- ✅ No hardcoded credentials
- ✅ Production-ready logging

## 📊 Performance Metrics

The system provides detailed analytics:
- **Confidence Score**: AI response confidence (0-100%)
- **Source Attribution**: Number of document chunks used
- **Processing Time**: End-to-end response time
- **Document Coverage**: Files contributing to answers

## 🚀 Deployment Options

### Local Development
```powershell
python main.py
```

### Azure Container Instances
Ready for containerization with Docker

### Azure Functions
Serverless deployment compatible

### Azure App Service
Web application deployment ready

## 🆘 Troubleshooting

### Common Issues

1. **Azure OpenAI Errors**: 
   - Verify endpoint and API key
   - Check model deployments exist
   - Ensure quota availability

2. **MongoDB Connection**:
   - Verify connection string format
   - Check network access rules
   - Test credentials

3. **Missing Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Document Processing**:
   - Supported formats: PDF, DOCX, TXT, CSV, HTML
   - Check file permissions
   - Verify file encoding

### Quick Diagnostics
```powershell
# Run system test to identify issues
python main.py --test
```

## 💡 Example Usage

### Interactive Session
```
❓ Ask a question about your documents (or 'quit' to exit): 
> What are the main topics covered in the documents?

🔄 Processing...
📊 Confidence: 85.2%
📚 Sources: 5 chunks from 3 documents

💬 The documents cover several key topics including:
1. Machine Learning fundamentals and best practices
2. Python programming concepts and techniques
3. AI system architecture and implementation...
```

### Adding Your Documents
1. Place files in the `documents/` folder
2. Run the system - it automatically processes new documents
3. Ask questions about your content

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
