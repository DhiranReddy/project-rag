# Azure RAG System - Modular Architecture

A production-ready Retrieval-Augmented Generation (RAG) system built with **Azure OpenAI** and modular architecture for enterprise deployment.

## 🏗️ Azure Architecture

### Technology Stack:
- **Azure OpenAI Service** - GPT-3.5 Turbo & Text Embedding Ada-002
- **MongoDB Atlas** - Vector database with cosine similarity search
- **LangGraph** - Advanced AI workflow orchestration
- **Python 3.8+** - Core application framework

### Project Structure:
```
project-rag/
├── 📁 src/                    # Source code modules
│   ├── 🔧 config.py          # Azure configuration & environment management
│   ├── 📄 document_processor.py # Document reading & chunking  
│   ├── 🗄️ vector_store.py    # MongoDB operations & similarity search
│   ├── 🔄 workflow.py        # LangGraph workflows & state management
│   ├── ⚡ system_check.py    # System diagnostics & health checks
│   └── 📋 __init__.py        # Package initialization
├── 🚀 main.py                # Entry point & CLI interface
├── 📚 documents/             # Document storage
├── 🔐 .env.example           # Environment template (SAFE TO COMMIT)
├── 📦 requirements.txt       # Python dependencies
└── 📖 README.md              # This documentation
```

## ⚡ Quick Start with Azure

### 1. **Azure Prerequisites**

You'll need:
- **Azure Subscription** with OpenAI Service access
- **Azure OpenAI Service** deployed with:
  - `text-embedding-ada-002` model
  - `gpt-35-turbo` model (or `gpt-4`)
- **MongoDB Atlas** account (free tier available)

### 2. **Environment Setup**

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

### 3. **Azure Configuration**

Copy `.env.example` to `.env` and configure with your Azure resources:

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
```

### 4. **Run the System**

```powershell
# Interactive mode
python main.py

# Quick test
python main.py --test

# Help
python main.py --help
```

## 🚀 Features

- **Multi-format document processing** (txt, PDF, DOCX, CSV, HTML)
- **Azure OpenAI integration** for embeddings and chat completion
- **MongoDB vector storage** with cosine similarity search
- **LangGraph workflows** for advanced AI orchestration  
- **Integrated system diagnostics** with startup health checks
- **Interactive Q&A session** with confidence scoring
- **Modular architecture** for easy maintenance and testing

## 🏆 Benefits of Modular Design

- **Maintainability** - Each component has a single responsibility
- **Testability** - Individual modules can be tested in isolation  
- **Scalability** - Easy to extend or replace components
- **Reusability** - Modules can be imported and used independently
- **Debugging** - Issues can be isolated to specific modules

## 🔧 Configuration Options

All settings are configurable via environment variables:

- `CHUNK_SIZE`: Text chunk size (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)  
- `DEFAULT_TOP_K`: Number of search results (default: 5)
- `SIMILARITY_THRESHOLD`: Minimum similarity score (default: 0.7)
- `DOCUMENTS_FOLDER`: Path to documents (default: ./documents)

## 🛡️ Security Best Practices

- ✅ Environment variables for sensitive data
- ✅ .env files excluded from version control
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

## 📄 License

This project is provided for educational and development purposes.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For Azure-specific issues:
- Azure OpenAI documentation
- MongoDB Atlas support
- GitHub Issues for code-related problems

A comprehensive Retrieval-Augmented Generation (RAG) system built with modular architecture for enhanced maintainability and scalability.

## 🏗️ Architecture

### Project Structure:
```
rag/
├── 📁 src/                    # Source code modules
│   ├── 🔧 config.py          # Configuration & environment management
│   ├── 📄 document_processor.py # Document reading & chunking  
│   ├── 🗄️ vector_store.py    # MongoDB operations & similarity search
│   ├── 🔄 workflow.py        # LangGraph workflows & state management
│   ├── ⚡ system_check.py    # System diagnostics & health checks
│   └── 📋 __init__.py        # Package initialization & imports
├── 🚀 main.py                # Entry point & interactive interface
├── 📚 documents/             # Your documents folder
├── 🔐 .env                   # Environment configuration
├── 📦 requirements.txt       # Dependencies
├── 📖 README.md              # Documentation
└── 🐍 .venv/                 # Virtual environment
```

### Modular Components:
- **`src/config.py`** - Configuration management and environment variables
- **`src/document_processor.py`** - Document reading and text chunking  
- **`src/vector_store.py`** - MongoDB operations and similarity search
- **`src/workflow.py`** - LangGraph workflows and state management
- **`src/system_check.py`** - System diagnostics and health checks
- **`main.py`** - Entry point and interactive interface

## 🚀 Features

- **Multi-format document processing** (txt, PDF, DOCX, CSV, HTML)
- **Azure OpenAI integration** for embeddings and chat completion
- **MongoDB vector storage** with cosine similarity search
- **LangGraph workflows** for advanced AI orchestration  
- **Integrated system diagnostics** with startup health checks
- **Interactive Q&A session** with confidence scoring
- **Modular architecture** for easy maintenance and testing

## 📦 Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Configure environment:**
   - Copy `.env.example` to `.env`
   - Set your Azure OpenAI credentials
   - Configure MongoDB connection string

3. **Add documents to `documents/` folder**

4. **Run the system:**
```bash
# Interactive mode
python main.py

# Quick test
python main.py --test

# Help
python main.py --help
```

## 🏆 Benefits of Modular Design

- **Maintainability** - Each component has a single responsibility
- **Testability** - Individual modules can be tested in isolation  
- **Scalability** - Easy to extend or replace components
- **Reusability** - Modules can be imported and used independently
- **Debugging** - Issues can be isolated to specific modules

## 🚀 Features

- **Single File Solution**: Everything in one clean, maintainable file
- **Universal Document Support**: PDF, DOCX, TXT, CSV, HTML, and more
- **Intelligent Text Chunking**: Optimized chunking with configurable overlap
- **Azure OpenAI Integration**: Embeddings and chat completions
- **MongoDB Vector Database**: Local or cloud-based vector storage and similarity search
- **LangGraph Workflows**: Advanced AI workflows with multi-step processing
- **Built-in Testing**: No separate test files needed
- **Security**: Environment variable configuration for API keys
- **Production Ready**: Comprehensive error handling and logging

## 📁 Project Structure

```
rag/
├── rag_system.py                # ★ MAIN RAG SYSTEM (Everything in one file)
├── .env                         # Environment variables (your API keys)
├── .env.example                 # Environment variables template
├── documents/                   # Your documents folder
│   ├── ai_introduction.txt
│   ├── ml_best_practices.txt
│   ├── python_fundamentals.txt
│   ├── kehe103.pdf
│   └── ... (add your documents here)
├── .venv/                       # Virtual environment
├── requirements.txt             # All dependencies (core + LangGraph)
└── README.md                    # This file
```

## 🛠️ Installation

### 1. Clone or download the project

### 2. Set up virtual environment
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
# or
source .venv/bin/activate     # Linux/Mac
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:
```env
# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT=https://your-openai-endpoint.openai.azure.com/
AZURE_OPENAI_API_KEY=your-azure-openai-api-key
AZURE_OPENAI_API_VERSION=2024-08-01-preview
AZURE_DEPLOYMENT_NAME=text-embedding-ada-002
AZURE_CHAT_DEPLOYMENT_NAME=gpt-35-turbo

# MongoDB Configuration
MONGODB_CONNECTION_STRING=mongodb+srv://username:password@cluster.mongodb.net/?appName=YourApp
MONGODB_PASSWORD=your-database-password
MONGODB_DATABASE_NAME=rag_documents
MONGODB_COLLECTION_NAME=document_chunks

# Vector Search Configuration
VECTOR_SEARCH_INDEX_NAME=vector_index
SIMILARITY_THRESHOLD=0.7

# Processing Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
DEFAULT_TOP_K=5
DOCUMENTS_FOLDER=./documents
```

### 5. Test MongoDB Connection
```bash
python test_mongodb.py
```
- Tests your MongoDB Atlas connection
- Verifies database operations work
- Provides helpful troubleshooting hints

## 🎯 Usage

The system has three simple modes:

### 1. Interactive Mode (Default)
```bash
python rag_system.py
```
- Ask questions interactively
- Get answers from your documents
- Type 'quit' to exit, 'help' for examples

### 2. Quick Test Mode
```bash
python rag_system.py --test
```
- Runs a quick system test
- Verifies everything is working
- Shows confidence scores and metrics

### 3. Help Mode
```bash
python rag_system.py --help
```
- Shows usage instructions
- Lists available options

## 📚 Supported File Formats

- **Text**: .txt, .md
- **Documents**: .pdf, .docx
- **Data**: .csv
- **Web**: .html, .htm

## 🔍 How It Works

1. **Document Processing**: Automatically processes all files in `documents/` folder
2. **Embedding Generation**: Creates vector embeddings using Azure OpenAI
3. **Vector Storage**: Stores embeddings in Pinecone database
4. **Query Processing**: User queries are embedded and matched against stored vectors
5. **Response Generation**: Uses LangGraph workflows to generate intelligent responses
6. **Source Attribution**: Shows which documents provided the information

## 🧪 Testing Your System

### Quick Test
```bash
python rag_system.py --test
```

Expected output:
```
✅ System working perfectly!
📊 Confidence: 77.2%
📚 Sources: 5 chunks from 6 documents
🗄️ Vector Store: Pinecone
```

### Add Your Documents
1. Place your documents in the `documents/` folder
2. Supported formats: PDF, TXT, DOCX, CSV, HTML
3. Run the system - it will automatically process new documents

### Example Questions
- "What are the main topics covered in the documents?"
- "Summarize the key points from all files"
- "What information about [topic] is available?"
- "Compare information between different documents"

## 🔧 Configuration

All settings are in your `.env` file:

- `CHUNK_SIZE`: Size of text chunks (1000)
- `CHUNK_OVERLAP`: Overlap between chunks (200)
- `DEFAULT_TOP_K`: Number of search results (5)
- `SCORE_THRESHOLD`: Minimum similarity score (0.3)
- `DOCUMENTS_FOLDER`: Path to your documents (./documents)

## �️ Security Features

- ✅ Environment variable configuration
- ✅ API key protection
- ✅ No hardcoded credentials
- ✅ Production-ready practices

## � Performance Metrics

The system provides detailed metrics:
- **Confidence Score**: How confident the AI is in the answer
- **Source Count**: Number of relevant document chunks found
- **Processing Time**: Time taken to generate response
- **Document Coverage**: How many documents contributed to the answer

## � What's Different (Clean Version)

This streamlined version features:
- ✅ **Single File**: Everything in `rag_system.py`
- ✅ **No Test Files**: Built-in testing with `--test` flag
- ✅ **Clean Structure**: Only essential files
- ✅ **Better Error Handling**: Robust error management
- ✅ **Improved Performance**: Optimized vector storage and retrieval
- ✅ **Enhanced Documentation**: Clear usage instructions

## 🆘 Troubleshooting

### Common Issues

1. **Import Errors**: 
   ```bash
   pip install -r requirements.txt
   ```

2. **API Key Errors**: 
   - Check `.env` file configuration
   - Verify Azure OpenAI endpoint and keys

3. **Pinecone Errors**: 
   - Verify PINECONE_API_KEY in `.env`
   - Check index name is correct

4. **No Documents Found**:
   - Add documents to `documents/` folder
   - Supported: PDF, TXT, DOCX, CSV, HTML

### Getting Help

1. Run `python rag_system.py --test` for quick diagnostics
2. Check terminal output for detailed error messages
3. Verify all environment variables are set in `.env`
4. Ensure virtual environment is activated

## � Tips for Best Results

1. **Document Quality**: Use clear, well-formatted documents
2. **Question Clarity**: Ask specific, focused questions
3. **Document Organization**: Group related documents in the folder
4. **Regular Updates**: Re-run when adding new documents

## 📄 License

This project is provided as-is for educational and development purposes.
