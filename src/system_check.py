"""
System check module for the RAG system.
Provides comprehensive system diagnostics and health checks.
"""

import os
import logging
from dotenv import load_dotenv
from pymongo import MongoClient

# Set up logging
logger = logging.getLogger(__name__)


def perform_system_check(config=None) -> bool:
    """Perform comprehensive system check and log results"""
    print("\n🔍 RAG System Startup Check")
    print("=" * 40)
    
    all_checks_passed = True
    
    try:
        # Check environment loading
        load_dotenv()
        print("✅ Environment variables loaded")
        
        # Check MongoDB configuration
        mongodb_connection = os.getenv("MONGODB_CONNECTION_STRING", "")
        mongodb_password = os.getenv("MONGODB_PASSWORD", "")
        provider = os.getenv("MODEL_PROVIDER", "azure").strip().lower()
        azure_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", os.getenv("HF_TOKEN", ""))
        
        print(f"✅ Model provider: {provider}")
        print(f"✅ MongoDB connection: {'Configured' if mongodb_connection else 'Missing'}")
        print(f"✅ MongoDB password: {'Set' if mongodb_password else 'Not set'}")
        print(f"✅ Azure OpenAI key: {'Set' if azure_key else 'Missing'}")
        print(f"✅ Hugging Face token: {'Set' if hf_token else 'Missing'}")
        
        # Check critical dependencies
        try:
            import pymongo
            from pymongo import MongoClient
            print("✅ MongoDB (pymongo) imported")
        except ImportError as e:
            print(f"❌ MongoDB import failed: {e}")
            all_checks_passed = False
        
        if provider == "azure":
            try:
                from openai import AzureOpenAI
                print("✅ Azure OpenAI imported")
            except ImportError as e:
                print(f"❌ Azure OpenAI import failed: {e}")
                all_checks_passed = False
        elif provider == "huggingface":
            try:
                from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
                print("✅ LangChain Hugging Face imported")
            except ImportError as e:
                print(f"❌ LangChain Hugging Face import failed: {e}")
                all_checks_passed = False

            try:
                from sentence_transformers import SentenceTransformer
                print("✅ sentence-transformers imported")
            except ImportError as e:
                print(f"❌ sentence-transformers import failed: {e}")
                all_checks_passed = False
        else:
            print("❌ Invalid MODEL_PROVIDER. Use 'azure' or 'huggingface'.")
            all_checks_passed = False
        
        try:
            from langgraph.graph import StateGraph
            print("✅ LangGraph imported")
        except ImportError as e:
            print(f"❌ LangGraph import failed: {e}")
            all_checks_passed = False
        
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            print("✅ LangChain text splitters imported")
        except ImportError as e:
            print(f"❌ LangChain text splitters import failed: {e}")
            all_checks_passed = False
        
        try:
            import pypdf
            print("✅ pypdf imported")
        except ImportError as e:
            print(f"❌ pypdf import failed: {e}")
            all_checks_passed = False
        
        # Test MongoDB connection if configuration is available
        if config and mongodb_connection:
            try:
                connection_string = config.mongodb_connection_string
                client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
                client.admin.command('ismaster')
                print("✅ MongoDB connection successful")
                client.close()
            except Exception as e:
                print(f"⚠️  MongoDB connection failed: {str(e)[:80]}...")
                if "authentication failed" in str(e).lower():
                    print("💡 Hint: Check your MONGODB_PASSWORD")
                elif "network" in str(e).lower():
                    print("💡 Hint: Check network/firewall settings")
                # Don't fail system check for MongoDB connection issues
        
        # Summary
        if all_checks_passed:
            print("✅ All critical dependencies available")
        else:
            print("⚠️  Some dependencies missing - check errors above")
        
        print(f"✅ System check completed\n")
        return all_checks_passed
        
    except Exception as e:
        print(f"❌ System check failed: {e}")
        return False