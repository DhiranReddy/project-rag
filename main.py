"""
Main RAG system module.
Entry point for the unified RAG system with interactive mode and system integration.
"""

import logging
from typing import List, Dict, Any

from src.config import UnifiedRAGConfig
from src.workflow import UnifiedRAGWorkflow
from src.system_check import perform_system_check

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UnifiedRAGSystem:
    """Main unified RAG system interface"""
    
    def __init__(self, config: UnifiedRAGConfig = None):
        # Perform system check on initialization
        print("🚀 Initializing RAG System...")
        
        self.config = config or UnifiedRAGConfig()
        
        # Run comprehensive system check
        perform_system_check(self.config)
        
        self.workflow = UnifiedRAGWorkflow(self.config)
        logger.info("✅ Unified RAG System initialized successfully")
    
    def ask(self, question: str, documents: List[str] = None) -> Dict[str, Any]:
        """Ask a question and get an answer"""
        return self.workflow.process_query(question, documents)
    
    def interactive_session(self):
        """Start an interactive Q&A session"""
        print("\n" + "=" * 80)
        print("🤖 UNIFIED RAG SYSTEM WITH LANGGRAPH")
        print("=" * 80)
        print("Ask questions about your documents and get intelligent answers!")
        print("Type 'quit' to exit, 'help' for examples")
        print()
        
        while True:
            try:
                question = input("❓ Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Thank you for using the Unified RAG System!")
                    break
                
                if question.lower() == 'help':
                    self._show_help()
                    continue
                
                if not question:
                    print("Please enter a question.")
                    continue
                
                print("\n🔄 Processing your question...")
                result = self.ask(question)
                self._display_result(result)
                
            except KeyboardInterrupt:
                print("\n👋 Thank you for using the Unified RAG System!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def _show_help(self):
        """Show help information"""
        print("\n📖 Example questions about your documents:")
        print("  • What are the main topics covered in the documents?")
        print("  • Can you summarize the key points from all files?")
        print("  • What information about [specific topic] is available?")
        print("  • How does [concept A] relate to [concept B] in the documents?")
        print("  • What do the documents say about [specific question]?")
        print("  • Compare information between different document types")
        print()
    
    def _display_result(self, result: Dict[str, Any]):
        """Display query results"""
        print("\n" + "=" * 80)
        print("🎯 ANSWER")
        print("=" * 80)
        
        if result["status"] == "error":
            print(f"❌ {result['response']}")
            return
        
        # Show metrics
        print(f"📊 Confidence: {result['confidence_score']:.1%}")
        print(f"📚 Sources: {result['sources_used']} chunks from {result['documents_processed']} documents")
        print(f"📁 Documents Folder: {result.get('documents_folder', 'N/A')}")
        print(f"🗄️  Vector Store: {result.get('vector_store', 'MongoDB')}")
        print()
        
        # Show response
        print("💬 Response:")
        print("-" * 60)
        print(result["response"])
        print("\n" + "=" * 80)


def main():
    """Main function with options for interactive mode or simple test"""
    print("🚀 Unified RAG System with LangGraph - MongoDB Edition")
    print("=" * 60)
    
    try:
        # Initialize system
        config = UnifiedRAGConfig()
        rag_system = UnifiedRAGSystem(config)
        
        # Check for command line arguments
        import sys
        if len(sys.argv) > 1:
            if sys.argv[1] == "--test":
                # Simple test mode
                print("\n🧪 Running Quick Test...")
                test_question = "What are the main topics covered in the documents?"
                print(f"❓ Test Question: {test_question}")
                print("\n🔄 Processing...")
                
                result = rag_system.ask(test_question)
                
                print("\n" + "=" * 60)
                print("🎯 TEST RESULT")
                print("=" * 60)
                print(f"Status: {result['status']}")
                print(f"Confidence: {result['confidence_score']:.1%}")
                print(f"Sources: {result['sources_used']} chunks from {result['documents_processed']} documents")
                print(f"Chunks created: {result['chunks_created']}")
                
                if result['status'] == 'success':
                    print("\n✅ System working perfectly!")
                    print(f"Vector Store: {result.get('vector_store', 'MongoDB')}")
                    
                    # Show response preview
                    response = result['response']
                    if len(response) > 300:
                        response_preview = response[:300] + "..."
                    else:
                        response_preview = response
                    
                    print("\n💬 Response Preview:")
                    print("-" * 40)
                    print(response_preview)
                else:
                    print(f"\n❌ Error: {result['response']}")
                return
            
            elif sys.argv[1] == "--help":
                print("\nUsage:")
                print("  python main.py           # Interactive mode")
                print("  python main.py --test    # Quick test")
                print("  python main.py --help    # Show this help")
                return
        
        # Default: Start interactive session
        rag_system.interactive_session()
        
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        print(f"\n❌ System initialization failed: {e}")
        print("\n💡 Please check your configuration in .env file")


if __name__ == "__main__":
    main()