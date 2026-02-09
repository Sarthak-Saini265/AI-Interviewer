"""
Quick test script for RAPTOR RAG system
Builds a small tree and tests with sample questions
"""

from llm.llm_client import LLMClient
from data.loader import DocumentLoader
from data.chunker import TextChunker
from embeddings.embedder import Embedder
from tree.raptor_tree import RAPTORTree
from retriever.raptor_retriever import RAPTORRetriever
from llm.answer import AnswerGenerator

# Test questions
TEST_QUESTIONS = [
    "What is ridge regression?",
    "Explain the difference between KNN and decision trees",
    "What is cross-validation and why is it used?"
]

def quick_test():
    print("\n" + "="*70)
    print("RAPTOR RAG - QUICK TEST")
    print("="*70)
    
    # Initialize
    print("\n1. Initializing LLM client...")
    client = LLMClient()
    
    # Load documents
    print("\n2. Loading documents...")
    loader = DocumentLoader()
    docs = loader.load_documents()
    
    # Chunk (use only first 20 chunks for quick testing)
    print("\n3. Chunking documents...")
    chunker = TextChunker(chunk_size=500, overlap=50)
    all_chunks = chunker.chunk_documents(docs)
    chunks = all_chunks[:20]  # Only use 20 chunks for quick test
    print(f"   Using {len(chunks)} chunks for testing")
    
    # Embed
    print("\n4. Embedding chunks...")
    embedder = Embedder(client)
    embedded = embedder.embed_chunks(chunks)
    
    # Build tree
    print("\n5. Building mini RAPTOR tree...")
    raptor = RAPTORTree(client, n_clusters=3, max_levels=2)
    tree = raptor.build_tree(embedded)
    
    # Initialize retriever and answer generator
    print("\n6. Initializing retriever and answer generator...")
    retriever = RAPTORRetriever(raptor, embedder)
    answer_gen = AnswerGenerator(client)
    
    # Test with questions
    print("\n" + "="*70)
    print("TESTING WITH SAMPLE QUESTIONS")
    print("="*70)
    
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'='*70}")
        print(f"QUESTION {i}: {question}")
        print("="*70)
        
        try:
            result = answer_gen.generate_answer_with_sources(
                question, 
                retriever, 
                top_k=3
            )
            
            print("\nANSWER:")
            print("-" * 70)
            print(result['answer'])
            
            print("\n\nSOURCES:")
            print("-" * 70)
            for source in result['sources']:
                print(f"{source['rank']}. {source['type']} (Level {source['level']})")
        
        except Exception as e:
            print(f"✗ Error: {e}")
        
        print("\n")
    
    print("="*70)
    print("TEST COMPLETE!")
    print("="*70)

if __name__ == "__main__":
    quick_test()
