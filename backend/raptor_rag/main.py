"""
RAPTOR RAG System - Main Pipeline
Recursive Abstractive Processing for Tree-Organized Retrieval
"""

import os
import argparse
from llm.llm_client import LLMClient
from data.loader import DocumentLoader
from data.chunker import TextChunker
from embeddings.embedder import Embedder
from tree.raptor_tree import RAPTORTree
from retriever.raptor_retriever import RAPTORRetriever
from llm.answer import AnswerGenerator


def build_tree_pipeline(args):
    """Build the RAPTOR tree from documents"""
    print("\n" + "="*70)
    print("RAPTOR RAG - TREE BUILDING MODE")
    print("="*70)
    
    # Initialize LLM client
    print("\n1. Initializing LLM client (Ollama)...")
    client = LLMClient()
    
    # Load documents
    print("\n2. Loading documents...")
    loader = DocumentLoader(source=args.raw_docs)
    documents = loader.load_documents()
    
    if not documents:
        print("✗ No documents found. Exiting.")
        return
    
    # Chunk documents
    print("\n3. Chunking documents...")
    chunker = TextChunker(chunk_size=args.chunk_size, overlap=args.chunk_overlap)
    chunks = chunker.chunk_documents(documents)
    
    # Embed chunks
    print("\n4. Embedding chunks...")
    embedder = Embedder(client)
    embedded_chunks = embedder.embed_chunks(chunks)
    
    if not embedded_chunks:
        print("✗ No chunks were embedded successfully. Exiting.")
        return
    
    # Build RAPTOR tree
    print("\n5. Building RAPTOR tree...")
    raptor = RAPTORTree(client, reduction_factor=args.reduction_factor, max_levels=args.max_levels)
    tree = raptor.build_tree(embedded_chunks)
    
    # Save tree
    print("\n6. Saving tree...")
    raptor.save_tree(args.tree_path)
    
    print("\n" + "="*70)
    print("✓ TREE BUILDING COMPLETE!")
    print("="*70)
    print(f"Tree saved to: {args.tree_path}")
    print(f"Total nodes: {len(raptor.all_nodes)}")
    print(f"\nYou can now run in query mode: python main.py --mode query")


def query_pipeline(args):
    """Query the RAPTOR tree"""
    print("\n" + "="*70)
    print("RAPTOR RAG - QUERY MODE")
    print("="*70)
    
    # Check if tree exists
    if not os.path.exists(args.tree_path):
        print(f"\n✗ Tree file not found at {args.tree_path}")
        print("Please build the tree first: python main.py --mode build")
        return
    
    # Initialize LLM client
    print("\n1. Initializing LLM client (Ollama)...")
    client = LLMClient()
    
    # Load tree
    print("\n2. Loading RAPTOR tree...")
    embedder = Embedder(client)
    raptor = RAPTORTree(client)
    raptor.load_tree(args.tree_path)
    
    # Initialize retriever and answer generator
    print("\n3. Initializing retriever and answer generator...")
    retriever = RAPTORRetriever(raptor, embedder)
    answer_gen = AnswerGenerator(client)
    
    # Interactive Q&A or single query
    if args.query:
        # Single query mode
        print(f"\n4. Processing query: '{args.query}'")
        result = answer_gen.generate_answer_with_sources(args.query, retriever, top_k=args.top_k)
        
        print("\n" + "="*70)
        print("ANSWER:")
        print("="*70)
        print(result['answer'])
        
        print("\n" + "-"*70)
        print(f"SOURCES ({result['num_sources']}):")
        print("-"*70)
        for source in result['sources']:
            print(f"\n{source['rank']}. {source['type']} (Level {source['level']})")
            if 'document' in source:
                print(f"   Document: {source['document']}")
    else:
        # Interactive mode
        print("\n4. Starting interactive Q&A session...")
        answer_gen.interactive_qa(retriever)


def main():
    parser = argparse.ArgumentParser(description="RAPTOR RAG System")
    
    # Mode selection
    parser.add_argument(
        '--mode',
        type=str,
        choices=['build', 'query'],
        default='query',
        help='Mode: build (create tree) or query (ask questions)'
    )
    
    # Build mode arguments
    parser.add_argument(
        '--raw_docs',
        type=str,
        default='data/raw_docs',
        help='Path to raw documents folder'
    )
    parser.add_argument(
        '--chunk_size',
        type=int,
        default=500,
        help='Chunk size in words'
    )
    parser.add_argument(
        '--chunk_overlap',
        type=int,
        default=50,
        help='Overlap between chunks in words'
    )
    parser.add_argument(
        '--reduction_factor',
        type=float,
        default=0.3,
        help='Target reduction ratio at each level (0.3 = reduce to 30%% of nodes)'
    )
    parser.add_argument(
        '--max_levels',
        type=int,
        default=5,
        help='Maximum tree depth'
    )
    parser.add_argument(
        '--tree_path',
        type=str,
        default='data/processed_docs/raptor_tree.pkl',
        help='Path to save/load the tree'
    )
    
    # Query mode arguments
    parser.add_argument(
        '--query',
        type=str,
        default=None,
        help='Single query to process (if not provided, enters interactive mode)'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=5,
        help='Number of nodes to retrieve'
    )
    
    args = parser.parse_args()
    
    # Run appropriate pipeline
    if args.mode == 'build':
        build_tree_pipeline(args)
    elif args.mode == 'query':
        query_pipeline(args)


if __name__ == "__main__":
    main()
