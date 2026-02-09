class AnswerGenerator:
    def __init__(self, llm_client):
        """
        Initialize answer generator
        Args:
            llm_client: LLMClient for text generation
        """
        self.llm_client = llm_client
    
    def generate_answer(self, query, context, temperature=0.7, max_tokens=1000):
        """
        Generate an answer using retrieved context
        Args:
            query: User's question
            context: Retrieved context from RAPTOR tree
            temperature: Creativity of response (0-1)
            max_tokens: Maximum response length
        Returns:
            Generated answer string
        """
        print(f"\nGenerating answer for: '{query}'")
        
        # Create RAG prompt
        prompt = self._create_rag_prompt(query, context)
        
        # Generate answer
        answer = self.llm_client.generate_text(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        if answer:
            print(f"✓ Answer generated ({len(answer)} characters)")
        else:
            print(f"✗ Failed to generate answer")
        
        return answer
    
    def _create_rag_prompt(self, query, context):
        """
        Create a well-structured RAG prompt
        Args:
            query: User's question
            context: Retrieved context
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are an expert teaching assistant for a Machine Learning Theory course. Answer the student's question using ONLY the provided context from lecture materials.

CONTEXT FROM LECTURES:
{context}

STUDENT QUESTION:
{query}

INSTRUCTIONS:
1. Answer the question accurately based on the context above
2. If the context contains the information, provide a clear, detailed explanation
3. Use technical terms correctly and explain concepts thoroughly
4. If the context doesn't contain enough information to answer fully, say so honestly
5. Cite specific concepts or formulas from the context when relevant
6. Structure your answer clearly with proper formatting

ANSWER:"""

        return prompt
    
    def generate_answer_with_sources(self, query, retriever, top_k=5):
        """
        Generate answer and return both answer and source nodes
        Args:
            query: User's question
            retriever: RAPTORRetriever instance
            top_k: Number of nodes to retrieve
        Returns:
            Dict with 'answer' and 'sources'
        """
        # Get context with sources
        nodes = retriever.retrieve(query, top_k)
        context = retriever.get_context_for_query(query, top_k)
        
        # Generate answer
        answer = self.generate_answer(query, context)
        
        # Format sources
        sources = []
        for i, node in enumerate(nodes):
            source = {
                'rank': i + 1,
                'type': 'Summary' if node.get('is_summary') else 'Chunk',
                'level': node.get('level', 0),
                'text_preview': node.get('text', '')[:200] + '...',
            }
            
            # Add source document info if available
            if 'doc_filename' in node:
                source['document'] = node['doc_filename']
            elif 'source_docs' in node:
                source['documents'] = node['source_docs']
            
            sources.append(source)
        
        return {
            'answer': answer,
            'sources': sources,
            'num_sources': len(sources)
        }
    
    def interactive_qa(self, retriever):
        """
        Interactive Q&A session
        Args:
            retriever: RAPTORRetriever instance
        """
        print("\n" + "="*60)
        print("RAPTOR RAG - Interactive Q&A")
        print("="*60)
        print("Ask questions about your Machine Learning Theory course.")
        print("Type 'quit' or 'exit' to end the session.\n")
        
        while True:
            try:
                # Get user question
                query = input("\nYour question: ").strip()
                
                # Check for exit
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\nEnding Q&A session. Goodbye!")
                    break
                
                if not query:
                    continue
                
                # Generate answer with sources
                result = self.generate_answer_with_sources(query, retriever, top_k=5)
                
                # Display answer
                print("\n" + "="*60)
                print("ANSWER:")
                print("="*60)
                print(result['answer'])
                
                # Display sources
                print("\n" + "-"*60)
                print("SOURCES:")
                print("-"*60)
                for source in result['sources']:
                    print(f"\n{source['rank']}. {source['type']} (Level {source['level']})")
                    if 'document' in source:
                        print(f"   Document: {source['document']}")
                    elif 'documents' in source:
                        print(f"   Documents: {', '.join(source['documents'][:3])}")
                
            except KeyboardInterrupt:
                print("\n\nEnding Q&A session. Goodbye!")
                break
            except Exception as e:
                print(f"\n✗ Error: {e}")
                continue
