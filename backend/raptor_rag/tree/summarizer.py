class Summarizer:
    def __init__(self, llm_client, summary_id_counter=0):
        self.llm_client = llm_client
        self.summary_id_counter = summary_id_counter
    
    def summarize_cluster(self, cluster_chunks, level=1):
        """
        Summarize a cluster of chunks into a coherent summary
        Args:
            cluster_chunks: List of chunk dicts to summarize
            level: Tree level (0=original, 1=first summary layer, etc.)
        Returns:
            Summary dict with text and metadata
        """
        if not cluster_chunks:
            return None
        
        print(f"  Summarizing cluster with {len(cluster_chunks)} chunks...")
        
        # Combine all chunk texts
        combined_text = "\n\n---\n\n".join([chunk['text'] for chunk in cluster_chunks])
        
        # Create summarization prompt
        prompt = f"""You are summarizing related text chunks from academic lecture materials on Machine Learning Theory.

Please create a coherent, comprehensive summary that:
1. Captures the main concepts and ideas from all chunks
2. Maintains technical accuracy and key terminology
3. Organizes information logically
4. Is concise but complete (aim for 200-400 words)

Text chunks to summarize:

{combined_text}

Summary:"""
        
        # Generate summary
        summary_text = self.llm_client.generate_text(
            prompt, 
            max_tokens=2000,
            temperature=0.3  # Lower temperature for more focused summaries
        )
        
        if summary_text is None:
            print(f"  ✗ Failed to generate summary")
            return None
        
        # Extract source chunk IDs
        source_chunk_ids = [chunk.get('chunk_id', chunk.get('summary_id', 'unknown')) 
                           for chunk in cluster_chunks]
        
        # Create summary object with metadata
        summary = {
            'text': summary_text,
            'summary_id': self.summary_id_counter,
            'is_summary': True,
            'level': level,
            'source_chunks': source_chunk_ids,
            'num_source_chunks': len(cluster_chunks),
            'source_docs': list(set([chunk.get('doc_filename', 'unknown') 
                                    for chunk in cluster_chunks]))
        }
        
        self.summary_id_counter += 1
        
        return summary
    
    def summarize_clusters(self, clusters, level=1):
        """
        Summarize all clusters
        Args:
            clusters: Dict mapping cluster_id -> list of chunks
            level: Tree level for these summaries
        Returns:
            List of summary dicts
        """
        summaries = []
        
        print(f"\nSummarizing {len(clusters)} clusters at level {level}...")
        
        for cluster_id, cluster_chunks in clusters.items():
            summary = self.summarize_cluster(cluster_chunks, level)
            if summary:
                summary['cluster_id'] = cluster_id
                summaries.append(summary)
        
        print(f"✓ Created {len(summaries)} summaries at level {level}")
        
        return summaries