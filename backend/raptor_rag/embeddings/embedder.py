import time

class Embedder:
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    def embed_chunks(self, chunks):
        """
        Generate embeddings for all chunks
        Args:
            chunks: List of chunk dicts from TextChunker
        Returns:
            List of chunks with added 'embedding' field
        """
        embedded_chunks = []
        failed_count = 0
        
        print(f"\nGenerating embeddings for {len(chunks)} chunks...")
        
        for i, chunk in enumerate(chunks):
            try:
                # Generate embedding using LLM client
                embedding = self.llm_client.generate_embedding(chunk['text'])
                
                if embedding is not None:
                    chunk['embedding'] = embedding
                    embedded_chunks.append(chunk)
                else:
                    failed_count += 1
                    print(f"✗ Failed to embed chunk {chunk['chunk_id']}")
                
                # Show progress every 50 chunks
                if (i + 1) % 50 == 0:
                    print(f"  Progress: {i + 1}/{len(chunks)} chunks embedded")
                
                # Small delay to avoid rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                failed_count += 1
                print(f"✗ Error embedding chunk {chunk['chunk_id']}: {e}")
        
        print(f"\n✓ Successfully embedded {len(embedded_chunks)} chunks")
        if failed_count > 0:
            print(f"✗ Failed to embed {failed_count} chunks")
        
        return embedded_chunks
    
    def embed_text(self, text):
        """
        Generate embedding for a single text string
        Args:
            text: Text string to embed
        Returns:
            Embedding vector (list of floats)
        """
        try:
            return self.llm_client.generate_embedding(text)
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None