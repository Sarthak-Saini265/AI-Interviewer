class TextChunker:
    def __init__(self, chunk_size=500, overlap=50):
        """
        Initialize chunker
        Args:
            chunk_size: Number of words per chunk
            overlap: Number of overlapping words between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunk_counter = 0  # Global chunk ID counter

    def chunk_documents(self, documents):
        """
        Chunk all documents into smaller pieces
        Args:
            documents: List of document dicts from DocumentLoader
        Returns:
            List of chunk dicts with text and metadata
        """
        all_chunks = []
        
        for doc in documents:
            doc_chunks = self._chunk_text(doc['text'], doc)
            all_chunks.extend(doc_chunks)
        
        print(f"\n✓ Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
    
    def _chunk_text(self, text, doc_metadata):
        """
        Chunk a single text document into smaller pieces
        Args:
            text: The document text
            doc_metadata: Metadata from the original document
        Returns:
            List of chunks with metadata
        """
        chunks = []
        
        # Split text into words
        words = text.split()
        
        # If document is smaller than chunk size, return as single chunk
        if len(words) <= self.chunk_size:
            chunk = {
                'text': text,
                'chunk_id': self.chunk_counter,
                'doc_filename': doc_metadata.get('filename', 'unknown'),
                'doc_path': doc_metadata.get('path', 'unknown'),
                'source_folder': doc_metadata.get('source_folder', 'unknown'),
                'chunk_index': 0,
                'total_chunks': 1
            }
            self.chunk_counter += 1
            return [chunk]
        
        # Create overlapping chunks
        start = 0
        chunk_index = 0
        
        while start < len(words):
            # Get chunk words
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = ' '.join(chunk_words)
            
            # Create chunk with metadata
            chunk = {
                'text': chunk_text,
                'chunk_id': self.chunk_counter,
                'doc_filename': doc_metadata.get('filename', 'unknown'),
                'doc_path': doc_metadata.get('path', 'unknown'),
                'source_folder': doc_metadata.get('source_folder', 'unknown'),
                'chunk_index': chunk_index,
                'word_count': len(chunk_words)
            }
            
            chunks.append(chunk)
            self.chunk_counter += 1
            chunk_index += 1
            
            # Move to next chunk with overlap
            start += self.chunk_size - self.overlap
        
        # Add total chunks to each chunk
        for chunk in chunks:
            chunk['total_chunks'] = len(chunks)
        
        return chunks