import numpy as np

class RAPTORRetriever:
    def __init__(self, raptor_tree, embedder):
        """
        Initialize RAPTOR retriever
        Args:
            raptor_tree: RAPTORTree object with built tree
            embedder: Embedder object for query embedding
        """
        self.raptor_tree = raptor_tree
        self.embedder = embedder
        self.all_nodes = raptor_tree.all_nodes
    
    def retrieve(self, query, top_k=5, method='collapsed'):
        """
        Retrieve relevant nodes for a query
        Args:
            query: Query string
            top_k: Number of nodes to retrieve
            method: 'collapsed' (search all levels) or 'tree_traversal' (navigate tree)
        Returns:
            List of top_k most relevant nodes
        """
        print(f"\nRetrieving top {top_k} nodes for query: '{query}'")
        
        # Embed the query
        query_embedding = self.embedder.embed_text(query)
        
        if query_embedding is None:
            print("✗ Failed to embed query")
            return []
        
        if method == 'collapsed':
            return self._collapsed_retrieval(query_embedding, top_k)
        elif method == 'tree_traversal':
            return self._tree_traversal_retrieval(query_embedding, top_k)
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
    
    def _collapsed_retrieval(self, query_embedding, top_k):
        """
        Search across all tree levels (collapsed tree approach)
        This is the recommended RAPTOR retrieval method
        """
        print(f"  Using collapsed tree retrieval across {len(self.all_nodes)} nodes...")
        
        # Calculate similarity with all nodes
        similarities = []
        for node in self.all_nodes:
            if 'embedding' in node:
                similarity = self._cosine_similarity(query_embedding, node['embedding'])
                similarities.append((similarity, node))
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x[0], reverse=True)
        top_nodes = [node for _, node in similarities[:top_k]]
        
        print(f"✓ Retrieved {len(top_nodes)} nodes")
        for i, node in enumerate(top_nodes[:3]):  # Show top 3
            node_type = "Summary" if node.get('is_summary') else "Chunk"
            level = node.get('level', 0)
            print(f"  {i+1}. {node_type} (Level {level}) - Similarity: {similarities[i][0]:.3f}")
        
        return top_nodes
    
    def _tree_traversal_retrieval(self, query_embedding, top_k):
        """
        Navigate the tree from top to bottom, selecting best paths
        More efficient but may miss relevant lower-level details
        """
        print(f"  Using tree traversal retrieval...")
        
        retrieved_nodes = []
        
        # Start from the highest level
        max_level = max(self.raptor_tree.tree.keys())
        
        # Get most similar node at each level
        for level in range(max_level, -1, -1):
            level_nodes = self.raptor_tree.tree[level]
            
            # Find most similar node at this level
            best_similarity = -1
            best_node = None
            
            for node in level_nodes:
                if 'embedding' in node:
                    similarity = self._cosine_similarity(query_embedding, node['embedding'])
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_node = node
            
            if best_node:
                retrieved_nodes.append(best_node)
                
                # If we have enough nodes, stop
                if len(retrieved_nodes) >= top_k:
                    break
        
        print(f"✓ Retrieved {len(retrieved_nodes)} nodes via tree traversal")
        return retrieved_nodes[:top_k]
    
    def _cosine_similarity(self, vec1, vec2):
        """
        Calculate cosine similarity between two vectors
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def get_context_for_query(self, query, top_k=5, max_length=3000):
        """
        Retrieve and format context for a query
        Args:
            query: Query string
            top_k: Number of nodes to retrieve
            max_length: Maximum context length in characters
        Returns:
            Formatted context string
        """
        # Retrieve relevant nodes
        nodes = self.retrieve(query, top_k)
        
        # Format context
        context_parts = []
        total_length = 0
        
        for i, node in enumerate(nodes):
            node_text = node.get('text', '')
            node_type = "Summary" if node.get('is_summary') else "Chunk"
            
            # Add header
            header = f"\n--- {node_type} {i+1} ---\n"
            
            # Check if adding this would exceed max_length
            if total_length + len(header) + len(node_text) > max_length:
                remaining = max_length - total_length - len(header)
                if remaining > 100:  # Only add if we have reasonable space
                    context_parts.append(header)
                    context_parts.append(node_text[:remaining] + "...")
                break
            
            context_parts.append(header)
            context_parts.append(node_text)
            total_length += len(header) + len(node_text)
        
        context = ''.join(context_parts)
        print(f"\n✓ Context created: {len(context)} characters from {len(context_parts)//2} nodes")
        
        return context
