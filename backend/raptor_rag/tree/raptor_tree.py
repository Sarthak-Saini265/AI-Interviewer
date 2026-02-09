import pickle
import os
from .cluster import Clusterer
from .summarizer import Summarizer
from ..embeddings.embedder import Embedder

class RAPTORTree:
    def __init__(self, llm_client, reduction_factor=0.3, max_levels=5):
        """
        Initialize RAPTOR Tree builder
        Args:
            llm_client: LLM client for text generation and embeddings
            reduction_factor: Target reduction ratio (0.3 = reduce to 30% of nodes)
            max_levels: Maximum tree depth
        """
        self.llm_client = llm_client
        self.reduction_factor = reduction_factor
        self.max_levels = max_levels
        
        # Initialize components
        self.summarizer = Summarizer(llm_client)
        self.embedder = Embedder(llm_client)
        
        # Tree structure
        self.tree = {}  # level -> nodes
        self.all_nodes = []  # All nodes (chunks + summaries) for retrieval
    
    def build_tree(self, chunks):
        """
        Build the RAPTOR tree from leaf chunks
        Args:
            chunks: List of embedded chunk dicts
        Returns:
            Complete tree structure
        """
        print("\n" + "="*60)
        print("BUILDING RAPTOR TREE")
        print("="*60)
        
        # Level 0: Original chunks
        self.tree[0] = chunks
        self.all_nodes.extend(chunks)
        print(f"\nLevel 0: {len(chunks)} original chunks")
        
        # Build successive levels
        current_nodes = chunks
        level = 1
        
        while level <= self.max_levels and len(current_nodes) > 1:
            print(f"\n{'='*60}")
            print(f"LEVEL {level}")
            print(f"{'='*60}")
            
            # Build next level
            summary_nodes = self._build_level(current_nodes, level)
            
            if not summary_nodes or len(summary_nodes) == 0:
                print(f"\nNo summaries created at level {level}. Stopping.")
                break
            
            # Store level
            self.tree[level] = summary_nodes
            self.all_nodes.extend(summary_nodes)
            
            print(f"\nLevel {level}: {len(summary_nodes)} summary nodes created")
            
            # If we've converged to 1 node, we're done
            if len(summary_nodes) == 1:
                print(f"\n✓ Tree converged to single root at level {level}")
                break
            
            # Continue with summaries as next level's input
            current_nodes = summary_nodes
            level += 1
        
        print(f"\n{'='*60}")
        print(f"TREE BUILDING COMPLETE")
        print(f"{'='*60}")
        print(f"Total levels: {len(self.tree)}")
        print(f"Total nodes: {len(self.all_nodes)}")
        for lvl, nodes in self.tree.items():
            print(f"  Level {lvl}: {len(nodes)} nodes")
        
        return self.tree
    
    def _build_level(self, nodes, level):
        """
        Build a single level of the tree
        Args:
            nodes: Input nodes (chunks or summaries from previous level)
            level: Current level number
        Returns:
            List of summary nodes for this level
        """
        # Calculate dynamic cluster count (aim to reduce by reduction_factor)
        n_clusters = max(2, int(len(nodes) * self.reduction_factor))
        
        # Step 1: Cluster the nodes
        clusterer = Clusterer(n_clusters=n_clusters)
        clusters = clusterer.cluster_embeddings(nodes)
        
        # Step 2: Summarize each cluster
        summaries = self.summarizer.summarize_clusters(clusters, level)
        
        if not summaries:
            return []
        
        # Step 3: Embed the summaries
        embedded_summaries = self.embedder.embed_chunks(summaries)
        
        return embedded_summaries
    
    def save_tree(self, filepath="data/processed_docs/raptor_tree.pkl"):
        """
        Save the RAPTOR tree to disk
        Args:
            filepath: Path to save the tree
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        tree_data = {
            'tree': self.tree,
            'all_nodes': self.all_nodes,
            'reduction_factor': self.reduction_factor,
            'max_levels': self.max_levels
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(tree_data, f)
        
        print(f"\n✓ Tree saved to {filepath}")
    
    def load_tree(self, filepath="data/processed_docs/raptor_tree.pkl"):
        """
        Load a RAPTOR tree from disk
        Args:
            filepath: Path to load the tree from
        """
        with open(filepath, 'rb') as f:
            tree_data = pickle.load(f)
        
        self.tree = tree_data['tree']
        self.all_nodes = tree_data['all_nodes']
        self.reduction_factor = tree_data.get('reduction_factor', 0.3)
        self.max_levels = tree_data['max_levels']
        
        print(f"✓ Tree loaded from {filepath}")
        print(f"  Total levels: {len(self.tree)}")
        print(f"  Total nodes: {len(self.all_nodes)}")
