import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering

class Clusterer:
    def __init__(self, n_clusters=10, method='kmeans'):
        """
        Initialize clusterer
        Args:
            n_clusters: Number of clusters to form
            method: Clustering method ('kmeans', 'gmm', or 'agglomerative')
        """
        self.n_clusters = n_clusters
        self.method = method

    def cluster_embeddings(self, chunks):
        """
        Cluster chunks based on their embeddings
        Args:
            chunks: List of chunk dicts with 'embedding' field
        Returns:
            Dict mapping cluster_id -> list of chunks
        """
        print(f"\nClustering {len(chunks)} chunks into {self.n_clusters} clusters using {self.method}...")
        
        # Validate embeddings
        for i, chunk in enumerate(chunks):
            embedding = chunk.get('embedding')
            if embedding is None:
                raise ValueError(f"Chunk {i} (ID: {chunk.get('chunk_id', 'unknown')}) has no embedding")
        
        # Extract embeddings into a numpy array
        embeddings = np.array([chunk['embedding'] for chunk in chunks])
        
        # Adjust n_clusters if we have fewer chunks than clusters
        actual_n_clusters = min(self.n_clusters, len(chunks))
        if actual_n_clusters < self.n_clusters:
            print(f"  Warning: Reducing clusters from {self.n_clusters} to {actual_n_clusters} (fewer chunks than requested clusters)")
        
        # Perform clustering based on method
        if self.method == 'kmeans':
            clusterer = KMeans(n_clusters=actual_n_clusters, random_state=42, n_init=10)
            labels = clusterer.fit_predict(embeddings)
        elif self.method == 'gmm':
            clusterer = GaussianMixture(n_components=actual_n_clusters, random_state=42)
            labels = clusterer.fit_predict(embeddings)
        elif self.method == 'agglomerative':
            clusterer = AgglomerativeClustering(n_clusters=actual_n_clusters)
            labels = clusterer.fit_predict(embeddings)
        else:
            raise ValueError(f"Unknown clustering method: {self.method}")
        
        # Assign cluster labels to chunks
        for i, chunk in enumerate(chunks):
            chunk['cluster_id'] = int(labels[i])
        
        # Group chunks by cluster_id
        clusters = {}
        for chunk in chunks:
            cluster_id = chunk['cluster_id']
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append(chunk)
        
        # Print cluster statistics
        print(f"✓ Created {len(clusters)} clusters")
        cluster_sizes = [len(clusters[cid]) for cid in clusters]
        print(f"  Cluster sizes - Min: {min(cluster_sizes)}, Max: {max(cluster_sizes)}, Avg: {np.mean(cluster_sizes):.1f}")
        
        return clusters