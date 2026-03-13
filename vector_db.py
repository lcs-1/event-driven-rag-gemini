# vector_db.py
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        self.dim = dim
        self.sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

        # CRITICAL: Check and recreate collection if folder was deleted
        if not self.client.collection_exists(self.collection):
            print(f"Collection {self.collection} not found. Creating new collection...")
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                # This config is required for the hybrid search/keyword part
                sparse_vectors_config={
                    "langchain-sparse": SparseVectorParams()
                }
            )
        
    def upsert(self, ids, vectors, payloads):
        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) 
            for i in range(len(ids))
        ]
        self.client.upsert(self.collection, points)

    def get_hybrid_store(self, embedding_model):
        """Returns the LangChain wrapper for retrieval."""
        return QdrantVectorStore(
            client=self.client,
            collection_name=self.collection,
            embedding=embedding_model,
            sparse_embedding=self.sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID
        )