from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse

class QdrantStorage:

    _client = None

    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):

        if not QdrantStorage._client:
            QdrantStorage._client = QdrantClient(url=url, timeout=30)

        self.client = QdrantStorage._client
        self.collection = collection
        self.dim = dim

        self.sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

        if not self.client.collection_exists(self.collection):

            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense":VectorParams(size=self.dim, distance=Distance.COSINE)},
                sparse_vectors_config={
                    "langchain-sparse": SparseVectorParams()
                }
            )

    def upsert(self, ids, vectors, payloads):

        # generate sparse vectors from text
        texts = [p["text"] for p in payloads]
        sparse_embeddings = self.sparse_embeddings.embed_documents(texts)

        points = []

        for i in range(len(ids)):
            sparse_vec = sparse_embeddings[i]
            points.append(
                PointStruct(
                    id=ids[i],
                    vector={
                        "dense": vectors[i],
                        "langchain-sparse": {
                            "indices": sparse_vec.indices,
                            "values": sparse_vec.values
                        }
                    },
                    payload=payloads[i]
                )
            )

        self.client.upsert(collection_name = self.collection, points = points)

    def get_hybrid_store(self, embedding_model):

        return QdrantVectorStore(
            client=self.client,
            collection_name=self.collection,
            embedding=embedding_model,
            vector_name="dense",
            sparse_embedding=self.sparse_embeddings,
            sparse_vector_name="langchain-sparse",
            retrieval_mode=RetrievalMode.HYBRID
        )