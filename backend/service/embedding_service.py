
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

# Dense embedding model
dense_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Sparse BM25 model
sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

def generate_dense_embedding(text: str):

    embedding = dense_model.encode(text)

    return embedding.tolist()

def generate_sparse_document_embedding(text: str):

    embedding = list(
        sparse_model.passage_embed(text)
    )[0]

    return {
        "indices": embedding.indices.tolist(),
        "values": embedding.values.tolist()
    }

def generate_sparse_query_embedding(text: str):

    embedding = list(
        sparse_model.query_embed(text)
    )[0]

    return {
        "indices": embedding.indices.tolist(),
        "values": embedding.values.tolist()
    }