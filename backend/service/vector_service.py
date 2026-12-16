
import os
import uuid

from dotenv import load_dotenv

from qdrant_client import QdrantClient, models

from backend.service.embedding_service import (
    generate_dense_embedding,
    generate_sparse_document_embedding,
    generate_sparse_query_embedding
)

load_dotenv()

QDRANT_PATH = os.getenv(
    "QDRANT_PATH",
    "./qdrant_storage"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "rag_documents_hybrid"
)

# Initialize Qdrant local database
client = QdrantClient(
    path=QDRANT_PATH
)

def initialize_qdrant():

    collections = client.get_collections().collections

    collection_names = [
        collection.name for collection in collections
    ]

    if COLLECTION_NAME not in collection_names:

        client.create_collection(

            collection_name=COLLECTION_NAME,

            vectors_config={

                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE
                )

            },

            sparse_vectors_config={

                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )

            }

        )

        print("Hybrid Qdrant collection created")

    else:

        print("Hybrid Qdrant collection already exists")

def store_chunks(chunks: list, filename: str):

    points = []

    for index, chunk in enumerate(chunks):

        # Generate dense embedding
        dense_vector = generate_dense_embedding(chunk)

        # Generate sparse BM25 embedding
        sparse_vector = generate_sparse_document_embedding(
            chunk
        )

        point = models.PointStruct(

            id=str(uuid.uuid4()),

            vector={

                "dense": dense_vector,

                "sparse": models.SparseVector(

                    indices=sparse_vector["indices"],

                    values=sparse_vector["values"]

                )

            },

            payload={

                "text": chunk,

                "filename": filename,

                "chunk_index": index

            }

        )

        points.append(point)

    if points:

        client.upsert(

            collection_name=COLLECTION_NAME,

            points=points,

            wait=True

        )

    return len(points)

def hybrid_search(question: str, top_k: int = 5):

    # Generate dense query embedding
    dense_query = generate_dense_embedding(question)

    # Generate sparse query embedding
    sparse_query = generate_sparse_query_embedding(
        question
    )

    # Execute hybrid search
    results = client.query_points(

        collection_name=COLLECTION_NAME,

        prefetch=[

            # Semantic search
            models.Prefetch(

                query=dense_query,

                using="dense",

                limit=20

            ),

            # Keyword search
            models.Prefetch(

                query=models.SparseVector(

                    indices=sparse_query["indices"],

                    values=sparse_query["values"]

                ),

                using="sparse",

                limit=20

            )

        ],

        # Reciprocal Rank Fusion
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        limit=top_k,

        with_payload=True

    )

    retrieved_chunks = []

    for result in results.points:

        retrieved_chunks.append({

            "text": result.payload["text"],

            "filename": result.payload["filename"],

            "chunk_index": result.payload["chunk_index"],

            "score": result.score

        })

    return retrieved_chunks