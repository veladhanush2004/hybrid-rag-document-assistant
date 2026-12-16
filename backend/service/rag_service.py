
from backend.service.document_service import (
    extract_text,
    split_text
)

from backend.service.vector_service import (
    store_chunks,
    hybrid_search
)

from backend.service.llm_service import generate_answer

def process_document(file_bytes: bytes, filename: str):

    # Step 1: Extract text
    text = extract_text(
        file_bytes,
        filename
    )

    if not text.strip():

        raise ValueError(
            "Document contains no extractable text"
        )

    # Step 2: Split text into chunks
    chunks = split_text(
        text,
        chunk_size=500,
        overlap=50
    )

    if not chunks:

        raise ValueError(
            "No document chunks were generated"
        )

    # Step 3: Store dense and sparse vectors
    count = store_chunks(
        chunks,
        filename
    )

    return count


def answer_question(question: str):

    # Retrieve only the top 3 relevant chunks
    results = hybrid_search(question, top_k=3)

    if not results:
        return {
            "answer": "No relevant documents were found.",
            "sources": []
        }

    # Limit the context sent to the LLM
    MAX_CONTEXT_CHARS = 10000

    context_parts = []
    total_chars = 0
    selected_results = []

    for result in results:

        remaining = MAX_CONTEXT_CHARS - total_chars

        if remaining <= 0:
            break

        chunk_text = result["text"][:remaining]

        context_parts.append(chunk_text)
        selected_results.append(result)

        total_chars += len(chunk_text)

    context = "\n\n".join(context_parts)

    print("Retrieved chunks:", len(selected_results))
    print("Context characters:", len(context))

    # Generate answer using Groq
    answer = generate_answer(question, context)

    sources = list(
        dict.fromkeys(
            result["filename"]
            for result in selected_results
        )
    )

    return {
        "answer": answer,
        "sources": sources
    }
