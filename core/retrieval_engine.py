
import json
import numpy as np

from core.memory_engine import (
    embedding_model,
    get_all_memories
)


def retrieve_memories(query, top_k=5, threshold=0.30):
    """
    Retrieve relevant memories for a given query.

    Returns matching memories with similarity scores
    and supporting source information.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query_embedding = embedding_model.encode(query)

    memories = get_all_memories()
    results = []

    for memory in memories:

        if not memory["embedding"]:
            continue

        stored_embedding = np.array(
            json.loads(memory["embedding"]),
            dtype=np.float32
        )

        similarity = float(
            np.dot(query_embedding, stored_embedding)
        )

        if similarity >= threshold:
            results.append({
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "category": memory["category"],
                "timestamp": memory["timestamp"],
                "tags": json.loads(memory["tags"]),
                "source": memory["source"],
                "confidence": memory["confidence"],
                "similarity": similarity
            })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
