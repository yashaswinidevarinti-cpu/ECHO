
from core.retrieval_engine import retrieve_memories


def generate_evidence_report(query, top_k=5, threshold=0.30):

    memories = retrieve_memories(
        query=query,
        top_k=top_k,
        threshold=threshold
    )

    if not memories:
        return {
            "query": query,
            "answer": "I don't have enough recorded evidence to answer this question.",
            "evidence": [],
            "limitations": [
                "No sufficiently relevant memories were found."
            ]
        }

    evidence = []

    for memory in memories:
        evidence.append({
            "memory_id": memory["memory_id"],
            "statement": memory["content"],
            "category": memory["category"],
            "similarity": round(memory["similarity"], 4),
            "source": memory["source"],
            "timestamp": memory["timestamp"]
        })

    primary_memory = memories[0]

    answer = (
        "Based on your recorded memories, "
        f"the strongest evidence suggests: {primary_memory['content']}"
    )

    return {
        "query": query,
        "answer": answer,
        "evidence": evidence,
        "limitations": [
            "This response is based only on retrieved memories.",
            "Semantic similarity does not guarantee factual relevance.",
            "The available records may not represent your complete experience."
        ]
    }
