
import re
import numpy as np

from core.memory_engine import embedding_model


def semantic_similarity(expected_answer, generated_answer):
    """
    Measure semantic similarity between the reference
    answer and the generated answer.
    """

    embeddings = embedding_model.encode(
        [expected_answer, generated_answer],
        normalize_embeddings=True
    )

    score = float(
        np.dot(embeddings[0], embeddings[1])
    )

    return round(score, 4)


def concept_coverage(generated_answer, expected_concepts):
    """
    Measure how many expected concepts appear
    explicitly in the generated answer.
    """

    if not expected_concepts:
        return None

    answer = generated_answer.lower()

    matched = [
        concept
        for concept in expected_concepts
        if concept.lower() in answer
    ]

    missing = [
        concept
        for concept in expected_concepts
        if concept.lower() not in answer
    ]

    score = len(matched) / len(expected_concepts)

    return {
        "score": round(score, 4),
        "matched_concepts": matched,
        "missing_concepts": missing
    }


def citation_validity(generated_answer, supporting_memories):
    """
    Check whether generated citation labels refer
    to existing retrieved memories.
    """

    citations = re.findall(
        r"\[M(\d+)\]",
        generated_answer
    )

    valid_ids = set(
        range(1, len(supporting_memories) + 1)
    )

    valid = []
    invalid = []

    for citation in citations:

        memory_number = int(citation)

        if memory_number in valid_ids:
            valid.append(f"M{memory_number}")
        else:
            invalid.append(f"M{memory_number}")

    total = len(citations)

    return {
        "score": (
            round(len(valid) / total, 4)
            if total else None
        ),
        "total_citations": total,
        "valid_citations": valid,
        "invalid_citations": invalid
    }


def evaluate_response(record):
    """
    Calculate automated evaluation metrics
    for a single generated response.
    """

    return {
        "semantic_similarity": semantic_similarity(
            record["expected_answer"],
            record["generated_answer"]
        ),

        "concept_coverage": concept_coverage(
            record["generated_answer"],
            record["expected_concepts"]
        ),

        "citation_validity": citation_validity(
            record["generated_answer"],
            record["supporting_memories"]
        ),

        "latency_seconds": record["latency_seconds"]
    }
