
def interpret_pattern(pattern):

    memories = pattern["supporting_memories"]

    categories = {}

    for memory in memories:
        category = memory["category"]

        categories[category] = categories.get(category, 0) + 1

    interpretation = {
        "pattern_id": pattern["pattern_id"],
        "memory_count": pattern["memory_count"],
        "relationship_count": pattern["relationship_count"],
        "average_similarity": pattern["average_similarity"],
        "category_distribution": categories,
        "supporting_evidence": [
            memory["content"] for memory in memories
        ],
        "interpretation": (
            "These memories form a group of semantically related "
            "records. Further contextual analysis is needed "
            "before assigning a specific meaning."
        ),
        "confidence": "Preliminary"
    }

    return interpretation


def interpret_all_patterns(patterns):

    interpretations = []

    for pattern in patterns:
        result = interpret_pattern(pattern)
        interpretations.append(result)

    return interpretations
