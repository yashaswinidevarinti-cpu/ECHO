
from datetime import datetime, timezone


def parse_timestamp(timestamp):
    """
    Convert a stored timestamp into a comparable
    datetime object.
    """

    date = datetime.fromisoformat(
        timestamp.replace("Z", "+00:00")
    )

    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)

    return date.astimezone(timezone.utc)


def build_temporal_context(memories):
    """
    Organize retrieved memories chronologically
    while preserving their original evidence labels.
    """

    if not memories:
        return "No relevant memories available."

    # Preserve original retrieval labels
    labeled_memories = [
        (f"M{i}", memory)
        for i, memory in enumerate(memories, 1)
    ]

    # Sort memories from oldest to newest
    ordered_memories = sorted(
        labeled_memories,
        key=lambda item: parse_timestamp(
            item[1]["timestamp"]
        )
    )

    context = "CHRONOLOGICAL MEMORY TIMELINE\n"
    context += "Ordered from oldest to newest.\n"

    for label, memory in ordered_memories:

        context += f"""
[{label}]
Date: {memory['timestamp']}
Content: {memory['content']}
Category: {memory['category']}
Similarity: {memory['similarity']:.4f}
Source: {memory['source']}
"""

    return context
