
import sqlite3
from pathlib import Path
from contextlib import closing


DB_PATH = (
    Path(__file__).resolve().parents[1]
    / "database"
    / "echo.db"
)


def retrieve_memory_relationships(memories):
    """
    Retrieve relationships connecting the
    memories supplied by the retrieval engine.
    """

    if not memories:
        return []

    # Map permanent memory IDs to citation labels
    memory_labels = {
        memory["memory_id"]: f"M{i}"
        for i, memory in enumerate(memories, 1)
    }

    memory_ids = list(memory_labels.keys())

    placeholders = ",".join(
        "?" for _ in memory_ids
    )

    # Retrieve relationships between selected memories
    query = f"""
        SELECT
            source_memory_id,
            target_memory_id,
            relationship_type,
            similarity,
            detection_method,
            verified
        FROM memory_relationships
        WHERE source_memory_id IN ({placeholders})
        AND target_memory_id IN ({placeholders})
    """

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            query,
            memory_ids + memory_ids
        ).fetchall()

    relationships = []

    for row in rows:

        relationship = dict(row)

        relationship["source_label"] = memory_labels[
            row["source_memory_id"]
        ]

        relationship["target_label"] = memory_labels[
            row["target_memory_id"]
        ]

        relationships.append(relationship)

    return relationships



def build_graph_context(memories):
    """
    Convert relevant graph relationships into
    structured natural-language evidence for an LLM.
    """

    relationships = retrieve_memory_relationships(
        memories
    )

    important_types = {
        "POSSIBLE_CHANGE",
        "REINFORCEMENT",
        "CONTRADICTION_CANDIDATE"
    }

    selected_relationships = [
        relationship
        for relationship in relationships
        if relationship["relationship_type"]
        in important_types
    ]

    if not selected_relationships:
        return "No significant relationship candidates found."

    context = "DETECTED MEMORY RELATIONSHIPS\n"

    context += (
        "Unverified relationships are algorithmic "
        "suggestions, not confirmed conclusions.\n"
    )

    for relationship in selected_relationships:

        source = relationship["source_label"]
        target = relationship["target_label"]
        relation = relationship["relationship_type"]

        status = (
            "Verified"
            if relationship["verified"]
            else "Unverified candidate"
        )

        context += f"""
Source memory: [{source}]
Target memory: [{target}]
Relationship: {relation}
Status: {status}
"""

    return context
