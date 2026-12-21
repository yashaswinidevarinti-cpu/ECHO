import networkx as nx
import numpy as np
import json
import re
import uuid

from datetime import datetime
from core.memory_engine import get_all_memories, get_connection






def build_memory_graph():

    # Create an empty graph
    graph = nx.DiGraph()

    # Load all memories from our SQLite database
    memories = get_all_memories()

    # Convert each memory into a graph node
    for memory in memories:

        graph.add_node(
            memory["memory_id"],
            content=memory["content"],
            category=memory["category"],
            timestamp=memory["timestamp"],
            source=memory["source"],
            confidence=memory["confidence"]
        )

    return graph



def add_relationships(graph):
    """
    Add candidate relationships between memories
    using simple, predefined rules.
    """

    memories = get_all_memories()

    for source in memories:
        for target in memories:

            # A memory cannot be related to itself
            if source["memory_id"] == target["memory_id"]:
                continue

            source_category = source["category"]
            target_category = target["category"]

            relationship = None

            # Experience may lead to a lesson
            if (
                source_category == "experience"
                and target_category == "lesson"
            ):
                relationship = "POTENTIALLY_LEADS_TO"

            # Assumption may influence a decision
            elif (
                source_category == "assumption"
                and target_category == "decision"
            ):
                relationship = "MAY_INFLUENCE"

            if relationship:
                graph.add_edge(
                    source["memory_id"],
                    target["memory_id"],
                    relationship=relationship
                )

    return graph


import numpy as np
import json


def add_similarity_relationships(graph, threshold=0.45):

    """
    Connect memories that have similar meanings
    using their stored embeddings.
    """

    memories = get_all_memories()

    # Compare every unique pair of memories
    for i in range(len(memories)):

        for j in range(i + 1, len(memories)):

            memory_a = memories[i]
            memory_b = memories[j]

            if not memory_a["embedding"] or not memory_b["embedding"]:
                continue

            embedding_a = np.array(
                json.loads(memory_a["embedding"]),
                dtype=np.float32
            )

            embedding_b = np.array(
                json.loads(memory_b["embedding"]),
                dtype=np.float32
            )

            similarity = float(np.dot(embedding_a, embedding_b))

            if similarity >= threshold:

                graph.add_edge(
                    memory_a["memory_id"],
                    memory_b["memory_id"],
                    relationship="SEMANTICALLY_SIMILAR_TO",
                    similarity=similarity
                )

    return graph

import re


def has_negation(text):
    """Check whether a statement contains a simple negation."""
    negation_words = {
        "not", "never", "neither", "nor", "don't",
        "doesn't", "didn't", "cannot", "can't",
        "won't", "isn't", "aren't"
    }

    words = set(re.findall(r"\b[\w']+\b", text.lower()))
    return bool(words & negation_words)


def add_contradiction_candidates(graph, similarity_threshold=0.35):
    """
    Identify potentially contradictory memories.

    This first version looks for semantically related statements
    where one contains an explicit negation and the other does not.
    """
    memories = get_all_memories()

    for i in range(len(memories)):
        for j in range(i + 1, len(memories)):
            memory_a = memories[i]
            memory_b = memories[j]

            if not memory_a["embedding"] or not memory_b["embedding"]:
                continue

            embedding_a = np.array(
                json.loads(memory_a["embedding"]), dtype=np.float32
            )
            embedding_b = np.array(
                json.loads(memory_b["embedding"]), dtype=np.float32
            )

            similarity = float(np.dot(embedding_a, embedding_b))

            opposite_negation = (
                has_negation(memory_a["content"])
                != has_negation(memory_b["content"])
            )

            if similarity >= similarity_threshold and opposite_negation:
                graph.add_edge(
                    memory_a["memory_id"],
                    memory_b["memory_id"],
                    relationship="POSSIBLE_CONTRADICTION",
                    similarity=similarity,
                    verified=False
                )

    return graph


from datetime import datetime


def compare_memories_over_time(similarity_threshold=0.40):
    """
    Find semantically related memories recorded at different times.
    Returns possible changes without deleting or modifying memories.
    """
    memories = get_all_memories()

    # Only compare memories that have embeddings.
    memories = [
        memory for memory in memories
        if memory["embedding"]
    ]

    memories.sort(key=lambda memory: memory["timestamp"])

    changes = []

    for i in range(len(memories)):
        for j in range(i + 1, len(memories)):
            older = memories[i]
            newer = memories[j]

            # Compare memories belonging to the same category.
            if older["category"] != newer["category"]:
                continue

            embedding_a = np.array(
                json.loads(older["embedding"]), dtype=np.float32
            )
            embedding_b = np.array(
                json.loads(newer["embedding"]), dtype=np.float32
            )

            similarity = float(np.dot(embedding_a, embedding_b))

            if similarity >= similarity_threshold:
                changes.append({
                    "category": older["category"],
                    "older_memory": older["content"],
                    "older_timestamp": older["timestamp"],
                    "newer_memory": newer["content"],
                    "newer_timestamp": newer["timestamp"],
                    "similarity": round(similarity, 4)
                })

    return changes


def classify_temporal_relationship(older_text, newer_text, similarity):
    """
    Basic heuristic classification of two temporally ordered memories.
    """

    older = older_text.lower()
    newer = newer_text.lower()

    if similarity < 0.40:
        return "RELATED_MEMORY"

    # Detect whether the two statements contain different explicit positions.
    opposite_pairs = [
        ("theoretical", "practical"),
        ("prefer", "dislike"),
        ("like", "dislike"),
        ("enjoy", "hate"),
        ("before", "after")
    ]

    for first, second in opposite_pairs:
        if (first in older and second in newer) or (
            second in older and first in newer
        ):
            return "POSSIBLE_CHANGE"

    # High similarity suggests similar or repeated statements.
    if similarity >= 0.80:
        return "REINFORCEMENT"

    return "RELATED_MEMORY"


def analyze_temporal_changes(similarity_threshold=0.40):
    """
    Compare memories over time and classify candidate relationships.
    """

    changes = compare_memories_over_time(
        similarity_threshold=similarity_threshold
    )

    for change in changes:
        change["classification"] = classify_temporal_relationship(
            change["older_memory"],
            change["newer_memory"],
            change["similarity"]
        )

    return changes


def add_temporal_relationships(graph, similarity_threshold=0.40):
    """
    Store temporal relationships between memories in the graph.
    Existing relationship information is preserved.
    """

    changes = analyze_temporal_changes(
        similarity_threshold=similarity_threshold
    )

    memories = {
        memory["content"]: memory
        for memory in get_all_memories()
    }

    for change in changes:
        older = memories[change["older_memory"]]
        newer = memories[change["newer_memory"]]

        graph.add_edge(
            older["memory_id"],
            newer["memory_id"],
            temporal_relationship=change["classification"],
            temporal_similarity=change["similarity"],
            detection_method="embedding_similarity_and_heuristics",
            verified=False,
            older_timestamp=change["older_timestamp"],
            newer_timestamp=change["newer_timestamp"]
        )

    return graph



def save_graph_relationships(graph):
    """
    Save graph relationships permanently in SQLite.
    """

    saved_count = 0

    with get_connection() as connection:

        for source, target, data in graph.edges(data=True):

            # Prefer temporal relationship when available.
            relationship_type = data.get(
                "temporal_relationship",
                data.get("relationship")
            )

            if not relationship_type:
                continue

            similarity = data.get(
                "temporal_similarity",
                data.get("similarity")
            )

            detection_method = data.get(
                "detection_method",
                "category_rules_or_embedding_similarity"
            )

            verified = int(data.get("verified", False))

            connection.execute(
                """
                INSERT OR IGNORE INTO memory_relationships (
                    relationship_id,
                    source_memory_id,
                    target_memory_id,
                    relationship_type,
                    similarity,
                    detection_method,
                    verified
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    source,
                    target,
                    relationship_type,
                    similarity,
                    detection_method,
                    verified
                )
            )

            saved_count += connection.execute(
                "SELECT changes()"
            ).fetchone()[0]

    return saved_count



def load_saved_graph():
    """
    Reconstruct the knowledge graph using memories
    and relationships stored in SQLite.
    """

    # MultiDiGraph supports multiple relationship types
    # between the same pair of memories.
    graph = nx.MultiDiGraph()

    # Load all memories as graph nodes.
    memories = get_all_memories()

    for memory in memories:
        graph.add_node(
            memory["memory_id"],
            content=memory["content"],
            category=memory["category"],
            timestamp=memory["timestamp"],
            source=memory["source"],
            confidence=memory["confidence"]
        )

    # Load previously saved relationships from SQLite.
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                relationship_id,
                source_memory_id,
                target_memory_id,
                relationship_type,
                similarity,
                detection_method,
                verified
            FROM memory_relationships
            """
        ).fetchall()

    for row in rows:
        graph.add_edge(
            row["source_memory_id"],
            row["target_memory_id"],
            key=row["relationship_id"],
            relationship=row["relationship_type"],
            similarity=row["similarity"],
            detection_method=row["detection_method"],
            verified=bool(row["verified"])
        )

    return graph



from pyvis.network import Network


def visualize_memory_graph(graph, output_path="data/memory_graph.html"):
    """
    Create an interactive HTML visualization of ECHO's knowledge graph.
    """

    net = Network(
        height="750px",
        width="100%",
        directed=True,
        bgcolor="#111827",
        font_color="white"
    )

    # Color memories according to their category.
    category_colors = {
        "experience": "#3B82F6",
        "decision": "#22C55E",
        "assumption": "#F59E0B",
        "lesson": "#A855F7",
        "preference": "#EC4899",
        "reflection": "#06B6D4"
    }

    # Add memory nodes.
    for node_id, data in graph.nodes(data=True):
        category = data.get("category", "unknown")

        net.add_node(
            node_id,
            label=data.get("content", "")[:35] + "...",
            title=data.get("content", ""),
            color=category_colors.get(category, "#9CA3AF"),
            shape="dot",
            size=20
        )

    # Add relationship edges.
    relationship_colors = {
        "SEMANTICALLY_SIMILAR_TO": "#60A5FA",
        "POTENTIALLY_LEADS_TO": "#22C55E",
        "MAY_INFLUENCE": "#F59E0B",
        "RELATED_MEMORY": "#A78BFA",
        "REINFORCEMENT": "#EC4899",
        "POSSIBLE_CHANGE": "#F97316"
    }

    for source, target, data in graph.edges(data=True):
        relationship = data.get("relationship", "RELATED_MEMORY")

        net.add_edge(
            source,
            target,
            title=relationship,
            color=relationship_colors.get(relationship, "#9CA3AF"),
            arrows="to"
        )

    net.show(output_path, notebook=False)

    return output_path
