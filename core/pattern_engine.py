
import json
import numpy as np
import networkx as nx

from core.memory_engine import get_all_memories


def detect_recurring_patterns(
    similarity_threshold=0.45,
    min_memories=2
):
    """
    Identify groups of semantically related memories.
    These groups are candidate recurring patterns,
    not verified conclusions about the user.
    """

    memories = get_all_memories()

    # Create an undirected similarity graph.
    pattern_graph = nx.Graph()

    # Add memories as graph nodes.
    for memory in memories:
        if memory["embedding"]:
            pattern_graph.add_node(
                memory["memory_id"],
                content=memory["content"],
                category=memory["category"],
                timestamp=memory["timestamp"]
            )

    # Compare every pair of memories.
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

            if similarity >= similarity_threshold:
                pattern_graph.add_edge(
                    memory_a["memory_id"],
                    memory_b["memory_id"],
                    similarity=similarity
                )

    # Detect communities using Louvain.
    communities = nx.community.louvain_communities(
        pattern_graph,
        weight="similarity",
        resolution=1.0,
        seed=42
    )

    patterns = []

    for community in communities:

        if len(community) < min_memories:
            continue

        supporting_memories = []

        # Collect memories belonging to this community.
        for memory_id in community:
            node = pattern_graph.nodes[memory_id]

            supporting_memories.append({
                "memory_id": memory_id,
                "content": node["content"],
                "category": node["category"],
                "timestamp": node["timestamp"]
            })

        # Get relationships within this community.
        community_edges = [
            data["similarity"]
            for source, target, data in pattern_graph.edges(data=True)
            if source in community and target in community
        ]

        # Calculate average relationship similarity.
        average_similarity = (
            float(np.mean(community_edges))
            if community_edges
            else 0.0
        )

        patterns.append({
            "pattern_id": len(patterns) + 1,
            "memory_count": len(supporting_memories),
            "relationship_count": len(community_edges),
            "average_similarity": round(average_similarity, 4),
            "supporting_memories": supporting_memories
        })

    # Display larger communities first.
    patterns.sort(
        key=lambda pattern: pattern["memory_count"],
        reverse=True
    )

    return patterns
