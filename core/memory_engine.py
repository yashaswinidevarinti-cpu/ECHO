import numpy as np
from sentence_transformers import SentenceTransformer
import sqlite3
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone


DB_PATH = Path(__file__).resolve().parent.parent / "database" / "echo.db"
# Load the embedding model once
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def get_connection():
    """Create a connection to the ECHO database."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def add_memory(content, category, tags=None, source=None, confidence=1.0, timestamp=None):

    allowed_categories = {
        "experience", "decision", "assumption",
        "lesson", "preference", "reflection"
    }

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Memory content cannot be empty.")

    if category not in allowed_categories:
        raise ValueError("Invalid memory category.")

    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if tags is None:
        tags = []

    if not isinstance(tags, list):
        raise ValueError("Tags must be provided as a list.")

    memory_id = str(uuid.uuid4())
    timestamp = timestamp or datetime.now(timezone.utc).isoformat()

    # Convert memory text into a numerical embedding
    embedding = embedding_model.encode(content.strip())

    # Convert NumPy array into JSON-compatible text
    embedding_json = json.dumps(embedding.tolist())

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO memories (
                memory_id, content, category, timestamp,
                tags, source, confidence, embedding
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                content.strip(),
                category,
                timestamp,
                json.dumps(tags),
                source,
                float(confidence),
                embedding_json
            )
        )

    return memory_id


def get_memory(memory_id):
    """Retrieve one memory using its ID."""

    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM memories WHERE memory_id = ?",
            (memory_id,)
        ).fetchone()

    return dict(row) if row else None


def get_all_memories(category=None):
    """Retrieve all memories, optionally filtered by category."""

    with get_connection() as connection:
        if category:
            rows = connection.execute(
                """
                SELECT * FROM memories
                WHERE category = ?
                ORDER BY timestamp DESC
                """,
                (category,)
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM memories
                ORDER BY timestamp DESC
                """
            ).fetchall()

    return [dict(row) for row in rows]


def search_memories(keyword):
    """Search documented memories by keyword."""

    keyword = keyword.strip()

    if not keyword:
        return []

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM memories
            WHERE content LIKE ?
            ORDER BY timestamp DESC
            """,
            (f"%{keyword}%",)
        ).fetchall()

    return [dict(row) for row in rows]

def semantic_search(query, top_k=5, threshold=0.30):

    # Convert the question into an embedding
    query_embedding = embedding_model.encode(query)

    # Retrieve all stored memories
    memories = get_all_memories()

    results = []

    for memory in memories:

        if not memory["embedding"]:
            continue

        # Convert stored embedding into a NumPy array
        stored_embedding = np.array(
            json.loads(memory["embedding"])
        )

        # Calculate cosine similarity
        similarity = np.dot(
            query_embedding,
            stored_embedding
        )

        # Keep only relevant memories
        if similarity >= threshold:

            results.append({
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "category": memory["category"],
                "similarity": float(similarity)
            })

    # Sort by similarity
    results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return results[:top_k]


def delete_memory(memory_id):
    """Delete a memory using its ID."""

    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM memories WHERE memory_id = ?",
            (memory_id,)
        )

    return cursor.rowcount > 0
