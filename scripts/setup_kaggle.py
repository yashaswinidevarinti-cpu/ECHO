
import os
import sys
import json
import sqlite3
from pathlib import Path

# Locate the ECHO project
PROJECT_PATH = Path(__file__).resolve().parents[1]

os.chdir(PROJECT_PATH)

if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

# STEP 1: Initialize database
print("Initializing database...")

db_path = PROJECT_PATH / "database" / "echo.db"
schema_path = PROJECT_PATH / "database" / "schema.sql"

conn = sqlite3.connect(db_path)

try:
    conn.executescript(
        schema_path.read_text(encoding="utf-8")
    )
    conn.commit()
finally:
    conn.close()

print("Database ready!")

# STEP 2: Load existing memory engine
print("\nLoading memory engine...")

import core.memory_engine as me

print("Memory engine ready!")

# STEP 3: Import synthetic memories
print("\nImporting synthetic memories...")

memory_file = (
    PROJECT_PATH / "data" / "synthetic_memories.json"
)

with open(memory_file, "r", encoding="utf-8") as file:
    memories = json.load(file)

existing_contents = {
    memory["content"]
    for memory in me.get_all_memories()
}

imported_count = 0

for memory in memories:

    if memory["content"] in existing_contents:
        continue

    tags = memory.get("tags") or []

    if isinstance(tags, str):
        tags = json.loads(tags)

    me.add_memory(
        content=memory["content"],
        category=memory["category"],
        timestamp=memory["timestamp"],
        tags=tags,
        source=memory.get("source"),
        confidence=memory.get("confidence", 1.0)
    )

    existing_contents.add(memory["content"])
    imported_count += 1

print("New memories imported:", imported_count)
print("Total memories:", len(me.get_all_memories()))

# STEP 4: Verify retrieval
print("\nLoading retrieval engine...")

from core.retrieval_engine import retrieve_memories

print("Retrieval engine ready!")

print("\nECHO DATABASE SETUP COMPLETE!")
