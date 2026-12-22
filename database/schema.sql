
CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,

    content TEXT NOT NULL,

    category TEXT NOT NULL CHECK (
        category IN (
            'experience',
            'decision',
            'assumption',
            'lesson',
            'preference',
            'reflection'
        )
    ),

    timestamp TEXT NOT NULL,

    tags TEXT DEFAULT '[]',

    source TEXT,

    confidence REAL DEFAULT 1.0 CHECK (
    confidence >= 0 AND confidence <= 1
),

embedding TEXT,

created_at TEXT DEFAULT CURRENT_TIMESTAMP

    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_memories_category
ON memories(category);

CREATE INDEX IF NOT EXISTS idx_memories_timestamp
ON memories(timestamp);



CREATE TABLE IF NOT EXISTS memory_relationships (
    relationship_id TEXT PRIMARY KEY,

    source_memory_id TEXT NOT NULL,
    target_memory_id TEXT NOT NULL,

    relationship_type TEXT NOT NULL,
    similarity REAL,

    detection_method TEXT,
    verified INTEGER DEFAULT 0,

    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (source_memory_id)
        REFERENCES memories(memory_id),

    FOREIGN KEY (target_memory_id)
        REFERENCES memories(memory_id),

    UNIQUE (
        source_memory_id,
        target_memory_id,
        relationship_type
    )
);

CREATE INDEX IF NOT EXISTS idx_relationship_source
ON memory_relationships(source_memory_id);

CREATE INDEX IF NOT EXISTS idx_relationship_target
ON memory_relationships(target_memory_id);
