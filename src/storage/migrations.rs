//! Database migrations for Silver Finger

use anyhow::{Context, Result};
use duckdb::Connection;

pub fn run_migrations(conn: &Connection, hnsw_available: bool, fts_available: bool) -> Result<()> {
    conn.execute(
        "CREATE TABLE IF NOT EXISTS migrations (
            id INTEGER PRIMARY KEY,
            name VARCHAR NOT NULL,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )",
        [],
    )
    .context("Failed to create migrations table")?;

    let mut stmt = conn
        .prepare("SELECT id FROM migrations ORDER BY id")
        .context("Failed to prepare migrations query")?;

    let applied: Vec<i32> = stmt
        .query_map([], |row| row.get(0))
        .context("Failed to query migrations")?
        .filter_map(|r| r.ok())
        .collect();

    let migrations: Vec<(i32, &str, &str)> = vec![
        (1, "initial_schema", MIGRATION_001_INITIAL),
        (2, "hnsw_fts_indexes", ""), // SQL is conditional, handled below
        (3, "user_interactions", MIGRATION_003_USER_INTERACTIONS),
    ];

    for (id, name, sql) in &migrations {
        if !applied.contains(id) && !sql.is_empty() {
            tracing::info!("Applying migration {}: {}", id, name);
            conn.execute_batch(sql)
                .with_context(|| format!("Failed to apply migration {}: {}", id, name))?;

            conn.execute(
                "INSERT INTO migrations (id, name) VALUES (?, ?)",
                duckdb::params![id, name],
            )
            .context("Failed to record migration")?;
        }
    }

    // Migration 2: conditionally create HNSW and FTS indexes
    if !applied.contains(&2) && (hnsw_available || fts_available) {
        if hnsw_available {
            tracing::info!("Creating HNSW index on items.embedding...");
            if let Err(e) = conn.execute_batch(
                "CREATE INDEX IF NOT EXISTS idx_items_hnsw ON items USING HNSW (embedding) WITH (metric = 'cosine');"
            ) {
                tracing::warn!("Failed to create HNSW index: {}", e);
            }
        }
        if fts_available {
            tracing::info!("Creating FTS index on items.content...");
            if let Err(e) = conn.execute_batch(
                "PRAGMA create_fts_index('items', 'id', 'content');"
            ) {
                tracing::warn!("Failed to create FTS index: {}", e);
            }
        }
        conn.execute(
            "INSERT INTO migrations (id, name) VALUES (?, ?)",
            duckdb::params![2, "hnsw_fts_indexes"],
        )
        .context("Failed to record migration 2")?;
    }

    Ok(())
}

const MIGRATION_001_INITIAL: &str = r#"
-- Collections with configurable embedding dimensions
CREATE TABLE IF NOT EXISTS collections (
    name VARCHAR PRIMARY KEY,
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    model_name VARCHAR DEFAULT 'bge-small-en-v1.5',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Items (generic content with embeddings)
CREATE TABLE IF NOT EXISTS items (
    id VARCHAR PRIMARY KEY,
    content TEXT NOT NULL,
    embedding FLOAT[384],
    collection VARCHAR NOT NULL,
    metadata JSON,
    tags VARCHAR[],
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

-- Item links (associative connections)
CREATE TABLE IF NOT EXISTS item_links (
    from_id VARCHAR NOT NULL,
    to_id VARCHAR NOT NULL,
    similarity FLOAT NOT NULL,
    link_type VARCHAR DEFAULT 'semantic',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (from_id, to_id)
);

-- Topic clusters
CREATE TABLE IF NOT EXISTS clusters (
    id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    description TEXT,
    collection VARCHAR,
    centroid FLOAT[384],
    item_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Item-to-cluster membership
CREATE TABLE IF NOT EXISTS item_clusters (
    item_id VARCHAR NOT NULL,
    cluster_id VARCHAR NOT NULL,
    membership_score FLOAT NOT NULL,
    assigned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (item_id, cluster_id)
);

-- Named entities
CREATE TABLE IF NOT EXISTS entities (
    id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL UNIQUE,
    entity_type VARCHAR NOT NULL,
    mention_count INTEGER DEFAULT 1,
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Item-to-entity relationships
CREATE TABLE IF NOT EXISTS item_entities (
    item_id VARCHAR NOT NULL,
    entity_id VARCHAR NOT NULL,
    PRIMARY KEY (item_id, entity_id)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_items_collection ON items(collection);
CREATE INDEX IF NOT EXISTS idx_items_created ON items(created_at);
CREATE INDEX IF NOT EXISTS idx_items_updated ON items(updated_at);
CREATE INDEX IF NOT EXISTS idx_item_links_from ON item_links(from_id);
CREATE INDEX IF NOT EXISTS idx_item_links_to ON item_links(to_id);
CREATE INDEX IF NOT EXISTS idx_item_links_similarity ON item_links(similarity DESC);
CREATE INDEX IF NOT EXISTS idx_clusters_collection ON clusters(collection);
CREATE INDEX IF NOT EXISTS idx_clusters_name ON clusters(name);
CREATE INDEX IF NOT EXISTS idx_item_clusters_item ON item_clusters(item_id);
CREATE INDEX IF NOT EXISTS idx_item_clusters_cluster ON item_clusters(cluster_id);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
CREATE INDEX IF NOT EXISTS idx_item_entities_item ON item_entities(item_id);
CREATE INDEX IF NOT EXISTS idx_item_entities_entity ON item_entities(entity_id);
"#;

const MIGRATION_003_USER_INTERACTIONS: &str = r#"
CREATE TABLE IF NOT EXISTS user_interactions (
    user_id VARCHAR NOT NULL,
    item_id VARCHAR NOT NULL,
    interaction_type VARCHAR NOT NULL,
    rating FLOAT,
    timestamp TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (user_id, item_id, interaction_type)
);

CREATE INDEX IF NOT EXISTS idx_user_interactions_user ON user_interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_user_interactions_item ON user_interactions(item_id);
"#;
