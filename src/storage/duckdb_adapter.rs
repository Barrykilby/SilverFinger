//! DuckDB storage adapter for Silver Finger
//!
//! Adapts DuckDB as the backing store for items, collections, links, clusters,
//! and entities. All embedding operations use `array_cosine_similarity()` on the
//! database side so vectors never need to leave the process boundary for search.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use duckdb::{params, Connection};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::migrations::run_migrations;
use super::schema::*;

use crate::config::PerformanceConfig;
use crate::shared::is_stop_word;

/// Thread-safe DuckDB storage
pub struct Storage {
    conn: Arc<Mutex<Connection>>,
    hnsw_available: bool,
    fts_available: bool,
}

impl Storage {
    /// Open or create a database at the given path
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, &PerformanceConfig::default())
    }

    /// Open or create a database with custom performance config
    pub fn open_with_config(path: impl AsRef<Path>, perf: &PerformanceConfig) -> Result<Self> {
        let conn = Connection::open(path.as_ref())
            .context("Failed to open database")?;

        let memory_limit = perf.memory_limit_string();
        let threads = perf.thread_count();
        tracing::info!(
            "DuckDB: memory_limit = {}, threads = {}",
            memory_limit,
            threads
        );
        conn.execute_batch(&format!(
            "SET memory_limit = '{}'; SET threads = {}",
            memory_limit, threads
        ))
        .context("Failed to set memory/thread limits")?;

        // Try to load extensions
        let hnsw_available = load_vss_extension(&conn);
        let fts_available = load_fts_extension(&conn);

        // Run migrations (may create HNSW/FTS indexes if extensions available)
        run_migrations(&conn, hnsw_available, fts_available)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            hnsw_available,
            fts_available,
        })
    }

    /// Open an in-memory database (for testing)
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()
            .context("Failed to open in-memory database")?;

        let hnsw_available = load_vss_extension(&conn);
        let fts_available = load_fts_extension(&conn);

        run_migrations(&conn, hnsw_available, fts_available)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            hnsw_available,
            fts_available,
        })
    }

    /// Whether HNSW vector search is available
    pub fn has_hnsw(&self) -> bool {
        self.hnsw_available
    }

    /// Whether FTS (BM25) search is available
    pub fn has_fts(&self) -> bool {
        self.fts_available
    }

    /// Get a reference to the underlying connection (for schema changes)
    pub fn connection(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap()
    }

    // ==================== Collections ====================

    /// Create a new collection
    pub fn create_collection(&self, name: &str, embedding_dim: i32, model_name: &str) -> Result<Collection> {
        let conn = self.conn.lock().unwrap();

        conn.execute(
            "INSERT INTO collections (name, embedding_dim, model_name, created_at)
             VALUES (?, ?, ?, ?)",
            params![name, embedding_dim, model_name, Utc::now().to_rfc3339()],
        )
        .context("Failed to create collection")?;

        Ok(Collection {
            name: name.to_string(),
            embedding_dim,
            model_name: model_name.to_string(),
            created_at: Utc::now(),
        })
    }

    /// Get a collection by name
    pub fn get_collection(&self, name: &str) -> Result<Option<Collection>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT name, embedding_dim, model_name, CAST(created_at AS VARCHAR)
                 FROM collections WHERE name = ?",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt
            .query(params![name])
            .context("Failed to execute query")?;

        if let Some(row) = rows.next()? {
            Ok(Some(Collection {
                name: row.get(0)?,
                embedding_dim: row.get(1)?,
                model_name: row.get(2)?,
                created_at: parse_timestamp(row.get::<_, String>(3)?),
            }))
        } else {
            Ok(None)
        }
    }

    /// List all collections
    pub fn list_collections(&self) -> Result<Vec<Collection>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT name, embedding_dim, model_name, CAST(created_at AS VARCHAR)
                 FROM collections ORDER BY name",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt.query([]).context("Failed to execute query")?;

        let mut collections = Vec::new();
        while let Some(row) = rows.next()? {
            collections.push(Collection {
                name: row.get(0)?,
                embedding_dim: row.get(1)?,
                model_name: row.get(2)?,
                created_at: parse_timestamp(row.get::<_, String>(3)?),
            });
        }

        Ok(collections)
    }

    /// Delete a collection and all its items
    pub fn delete_collection(&self, name: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();

        // Delete items in this collection first
        conn.execute("DELETE FROM items WHERE collection = ?", params![name])
            .context("Failed to delete collection items")?;

        // Delete clusters scoped to this collection
        conn.execute("DELETE FROM clusters WHERE collection = ?", params![name])
            .context("Failed to delete collection clusters")?;

        let rows = conn
            .execute("DELETE FROM collections WHERE name = ?", params![name])
            .context("Failed to delete collection")?;

        Ok(rows > 0)
    }

    // ==================== Items ====================

    /// Insert an item
    pub fn insert_item(&self, item: &Item) -> Result<()> {
        let conn = self.conn.lock().unwrap();

        let embedding_json = item
            .embedding
            .as_ref()
            .map(|e| serde_json::to_string(e).unwrap_or_default());

        let tags_json = serde_json::to_string(&item.tags).unwrap_or_else(|_| "[]".to_string());
        let metadata_str = serde_json::to_string(&item.metadata).unwrap_or_else(|_| "null".to_string());

        conn.execute(
            "INSERT INTO items (id, content, embedding, collection, metadata, tags, created_at, updated_at)
             VALUES (?, ?, ?::FLOAT[384], ?, ?::JSON, ?::VARCHAR[], ?, ?)",
            params![
                item.id,
                item.content,
                embedding_json,
                item.collection,
                metadata_str,
                tags_json,
                item.created_at.to_rfc3339(),
                item.updated_at.to_rfc3339(),
            ],
        )
        .context("Failed to insert item")?;

        Ok(())
    }

    /// Get an item by ID
    pub fn get_item(&self, id: &str) -> Result<Option<Item>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                 FROM items WHERE id = ?",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt
            .query(params![id])
            .context("Failed to execute query")?;

        if let Some(row) = rows.next()? {
            Ok(Some(row_to_item(row)?))
        } else {
            Ok(None)
        }
    }

    /// Get multiple items by their IDs in a single batch query
    pub fn get_items_batch(&self, ids: &[String]) -> Result<Vec<Item>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.conn.lock().unwrap();

        let placeholders: Vec<&str> = ids.iter().map(|_| "?").collect();
        let query = format!(
            "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
             FROM items WHERE id IN ({})",
            placeholders.join(", ")
        );

        let mut stmt = conn.prepare(&query).context("Failed to prepare batch query")?;

        let params: Vec<&dyn duckdb::ToSql> = ids.iter().map(|s| s as &dyn duckdb::ToSql).collect();
        let mut rows = stmt.query(params.as_slice()).context("Failed to execute batch query")?;

        let mut items = Vec::with_capacity(ids.len());
        while let Some(row) = rows.next()? {
            items.push(row_to_item(row)?);
        }

        Ok(items)
    }

    /// Delete an item
    pub fn delete_item(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();

        // Clean up related data
        conn.execute("DELETE FROM item_links WHERE from_id = ? OR to_id = ?", params![id, id])
            .context("Failed to delete item links")?;
        conn.execute("DELETE FROM item_clusters WHERE item_id = ?", params![id])
            .context("Failed to delete item cluster membership")?;
        conn.execute("DELETE FROM item_entities WHERE item_id = ?", params![id])
            .context("Failed to delete item entity links")?;

        let rows = conn
            .execute("DELETE FROM items WHERE id = ?", params![id])
            .context("Failed to delete item")?;

        Ok(rows > 0)
    }

    /// Update item metadata (JSON metadata and tags)
    pub fn update_item_metadata(
        &self,
        id: &str,
        metadata: &serde_json::Value,
        tags: &[String],
    ) -> Result<bool> {
        let conn = self.conn.lock().unwrap();

        let metadata_str = serde_json::to_string(metadata).unwrap_or_else(|_| "null".to_string());
        let tags_json = serde_json::to_string(tags).unwrap_or_else(|_| "[]".to_string());

        let rows = conn.execute(
            "UPDATE items SET metadata = ?::JSON, tags = ?::VARCHAR[], updated_at = ? WHERE id = ?",
            params![metadata_str, tags_json, Utc::now().to_rfc3339(), id],
        )
        .context("Failed to update item metadata")?;

        Ok(rows > 0)
    }

    /// Update an item's embedding vector
    pub fn update_item_embedding(&self, id: &str, embedding: &[f32]) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        let embedding_json = serde_json::to_string(embedding)?;
        let sql = format!(
            "UPDATE items SET embedding = ?::FLOAT[{}], updated_at = ? WHERE id = ?",
            embedding.len()
        );
        conn.execute(&sql, params![embedding_json, Utc::now().to_rfc3339(), id])
            .context("Failed to update item embedding")?;
        Ok(())
    }

    /// Touch an item (update updated_at timestamp)
    pub fn touch_item(&self, id: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();

        conn.execute(
            "UPDATE items SET updated_at = ? WHERE id = ?",
            params![Utc::now().to_rfc3339(), id],
        )
        .context("Failed to touch item")?;

        Ok(())
    }

    /// Touch multiple items in a single batch
    pub fn touch_items_batch(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();

        let placeholders: Vec<&str> = ids.iter().map(|_| "?").collect();
        let query = format!(
            "UPDATE items SET updated_at = ? WHERE id IN ({})",
            placeholders.join(", ")
        );

        let mut stmt = conn.prepare(&query).context("Failed to prepare batch touch query")?;

        // First parameter is the timestamp, then the IDs
        let mut params: Vec<&dyn duckdb::ToSql> = Vec::with_capacity(1 + ids.len());
        params.push(&now as &dyn duckdb::ToSql);
        for s in ids {
            params.push(s as &dyn duckdb::ToSql);
        }
        stmt.execute(params.as_slice()).context("Failed to execute batch touch")?;

        Ok(())
    }

    /// List items, optionally filtered by collection
    pub fn list_items(&self, collection: Option<&str>, limit: usize) -> Result<Vec<Item>> {
        let conn = self.conn.lock().unwrap();
        let limit_i64 = limit as i64;

        let mut items = Vec::new();

        if let Some(coll) = collection {
            let mut stmt = conn
                .prepare(
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items WHERE collection = ? ORDER BY updated_at DESC LIMIT ?",
                )
                .context("Failed to prepare query")?;

            let mut rows = stmt
                .query(params![coll, limit_i64])
                .context("Failed to execute query")?;

            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items ORDER BY updated_at DESC LIMIT ?",
                )
                .context("Failed to prepare query")?;

            let mut rows = stmt
                .query(params![limit_i64])
                .context("Failed to execute query")?;

            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }
        }

        Ok(items)
    }

    // ==================== Search ====================

    /// Search items by content.
    ///
    /// When FTS is available, uses BM25 scoring for relevance-ranked results.
    /// Falls back to multi-word LIKE search with OR logic.
    pub fn search_items_keyword(
        &self,
        query: &str,
        collection: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Item>> {
        let conn = self.conn.lock().unwrap();
        let limit_i64 = limit as i64;

        if self.fts_available {
            // FTS path: use BM25 scoring for relevance-ranked results.
            // Falls back to LIKE search if FTS query fails (e.g. stale index).
            let fts_result: Result<Vec<Item>> = (|| {
                let sql = if collection.is_some() {
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items
                     WHERE collection = ? AND fts_main_items.match_bm25(id, ?) IS NOT NULL
                     ORDER BY fts_main_items.match_bm25(id, ?) DESC
                     LIMIT ?".to_string()
                } else {
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items
                     WHERE fts_main_items.match_bm25(id, ?) IS NOT NULL
                     ORDER BY fts_main_items.match_bm25(id, ?) DESC
                     LIMIT ?".to_string()
                };

                let mut stmt = conn.prepare(&sql)?;

                let query_str = query.to_string();
                let mut params: Vec<&dyn duckdb::ToSql> = Vec::new();
                if let Some(coll) = &collection {
                    params.push(coll as &dyn duckdb::ToSql);
                }
                // BM25 match_bm25 is referenced twice (WHERE + ORDER BY), bind query twice
                params.push(&query_str as &dyn duckdb::ToSql);
                params.push(&query_str as &dyn duckdb::ToSql);
                params.push(&limit_i64 as &dyn duckdb::ToSql);

                let mut rows = stmt.query(params.as_slice())?;

                let mut items = Vec::new();
                while let Some(row) = rows.next()? {
                    items.push(row_to_item(row)?);
                }
                Ok(items)
            })();

            match fts_result {
                Ok(items) if !items.is_empty() => return Ok(items),
                Ok(_) => {
                    // FTS returned empty -- index may be stale, fall through to LIKE
                    tracing::debug!("FTS returned no results, falling back to LIKE search");
                }
                Err(e) => {
                    tracing::debug!("FTS query failed, falling back to LIKE search: {}", e);
                }
            }
        }

        {
            // Fallback: multi-word LIKE search with OR logic

            // Extract meaningful words (length >= 2, alphanumeric only)
            let words: Vec<String> = query
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() >= 2)
                .filter(|w| !is_stop_word(w))
                .map(|w| w.to_string())
                .collect();

            if words.is_empty() {
                return Ok(Vec::new());
            }

            // Build parameterized OR conditions for each word
            let conditions: Vec<&str> = words
                .iter()
                .map(|_| "LOWER(content) LIKE '%' || LOWER(?) || '%'")
                .collect();
            let where_clause = conditions.join(" OR ");

            let sql = if collection.is_some() {
                format!(
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items
                     WHERE collection = ? AND ({})
                     ORDER BY updated_at DESC
                     LIMIT ?",
                    where_clause
                )
            } else {
                format!(
                    "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata, CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
                     FROM items
                     WHERE {}
                     ORDER BY updated_at DESC
                     LIMIT ?",
                    where_clause
                )
            };

            let mut stmt = conn
                .prepare(&sql)
                .context("Failed to prepare search query")?;

            // Build parameter list: [collection?] + words + [limit]
            let mut params: Vec<&dyn duckdb::ToSql> = Vec::new();
            if let Some(coll) = &collection {
                params.push(coll as &dyn duckdb::ToSql);
            }
            for w in &words {
                params.push(w as &dyn duckdb::ToSql);
            }
            params.push(&limit_i64 as &dyn duckdb::ToSql);

            let mut rows = stmt.query(params.as_slice()).context("Failed to execute search")?;

            let mut items = Vec::new();
            while let Some(row) = rows.next()? {
                items.push(row_to_item(row)?);
            }

            Ok(items)
        }
    }

    /// Get all item embeddings for vector search, optionally scoped to a collection
    pub fn get_all_embeddings(&self, collection: Option<&str>) -> Result<Vec<(String, Vec<f32>)>> {
        let conn = self.conn.lock().unwrap();

        let sql = if let Some(coll) = collection {
            format!(
                "SELECT id, CAST(embedding AS VARCHAR) FROM items WHERE embedding IS NOT NULL AND collection = '{}'",
                coll.replace('\'', "''")
            )
        } else {
            "SELECT id, CAST(embedding AS VARCHAR) FROM items WHERE embedding IS NOT NULL".to_string()
        };

        let mut stmt = conn
            .prepare(&sql)
            .context("Failed to prepare query")?;

        let mut rows = stmt.query([]).context("Failed to execute query")?;

        let mut results = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let embedding_str: Option<String> = row.get(1)?;

            if let Some(emb_str) = embedding_str {
                if let Some(embedding) = parse_embedding(&emb_str) {
                    results.push((id, embedding));
                }
            }
        }

        Ok(results)
    }

    /// Find similar items using DuckDB-side cosine similarity.
    /// Returns items with similarity >= threshold, ordered by similarity descending.
    ///
    /// When HNSW is available, uses `array_distance` with cosine metric for
    /// O(log n) indexed search. Falls back to brute-force `array_cosine_similarity`.
    pub fn find_similar_items(
        &self,
        embedding: &[f32],
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<(Item, f32)>> {
        let conn = self.conn.lock().unwrap();
        let embedding_json = serde_json::to_string(embedding)?;

        if self.hnsw_available {
            // HNSW indexed search using array_distance (cosine distance: 0=identical, 2=opposite)
            let sql = format!(
                "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata,
                        CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR),
                        CAST(updated_at AS VARCHAR),
                        array_distance(embedding, ?::FLOAT[{}], 'cosine') as dist
                 FROM items
                 WHERE embedding IS NOT NULL
                 ORDER BY dist ASC
                 LIMIT ?",
                embedding.len()
            );

            let mut stmt = conn.prepare(&sql).context("Failed to prepare similarity query")?;
            let mut rows = stmt
                .query(params![embedding_json, limit as i64])
                .context("Failed to execute similarity query")?;

            let mut results = Vec::new();
            while let Some(row) = rows.next()? {
                let dist: f64 = row.get(8)?;
                let sim = 1.0 - dist as f32;
                if sim < threshold {
                    break;
                }
                let item = row_to_item(row)?;
                results.push((item, sim));
            }
            Ok(results)
        } else {
            // Brute-force fallback using array_cosine_similarity
            let sql = format!(
                "SELECT id, content, CAST(embedding AS VARCHAR), collection, metadata,
                        CAST(tags AS VARCHAR), CAST(created_at AS VARCHAR),
                        CAST(updated_at AS VARCHAR),
                        array_cosine_similarity(embedding, ?::FLOAT[{}]) as sim
                 FROM items
                 WHERE embedding IS NOT NULL
                 ORDER BY sim DESC
                 LIMIT ?",
                embedding.len()
            );

            let mut stmt = conn.prepare(&sql).context("Failed to prepare similarity query")?;
            let mut rows = stmt
                .query(params![embedding_json, limit as i64])
                .context("Failed to execute similarity query")?;

            let mut results = Vec::new();
            while let Some(row) = rows.next()? {
                let sim: f64 = row.get(8)?;
                let sim = sim as f32;
                if sim < threshold {
                    break; // Results are ordered by sim DESC, so we can stop early
                }
                let item = row_to_item(row)?;
                results.push((item, sim));
            }
            Ok(results)
        }
    }

    /// Find similar item IDs using DuckDB-side cosine similarity.
    /// Lighter than find_similar_items - returns only IDs and scores.
    ///
    /// When HNSW is available, uses `array_distance` with cosine metric for
    /// O(log n) indexed search. Falls back to brute-force `array_cosine_similarity`.
    pub fn find_similar_ids(
        &self,
        embedding: &[f32],
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<(String, f32)>> {
        let conn = self.conn.lock().unwrap();
        let embedding_json = serde_json::to_string(embedding)?;

        if self.hnsw_available {
            // HNSW indexed search using array_distance (cosine distance: 0=identical, 2=opposite)
            let sql = format!(
                "SELECT id, array_distance(embedding, ?::FLOAT[{}], 'cosine') as dist
                 FROM items
                 WHERE embedding IS NOT NULL
                 ORDER BY dist ASC
                 LIMIT ?",
                embedding.len()
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params![embedding_json, limit as i64])?;

            let mut results = Vec::new();
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let dist: f64 = row.get(1)?;
                let sim = 1.0 - dist as f32;
                if sim < threshold {
                    break;
                }
                results.push((id, sim));
            }
            Ok(results)
        } else {
            // Brute-force fallback using array_cosine_similarity
            let sql = format!(
                "SELECT id, array_cosine_similarity(embedding, ?::FLOAT[{}]) as sim
                 FROM items
                 WHERE embedding IS NOT NULL
                 ORDER BY sim DESC
                 LIMIT ?",
                embedding.len()
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params![embedding_json, limit as i64])?;

            let mut results = Vec::new();
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let sim: f64 = row.get(1)?;
                let sim = sim as f32;
                if sim < threshold {
                    break;
                }
                results.push((id, sim));
            }
            Ok(results)
        }
    }

    // ==================== Item Links ====================

    /// Create a link between two items
    pub fn create_link(&self, from_id: &str, to_id: &str, similarity: f32, link_type: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();

        conn.execute(
            "INSERT OR REPLACE INTO item_links (from_id, to_id, similarity, link_type, created_at)
             VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
            params![from_id, to_id, similarity, link_type],
        )
        .context("Failed to create item link")?;

        Ok(())
    }

    /// Rebuild all item links by computing pairwise similarities using DuckDB.
    ///
    /// For each item, finds up to `max_neighbors` items with cosine similarity >= `threshold`
    /// and creates bidirectional links. Clears existing links first.
    pub fn rebuild_all_links(&self, threshold: f32, max_neighbors: usize) -> Result<usize> {
        // Get all item IDs with embeddings
        let item_ids: Vec<String> = {
            let conn = self.conn.lock().unwrap();
            let mut stmt = conn.prepare(
                "SELECT id FROM items WHERE embedding IS NOT NULL"
            )?;
            let mut rows = stmt.query([])?;
            let mut ids = Vec::new();
            while let Some(row) = rows.next()? {
                ids.push(row.get::<_, String>(0)?);
            }
            ids
        };

        let n = item_ids.len();

        // Clear existing links
        {
            let conn = self.conn.lock().unwrap();
            conn.execute_batch("DELETE FROM item_links")
                .context("Failed to clear item_links")?;
        }

        let mut link_count = 0;

        // For each item, use SQL-side similarity to find neighbors
        for (i, id_a) in item_ids.iter().enumerate() {
            let conn = self.conn.lock().unwrap();

            // Use the item's own embedding via a subquery to avoid loading it into Rust.
            // Wrap in outer query so cosine similarity is computed once per pair.
            let sql =
                "SELECT id, sim FROM (
                     SELECT b.id, array_cosine_similarity(a.embedding, b.embedding) as sim
                     FROM items a, items b
                     WHERE a.id = ? AND b.id != a.id
                     AND b.embedding IS NOT NULL
                 ) sub
                 WHERE sim >= ?
                 ORDER BY sim DESC
                 LIMIT ?".to_string();

            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params![id_a, threshold as f64, max_neighbors as i64])?;

            let mut neighbors: Vec<(String, f32)> = Vec::new();
            while let Some(row) = rows.next()? {
                let id_b: String = row.get(0)?;
                let sim: f64 = row.get(1)?;
                neighbors.push((id_b, sim as f32));
            }

            drop(rows);
            drop(stmt);
            drop(conn);

            // Insert links -- detect supersession where items share entities
            for (id_b, sim) in &neighbors {
                if *sim >= 0.60 {
                    if let Ok(true) = self.items_share_entities(id_a, id_b) {
                        // Supersession: determine newer item by created_at
                        let (newer, older) = {
                            let conn = self.conn.lock().unwrap();
                            let a_time: String = conn.query_row(
                                "SELECT CAST(created_at AS VARCHAR) FROM items WHERE id = ?",
                                params![id_a],
                                |row| row.get(0),
                            ).unwrap_or_default();
                            let b_time: String = conn.query_row(
                                "SELECT CAST(created_at AS VARCHAR) FROM items WHERE id = ?",
                                params![id_b],
                                |row| row.get(0),
                            ).unwrap_or_default();
                            if a_time >= b_time {
                                (id_a.as_str(), id_b.as_str())
                            } else {
                                (id_b.as_str(), id_a.as_str())
                            }
                        };
                        self.create_link(newer, older, *sim, "supersedes")?;
                        link_count += 1;
                        continue;
                    }
                }
                self.create_link(id_a, id_b, *sim, "semantic")?;
                link_count += 1;
            }

            // Progress every 500 items
            if (i + 1) % 500 == 0 || i + 1 == n {
                eprintln!("  {}/{} items processed ({} links)", i + 1, n, link_count);
            }
        }

        Ok(link_count)
    }

    /// Get all links from an item (its neighbors)
    pub fn get_links_from(&self, item_id: &str) -> Result<Vec<ItemLink>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT from_id, to_id, similarity, link_type, CAST(created_at AS VARCHAR)
                 FROM item_links WHERE from_id = ? ORDER BY similarity DESC",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt.query(params![item_id]).context("Failed to query links")?;

        let mut links = Vec::new();
        while let Some(row) = rows.next()? {
            links.push(row_to_link(row)?);
        }

        Ok(links)
    }

    /// Get all links to an item (items that link to this one)
    pub fn get_links_to(&self, item_id: &str) -> Result<Vec<ItemLink>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT from_id, to_id, similarity, link_type, CAST(created_at AS VARCHAR)
                 FROM item_links WHERE to_id = ? ORDER BY similarity DESC",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt.query(params![item_id]).context("Failed to query links")?;

        let mut links = Vec::new();
        while let Some(row) = rows.next()? {
            links.push(row_to_link(row)?);
        }

        Ok(links)
    }

    /// Get all neighbors of an item (both directions)
    pub fn get_neighbors(&self, item_id: &str) -> Result<Vec<(Item, f32)>> {
        let conn = self.conn.lock().unwrap();

        let mut stmt = conn
            .prepare(
                "SELECT DISTINCT
                    CASE WHEN from_id = ? THEN to_id ELSE from_id END as neighbor_id,
                    similarity
                 FROM item_links
                 WHERE from_id = ? OR to_id = ?
                 ORDER BY similarity DESC",
            )
            .context("Failed to prepare query")?;

        let mut rows = stmt
            .query(params![item_id, item_id, item_id])
            .context("Failed to query neighbors")?;

        let mut neighbor_ids: Vec<(String, f32)> = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let sim: f32 = row.get(1)?;
            neighbor_ids.push((id, sim));
        }

        drop(rows);
        drop(stmt);
        drop(conn);

        // Fetch full items in a single batch query instead of N individual queries
        let ids: Vec<String> = neighbor_ids.iter().map(|(id, _)| id.clone()).collect();
        let items = self.get_items_batch(&ids)?;
        let items_map: HashMap<String, Item> = items.into_iter().map(|i| (i.id.clone(), i)).collect();

        let mut results = Vec::new();
        for (id, sim) in neighbor_ids {
            if let Some(item) = items_map.get(&id) {
                results.push((item.clone(), sim));
            }
        }

        Ok(results)
    }

    /// Get neighbors for multiple items in a single query.
    ///
    /// Returns a map from each input item_id to its neighbors (id, similarity).
    /// Since rebuild_links creates bidirectional edges (A->B and B->A),
    /// querying from_id IN (...) captures all neighbors.
    pub fn get_neighbors_batch(
        &self,
        item_ids: &[String],
    ) -> Result<HashMap<String, Vec<(String, f32)>>> {
        if item_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let conn = self.conn.lock().unwrap();

        let placeholders: Vec<&str> = item_ids.iter().map(|_| "?").collect();
        let query = format!(
            "SELECT from_id, to_id, similarity
             FROM item_links
             WHERE from_id IN ({})
             ORDER BY from_id, similarity DESC",
            placeholders.join(", ")
        );

        let mut stmt = conn
            .prepare(&query)
            .context("Failed to prepare batch neighbors query")?;

        let params: Vec<&dyn duckdb::ToSql> =
            item_ids.iter().map(|s| s as &dyn duckdb::ToSql).collect();

        let mut rows = stmt
            .query(params.as_slice())
            .context("Failed to query batch neighbors")?;

        let mut result: HashMap<String, Vec<(String, f32)>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let from_id: String = row.get(0)?;
            let to_id: String = row.get(1)?;
            let similarity: f32 = row.get(2)?;
            result
                .entry(from_id)
                .or_default()
                .push((to_id, similarity));
        }

        Ok(result)
    }

    /// Get neighbors for multiple items, including link_type.
    ///
    /// Returns a map from each input item_id to its neighbors (id, similarity, link_type).
    pub fn get_neighbors_batch_typed(
        &self,
        item_ids: &[String],
    ) -> Result<HashMap<String, Vec<(String, f32, String)>>> {
        if item_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let conn = self.conn.lock().unwrap();

        let placeholders: Vec<&str> = item_ids.iter().map(|_| "?").collect();
        let query = format!(
            "SELECT from_id, to_id, similarity, link_type
             FROM item_links
             WHERE from_id IN ({})
             ORDER BY from_id, similarity DESC",
            placeholders.join(", ")
        );

        let mut stmt = conn
            .prepare(&query)
            .context("Failed to prepare typed batch neighbors query")?;

        let params: Vec<&dyn duckdb::ToSql> =
            item_ids.iter().map(|s| s as &dyn duckdb::ToSql).collect();

        let mut rows = stmt
            .query(params.as_slice())
            .context("Failed to query typed batch neighbors")?;

        let mut result: HashMap<String, Vec<(String, f32, String)>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let from_id: String = row.get(0)?;
            let to_id: String = row.get(1)?;
            let similarity: f32 = row.get(2)?;
            let link_type: String = row.get(3)?;
            result
                .entry(from_id)
                .or_default()
                .push((to_id, similarity, link_type));
        }

        Ok(result)
    }

    /// Batch query supersession edges among a set of item IDs.
    /// Returns a map: superseded_item_id -> superseding_item_id
    pub fn get_supersession_edges_batch(&self, item_ids: &[String]) -> Result<HashMap<String, String>> {
        if item_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let conn = self.conn.lock().unwrap();

        let placeholders: Vec<&str> = item_ids.iter().map(|_| "?").collect();
        let in_clause = placeholders.join(", ");
        let query = format!(
            "SELECT from_id, to_id FROM item_links
             WHERE link_type = 'supersedes'
             AND (from_id IN ({in_clause}) OR to_id IN ({in_clause}))"
        );

        let mut stmt = conn.prepare(&query)
            .context("Failed to prepare supersession batch query")?;

        // Bind item_ids twice (for from_id IN and to_id IN)
        let mut params: Vec<&dyn duckdb::ToSql> = Vec::with_capacity(item_ids.len() * 2);
        for s in item_ids {
            params.push(s as &dyn duckdb::ToSql);
        }
        for s in item_ids {
            params.push(s as &dyn duckdb::ToSql);
        }

        let mut rows = stmt.query(params.as_slice())
            .context("Failed to query supersession edges")?;

        let mut result: HashMap<String, String> = HashMap::new();
        while let Some(row) = rows.next()? {
            let from_id: String = row.get(0)?; // superseding item (newer)
            let to_id: String = row.get(1)?;   // superseded item (older)
            // Map: old -> new
            result.insert(to_id, from_id);
        }

        Ok(result)
    }

    /// Insert an item with automatic deduplication and linking
    pub fn insert_item_with_links(
        &self,
        item: &Item,
        dedup_threshold: f32,
        link_threshold: f32,
    ) -> Result<InsertResult> {
        // If no embedding, just insert without linking
        let embedding = match &item.embedding {
            Some(e) => e,
            None => {
                self.insert_item(item)?;
                return Ok(InsertResult::Inserted { id: item.id.clone() });
            }
        };

        // Use lightweight ID-only search -- we only need IDs and scores for
        // dedup checking and link creation, not full item data.
        let similar = self.find_similar_ids(embedding, 10, link_threshold)?;

        // Check for duplicates (very high similarity)
        for (existing_id, sim) in &similar {
            if *sim >= dedup_threshold {
                // This is a duplicate - don't insert, return existing
                return Ok(InsertResult::Duplicate {
                    existing_id: existing_id.clone(),
                    similarity: *sim,
                });
            }
        }

        // Not a duplicate - insert the item
        self.insert_item(item)?;

        // Create bidirectional links to similar items
        for (existing_id, sim) in &similar {
            self.create_link(&item.id, existing_id, *sim, "semantic")?;
            self.create_link(existing_id, &item.id, *sim, "semantic")?;
        }

        let link_count = similar.len();
        Ok(InsertResult::InsertedWithLinks {
            id: item.id.clone(),
            link_count,
        })
    }

    /// Check if two items share at least one entity
    pub fn items_share_entities(&self, item_a: &str, item_b: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT COUNT(*) FROM item_entities a
             JOIN item_entities b ON a.entity_id = b.entity_id
             WHERE a.item_id = ? AND b.item_id = ?"
        )?;
        let count: i64 = stmt.query_row(params![item_a, item_b], |row| row.get(0))?;
        Ok(count > 0)
    }

    /// Get item IDs that supersede this item (newer items pointing to this one)
    pub fn get_supersedes_this(&self, item_id: &str) -> Result<Vec<String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT from_id FROM item_links WHERE to_id = ? AND link_type = 'supersedes'"
        )?;
        let ids = stmt
            .query_map(params![item_id], |row| row.get(0))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(ids)
    }

    /// Get item IDs that this item supersedes (older items this one replaced)
    pub fn get_superseded_by(&self, item_id: &str) -> Result<Vec<String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT to_id FROM item_links WHERE from_id = ? AND link_type = 'supersedes'"
        )?;
        let ids = stmt
            .query_map(params![item_id], |row| row.get(0))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(ids)
    }

    /// Insert an item with entity linking, supersession detection, and semantic links.
    ///
    /// After inserting, for each similar item:
    /// - If they share entities AND similarity >= `supersession_threshold`: create "supersedes" edge (new->old)
    /// - Otherwise: create bidirectional "semantic" edges
    ///
    /// Also creates "temporal" edges: for each entity, links this item to the
    /// most recent previous item with that same entity.
    pub fn insert_item_with_entities_and_links(
        &self,
        item: &Item,
        entities: &[(String, EntityType)],
        dedup_threshold: f32,
        link_threshold: f32,
        supersession_threshold: f32,
    ) -> Result<InsertResult> {
        // If no embedding, just insert without linking
        let embedding = match &item.embedding {
            Some(e) => e,
            None => {
                self.insert_item(item)?;
                // Still link entities even without embedding
                for (name, etype) in entities {
                    if let Ok(entity) = self.get_or_create_entity(name, *etype) {
                        let _ = self.link_item_entity(&item.id, &entity.id);
                    }
                }
                return Ok(InsertResult::Inserted { id: item.id.clone() });
            }
        };

        // Find similar items
        let similar = self.find_similar_ids(embedding, 10, link_threshold)?;

        // Check for duplicates
        for (existing_id, sim) in &similar {
            if *sim >= dedup_threshold {
                return Ok(InsertResult::Duplicate {
                    existing_id: existing_id.clone(),
                    similarity: *sim,
                });
            }
        }

        // Insert the item
        self.insert_item(item)?;

        // Link entities -- collect entity IDs for reuse in temporal edges
        let mut entity_ids: Vec<String> = Vec::with_capacity(entities.len());
        for (name, etype) in entities {
            if let Ok(entity) = self.get_or_create_entity(name, *etype) {
                let _ = self.link_item_entity(&item.id, &entity.id);
                entity_ids.push(entity.id);
            }
        }

        // Create links to similar items -- supersession vs semantic
        let mut link_count = 0;
        for (existing_id, sim) in &similar {
            // Check if they share entities -> supersession candidate
            if *sim >= supersession_threshold {
                if let Ok(true) = self.items_share_entities(&item.id, existing_id) {
                    // Supersession: new item supersedes old item (directional)
                    self.create_link(&item.id, existing_id, *sim, "supersedes")?;
                    link_count += 1;
                    continue;
                }
            }
            // Default: bidirectional semantic link
            self.create_link(&item.id, existing_id, *sim, "semantic")?;
            self.create_link(existing_id, &item.id, *sim, "semantic")?;
            link_count += 1;
        }

        // Create temporal edges using cached entity_ids -- avoids re-querying entities.
        // Uses lightweight ID-only query instead of full item fetch.
        for entity_id in &entity_ids {
            if let Ok(prev_item_ids) = self.get_entity_item_ids(entity_id, 2) {
                for prev_id in &prev_item_ids {
                    if *prev_id != item.id {
                        self.create_link(&item.id, prev_id, 1.0, "temporal")?;
                        break; // Only link to most recent
                    }
                }
            }
        }

        Ok(InsertResult::InsertedWithLinks {
            id: item.id.clone(),
            link_count,
        })
    }

    // ==================== Clusters ====================

    /// Get all clusters
    pub fn list_clusters(&self) -> Result<Vec<Cluster>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, description, collection, CAST(centroid AS VARCHAR), item_count,
                    CAST(created_at AS VARCHAR), CAST(updated_at AS VARCHAR)
             FROM clusters ORDER BY item_count DESC"
        )?;

        let clusters = stmt
            .query_map([], |row| {
                let centroid_str: Option<String> = row.get(4)?;
                let centroid = centroid_str.and_then(|s| parse_embedding(&s));

                Ok(Cluster {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    description: row.get(2)?,
                    collection: row.get(3)?,
                    centroid,
                    item_count: row.get(5)?,
                    created_at: parse_timestamp(row.get::<_, String>(6)?),
                    updated_at: parse_timestamp(row.get::<_, String>(7)?),
                })
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(clusters)
    }

    /// Insert a new cluster
    pub fn insert_cluster(&self, cluster: &Cluster) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        let centroid_json = cluster.centroid.as_ref()
            .map(|c| format!("[{}]", c.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")));

        conn.execute(
            "INSERT INTO clusters (id, name, description, collection, centroid, item_count, created_at, updated_at)
             VALUES (?, ?, ?, ?, ?::FLOAT[384], ?, ?, ?)",
            params![
                cluster.id,
                cluster.name,
                cluster.description,
                cluster.collection,
                centroid_json,
                cluster.item_count,
                cluster.created_at.to_rfc3339(),
                cluster.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Update cluster centroid and item count
    pub fn update_cluster_centroid(&self, cluster_id: &str, centroid: &[f32], item_count: i32) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        let centroid_json = format!("[{}]", centroid.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));

        conn.execute(
            "UPDATE clusters SET centroid = ?::FLOAT[384], item_count = ?, updated_at = ? WHERE id = ?",
            params![centroid_json, item_count, Utc::now().to_rfc3339(), cluster_id],
        )?;
        Ok(())
    }

    /// Assign an item to a cluster
    pub fn assign_item_to_cluster(&self, item_id: &str, cluster_id: &str, score: f32) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO item_clusters (item_id, cluster_id, membership_score, assigned_at)
             VALUES (?, ?, ?, ?)",
            params![item_id, cluster_id, score, Utc::now().to_rfc3339()],
        )?;
        Ok(())
    }

    /// Get clusters for an item
    pub fn get_item_clusters(&self, item_id: &str) -> Result<Vec<(String, f32)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT cluster_id, membership_score FROM item_clusters WHERE item_id = ? ORDER BY membership_score DESC"
        )?;

        let results = stmt
            .query_map(params![item_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f32>(1)?))
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(results)
    }

    /// Get items in a cluster
    pub fn get_cluster_items(&self, cluster_id: &str, limit: usize) -> Result<Vec<Item>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT m.id, m.content, CAST(m.embedding AS VARCHAR), m.collection, m.metadata,
                    CAST(m.tags AS VARCHAR), CAST(m.created_at AS VARCHAR),
                    CAST(m.updated_at AS VARCHAR)
             FROM items m
             JOIN item_clusters ic ON m.id = ic.item_id
             WHERE ic.cluster_id = ?
             ORDER BY ic.membership_score DESC
             LIMIT ?"
        )?;

        let items = stmt
            .query_map(params![cluster_id, limit as i64], |row| {
                row_to_item(row).map_err(|_| duckdb::Error::InvalidQuery)
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(items)
    }

    // ==================== Entities ====================

    /// Get or create an entity by name
    pub fn get_or_create_entity(&self, name: &str, entity_type: EntityType) -> Result<Entity> {
        let conn = self.conn.lock().unwrap();

        // Try to find existing
        let mut stmt = conn.prepare(
            "SELECT id, name, entity_type, mention_count, CAST(first_seen AS VARCHAR), CAST(last_seen AS VARCHAR)
             FROM entities WHERE name = ?"
        )?;

        let existing: Option<Entity> = stmt
            .query_map(params![name], |row| {
                Ok(Entity {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    entity_type: row.get::<_, String>(2)?.parse().unwrap_or(EntityType::Other),
                    mention_count: row.get(3)?,
                    first_seen: parse_timestamp(row.get::<_, String>(4)?),
                    last_seen: parse_timestamp(row.get::<_, String>(5)?),
                })
            })?
            .next()
            .transpose()?;

        if let Some(mut entity) = existing {
            // Update mention count and last_seen
            entity.mention_count += 1;
            entity.last_seen = Utc::now();
            conn.execute(
                "UPDATE entities SET mention_count = ?, last_seen = ? WHERE id = ?",
                params![entity.mention_count, entity.last_seen.to_rfc3339(), entity.id],
            )?;
            return Ok(entity);
        }

        // Create new
        let entity = super::clustering::create_entity(name.to_string(), entity_type);
        conn.execute(
            "INSERT INTO entities (id, name, entity_type, mention_count, first_seen, last_seen)
             VALUES (?, ?, ?, ?, ?, ?)",
            params![
                entity.id,
                entity.name,
                entity.entity_type.to_string(),
                entity.mention_count,
                entity.first_seen.to_rfc3339(),
                entity.last_seen.to_rfc3339(),
            ],
        )?;

        Ok(entity)
    }

    /// Link an item to an entity
    pub fn link_item_entity(&self, item_id: &str, entity_id: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR IGNORE INTO item_entities (item_id, entity_id) VALUES (?, ?)",
            params![item_id, entity_id],
        )?;
        Ok(())
    }

    /// Get entities for an item
    pub fn get_item_entities(&self, item_id: &str) -> Result<Vec<Entity>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT e.id, e.name, e.entity_type, e.mention_count,
                    CAST(e.first_seen AS VARCHAR), CAST(e.last_seen AS VARCHAR)
             FROM entities e
             JOIN item_entities ie ON e.id = ie.entity_id
             WHERE ie.item_id = ?"
        )?;

        let entities = stmt
            .query_map(params![item_id], |row| {
                Ok(Entity {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    entity_type: row.get::<_, String>(2)?.parse().unwrap_or(EntityType::Other),
                    mention_count: row.get(3)?,
                    first_seen: parse_timestamp(row.get::<_, String>(4)?),
                    last_seen: parse_timestamp(row.get::<_, String>(5)?),
                })
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(entities)
    }

    /// Get items mentioning an entity
    pub fn get_entity_items(&self, entity_id: &str, limit: usize) -> Result<Vec<Item>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT m.id, m.content, CAST(m.embedding AS VARCHAR), m.collection, m.metadata,
                    CAST(m.tags AS VARCHAR), CAST(m.created_at AS VARCHAR),
                    CAST(m.updated_at AS VARCHAR)
             FROM items m
             JOIN item_entities ie ON m.id = ie.item_id
             WHERE ie.entity_id = ?
             ORDER BY m.updated_at DESC
             LIMIT ?"
        )?;

        let items = stmt
            .query_map(params![entity_id, limit as i64], |row| {
                row_to_item(row).map_err(|_| duckdb::Error::InvalidQuery)
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(items)
    }

    /// Get entity names for multiple items in a single query (batch version)
    pub fn get_item_entities_batch(&self, item_ids: &[String]) -> Result<HashMap<String, Vec<String>>> {
        if item_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let conn = self.conn.lock().unwrap();
        let placeholders: Vec<&str> = item_ids.iter().map(|_| "?").collect();
        let query = format!(
            "SELECT ie.item_id, e.name FROM item_entities ie
             JOIN entities e ON ie.entity_id = e.id
             WHERE ie.item_id IN ({})",
            placeholders.join(", ")
        );

        let mut stmt = conn.prepare(&query)?;
        let params: Vec<&dyn duckdb::ToSql> =
            item_ids.iter().map(|s| s as &dyn duckdb::ToSql).collect();

        let mut rows = stmt.query(params.as_slice())?;
        let mut result: HashMap<String, Vec<String>> = HashMap::new();
        while let Some(row) = rows.next()? {
            let item_id: String = row.get(0)?;
            let entity_name: String = row.get(1)?;
            result.entry(item_id).or_default().push(entity_name);
        }

        Ok(result)
    }

    /// Get item IDs mentioning an entity (lightweight -- no embedding CAST)
    pub fn get_entity_item_ids(&self, entity_id: &str, limit: usize) -> Result<Vec<String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT m.id FROM items m
             JOIN item_entities ie ON m.id = ie.item_id
             WHERE ie.entity_id = ?
             ORDER BY m.updated_at DESC
             LIMIT ?"
        )?;
        let ids = stmt
            .query_map(params![entity_id, limit as i64], |row| row.get(0))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(ids)
    }

    /// Find items that share entities with a given set of items.
    /// Returns (item_id, shared_entity_count) sorted by count descending.
    /// Excludes items already in the input set.
    pub fn find_items_by_shared_entities(
        &self,
        item_ids: &[String],
        exclude_ids: &[String],
        limit: usize,
    ) -> Result<Vec<(String, usize)>> {
        if item_ids.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.conn.lock().unwrap();
        let placeholders: Vec<&str> = item_ids.iter().map(|_| "?").collect();

        // Build exclude set: input items + explicit excludes
        let mut all_exclude: Vec<&str> = item_ids.iter().map(|s| s.as_str()).collect();
        for s in exclude_ids {
            all_exclude.push(s.as_str());
        }
        let exclude_placeholders: Vec<&str> = all_exclude.iter().map(|_| "?").collect();

        let query = format!(
            "SELECT ie2.item_id, COUNT(DISTINCT ie2.entity_id) as shared_count
             FROM item_entities ie1
             JOIN item_entities ie2 ON ie1.entity_id = ie2.entity_id
             WHERE ie1.item_id IN ({})
             AND ie2.item_id NOT IN ({})
             GROUP BY ie2.item_id
             ORDER BY shared_count DESC
             LIMIT ?",
            placeholders.join(", "),
            exclude_placeholders.join(", "),
        );

        let mut stmt = conn.prepare(&query)?;

        let mut params: Vec<&dyn duckdb::ToSql> =
            item_ids.iter().map(|s| s as &dyn duckdb::ToSql).collect();
        for s in &all_exclude {
            params.push(s as &dyn duckdb::ToSql);
        }
        let limit_val = limit as i64;
        params.push(&limit_val as &dyn duckdb::ToSql);

        let mut rows = stmt.query(params.as_slice())?;
        let mut results = Vec::new();

        while let Some(row) = rows.next()? {
            let item_id: String = row.get(0)?;
            let shared_count: i64 = row.get(1)?;
            results.push((item_id, shared_count as usize));
        }

        Ok(results)
    }

    /// List all entities
    pub fn list_entities(&self, limit: usize) -> Result<Vec<Entity>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, entity_type, mention_count, CAST(first_seen AS VARCHAR), CAST(last_seen AS VARCHAR)
             FROM entities ORDER BY mention_count DESC LIMIT ?"
        )?;

        let entities = stmt
            .query_map(params![limit as i64], |row| {
                Ok(Entity {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    entity_type: row.get::<_, String>(2)?.parse().unwrap_or(EntityType::Other),
                    mention_count: row.get(3)?,
                    first_seen: parse_timestamp(row.get::<_, String>(4)?),
                    last_seen: parse_timestamp(row.get::<_, String>(5)?),
                })
            })?
            .filter_map(|r| r.ok())
            .collect();

        Ok(entities)
    }

    // ==================== Statistics ====================

    /// Rebuild HNSW and FTS indexes. Useful after bulk imports.
    pub fn rebuild_indexes(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        if self.hnsw_available {
            tracing::info!("Rebuilding HNSW index...");
            let _ = conn.execute_batch("DROP INDEX IF EXISTS idx_items_hnsw");
            conn.execute_batch(
                "CREATE INDEX idx_items_hnsw ON items USING HNSW (embedding) WITH (metric = 'cosine');"
            ).context("Failed to rebuild HNSW index")?;
        }
        if self.fts_available {
            tracing::info!("Rebuilding FTS index...");
            let _ = conn.execute_batch("PRAGMA drop_fts_index('items')");
            conn.execute_batch("PRAGMA create_fts_index('items', 'id', 'content');")
                .context("Failed to rebuild FTS index")?;
        }
        Ok(())
    }

    /// Get storage statistics
    pub fn get_stats(&self) -> Result<Stats> {
        let conn = self.conn.lock().unwrap();

        let total_items: i64 = conn
            .query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0))
            .unwrap_or(0);

        let total_collections: i64 = conn
            .query_row("SELECT COUNT(*) FROM collections", [], |row| row.get(0))
            .unwrap_or(0);

        let total_links: i64 = conn
            .query_row("SELECT COUNT(*) FROM item_links", [], |row| row.get(0))
            .unwrap_or(0);

        let total_clusters: i64 = conn
            .query_row("SELECT COUNT(*) FROM clusters", [], |row| row.get(0))
            .unwrap_or(0);

        let total_entities: i64 = conn
            .query_row("SELECT COUNT(*) FROM entities", [], |row| row.get(0))
            .unwrap_or(0);

        // Items by collection
        let mut items_by_collection = HashMap::new();
        let mut stmt = conn
            .prepare("SELECT collection, COUNT(*) FROM items GROUP BY collection")
            .context("Failed to prepare stats query")?;

        let mut rows = stmt.query([]).context("Failed to execute stats query")?;

        while let Some(row) = rows.next()? {
            let collection: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            items_by_collection.insert(collection, count as usize);
        }

        Ok(Stats {
            total_items: total_items as usize,
            items_by_collection,
            total_collections: total_collections as usize,
            total_links: total_links as usize,
            total_clusters: total_clusters as usize,
            total_entities: total_entities as usize,
        })
    }
}

// ==================== Helper Functions ====================

/// Convert a DuckDB row to an Item
///
/// Expected column order (indices 0-7):
///   0: id, 1: content, 2: embedding (VARCHAR), 3: collection,
///   4: metadata, 5: tags (VARCHAR), 6: created_at (VARCHAR), 7: updated_at (VARCHAR)
fn row_to_item(row: &duckdb::Row<'_>) -> Result<Item> {
    let id: String = row.get(0)?;
    let content: String = row.get(1)?;
    let embedding_str: Option<String> = row.get(2)?;
    let collection: String = row.get(3)?;
    let metadata_str: Option<String> = row.get(4)?;
    let tags_str: Option<String> = row.get(5)?;
    let created_at_str: String = row.get(6)?;
    let updated_at_str: String = row.get(7)?;

    // Parse embedding from DuckDB array format: [0.1, 0.2, ...]
    let embedding = embedding_str.and_then(|s| parse_embedding(&s));

    // Parse tags from DuckDB array format: [tag1, tag2, ...]
    let tags: Vec<String> = tags_str
        .map(|s| {
            let cleaned = s.trim_start_matches('[').trim_end_matches(']');
            cleaned
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    // Parse metadata from JSON string
    let metadata: serde_json::Value = metadata_str
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::Value::Null);

    Ok(Item {
        id,
        content,
        embedding,
        collection,
        metadata,
        tags,
        created_at: parse_timestamp(created_at_str),
        updated_at: parse_timestamp(updated_at_str),
    })
}

/// Convert a DuckDB row to an ItemLink
///
/// Expected column order (indices 0-4):
///   0: from_id, 1: to_id, 2: similarity, 3: link_type, 4: created_at (VARCHAR)
fn row_to_link(row: &duckdb::Row<'_>) -> Result<ItemLink> {
    let from_id: String = row.get(0)?;
    let to_id: String = row.get(1)?;
    let similarity: f32 = row.get(2)?;
    let link_type: String = row.get(3)?;
    let created_at_str: String = row.get(4)?;

    Ok(ItemLink {
        from_id,
        to_id,
        similarity,
        link_type,
        created_at: parse_timestamp(created_at_str),
    })
}

/// Parse a timestamp string (RFC3339 or DuckDB format) into a DateTime<Utc>
fn parse_timestamp(s: String) -> DateTime<Utc> {
    // Try RFC3339 first
    if let Ok(dt) = DateTime::parse_from_rfc3339(&s) {
        return dt.with_timezone(&Utc);
    }
    // Try DuckDB's default timestamp format: "2024-01-15 10:30:00"
    if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(&s, "%Y-%m-%d %H:%M:%S") {
        return naive.and_utc();
    }
    // Try with fractional seconds
    if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(&s, "%Y-%m-%d %H:%M:%S%.f") {
        return naive.and_utc();
    }
    Utc::now()
}

/// Parse embedding from DuckDB array format: [0.1, 0.2, ...]
fn parse_embedding(s: &str) -> Option<Vec<f32>> {
    let cleaned = s.trim_start_matches('[').trim_end_matches(']');
    let emb: Vec<f32> = cleaned
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    if emb.is_empty() {
        None
    } else {
        Some(emb)
    }
}

/// Compute cosine similarity between two vectors
#[allow(dead_code)]
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    crate::shared::cosine_similarity(a, b)
}

/// Try to load the DuckDB VSS extension for HNSW vector search.
/// Returns true if successful, false if extension not available.
fn load_vss_extension(conn: &Connection) -> bool {
    match conn.execute_batch("INSTALL vss; LOAD vss; SET hnsw_enable_experimental_persistence = true;") {
        Ok(()) => {
            tracing::info!("DuckDB VSS extension loaded (HNSW available)");
            true
        }
        Err(e) => {
            tracing::info!("DuckDB VSS extension not available (brute-force search): {}", e);
            false
        }
    }
}

/// Try to load the DuckDB FTS extension for full-text search.
/// Returns true if successful, false if extension not available.
fn load_fts_extension(conn: &Connection) -> bool {
    match conn.execute_batch("INSTALL fts; LOAD fts;") {
        Ok(()) => {
            tracing::info!("DuckDB FTS extension loaded (BM25 available)");
            true
        }
        Err(e) => {
            tracing::info!("DuckDB FTS extension not available (LIKE search): {}", e);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_storage_basic() -> Result<()> {
        let storage = Storage::open_in_memory()?;

        // Create a collection
        let coll = storage.create_collection("test", 384, "bge-small-en-v1.5")?;
        assert_eq!(coll.name, "test");
        assert_eq!(coll.embedding_dim, 384);

        // List collections
        let colls = storage.list_collections()?;
        assert_eq!(colls.len(), 1);

        // Test item insertion and retrieval
        let item = Item::new("Test content".to_string(), "test".to_string())
            .with_metadata(serde_json::json!({"key": "value"}))
            .with_tags(vec!["tag1".to_string(), "tag2".to_string()]);

        storage.insert_item(&item)?;

        let retrieved = storage.get_item(&item.id)?;
        assert!(retrieved.is_some());

        let retrieved = retrieved.unwrap();
        assert_eq!(retrieved.content, "Test content");
        assert_eq!(retrieved.collection, "test");
        assert_eq!(retrieved.metadata["key"], "value");

        // Test list items by collection
        let items = storage.list_items(Some("test"), 10)?;
        assert_eq!(items.len(), 1);

        let items_all = storage.list_items(None, 10)?;
        assert_eq!(items_all.len(), 1);

        // Test touch
        let before = retrieved.updated_at;
        std::thread::sleep(std::time::Duration::from_millis(10));
        storage.touch_item(&item.id)?;
        let after = storage.get_item(&item.id)?.unwrap().updated_at;
        assert!(after >= before);

        // Test delete
        let deleted = storage.delete_item(&item.id)?;
        assert!(deleted);
        assert!(storage.get_item(&item.id)?.is_none());

        // Test stats
        let stats = storage.get_stats()?;
        assert_eq!(stats.total_items, 0);
        assert_eq!(stats.total_collections, 1);

        Ok(())
    }

    #[test]
    fn test_keyword_search() -> Result<()> {
        let storage = Storage::open_in_memory()?;
        storage.create_collection("test", 384, "bge-small-en-v1.5")?;

        let item1 = Item::new("Rust programming language".to_string(), "test".to_string());
        let item2 = Item::new("Python data science".to_string(), "test".to_string());
        let item3 = Item::new("Rust async with tokio".to_string(), "test".to_string());

        storage.insert_item(&item1)?;
        storage.insert_item(&item2)?;
        storage.insert_item(&item3)?;

        // Search should find items with "rust"
        let results = storage.search_items_keyword("rust", None, 10)?;
        assert_eq!(results.len(), 2);

        // Search scoped to collection
        let results = storage.search_items_keyword("rust", Some("test"), 10)?;
        assert_eq!(results.len(), 2);

        // Search for "python" should find 1
        let results = storage.search_items_keyword("python", None, 10)?;
        assert_eq!(results.len(), 1);

        Ok(())
    }

    #[test]
    fn test_item_metadata_update() -> Result<()> {
        let storage = Storage::open_in_memory()?;
        storage.create_collection("test", 384, "bge-small-en-v1.5")?;

        let item = Item::new("Original content".to_string(), "test".to_string());
        storage.insert_item(&item)?;

        let new_meta = serde_json::json!({"updated": true, "count": 42});
        let new_tags = vec!["new_tag".to_string()];
        storage.update_item_metadata(&item.id, &new_meta, &new_tags)?;

        let updated = storage.get_item(&item.id)?.unwrap();
        assert_eq!(updated.metadata["updated"], true);
        assert_eq!(updated.metadata["count"], 42);

        Ok(())
    }

    #[test]
    fn test_collection_lifecycle() -> Result<()> {
        let storage = Storage::open_in_memory()?;

        // Create
        storage.create_collection("coll1", 384, "model-a")?;
        storage.create_collection("coll2", 768, "model-b")?;

        // Get
        let c = storage.get_collection("coll1")?.unwrap();
        assert_eq!(c.embedding_dim, 384);
        assert_eq!(c.model_name, "model-a");

        let c2 = storage.get_collection("coll2")?.unwrap();
        assert_eq!(c2.embedding_dim, 768);

        // List
        let all = storage.list_collections()?;
        assert_eq!(all.len(), 2);

        // Delete (should also delete items)
        let item = Item::new("In coll1".to_string(), "coll1".to_string());
        storage.insert_item(&item)?;
        assert_eq!(storage.list_items(Some("coll1"), 10)?.len(), 1);

        storage.delete_collection("coll1")?;
        assert!(storage.get_collection("coll1")?.is_none());
        assert_eq!(storage.list_items(Some("coll1"), 10)?.len(), 0);

        Ok(())
    }

    #[test]
    fn test_batch_operations() -> Result<()> {
        let storage = Storage::open_in_memory()?;
        storage.create_collection("test", 384, "bge-small-en-v1.5")?;

        let item1 = Item::new("First item".to_string(), "test".to_string());
        let item2 = Item::new("Second item".to_string(), "test".to_string());
        let item3 = Item::new("Third item".to_string(), "test".to_string());

        storage.insert_item(&item1)?;
        storage.insert_item(&item2)?;
        storage.insert_item(&item3)?;

        // Batch get
        let ids = vec![item1.id.clone(), item3.id.clone()];
        let batch = storage.get_items_batch(&ids)?;
        assert_eq!(batch.len(), 2);

        // Batch touch
        storage.touch_items_batch(&ids)?;

        // Empty batch
        let empty = storage.get_items_batch(&[])?;
        assert!(empty.is_empty());

        Ok(())
    }

    #[test]
    fn test_links() -> Result<()> {
        let storage = Storage::open_in_memory()?;
        storage.create_collection("test", 384, "bge-small-en-v1.5")?;

        let item1 = Item::new("Item A".to_string(), "test".to_string());
        let item2 = Item::new("Item B".to_string(), "test".to_string());

        storage.insert_item(&item1)?;
        storage.insert_item(&item2)?;

        storage.create_link(&item1.id, &item2.id, 0.85, "semantic")?;

        let from_links = storage.get_links_from(&item1.id)?;
        assert_eq!(from_links.len(), 1);
        assert_eq!(from_links[0].to_id, item2.id);

        let to_links = storage.get_links_to(&item2.id)?;
        assert_eq!(to_links.len(), 1);
        assert_eq!(to_links[0].from_id, item1.id);

        Ok(())
    }

    #[test]
    fn test_entities() -> Result<()> {
        let storage = Storage::open_in_memory()?;
        storage.create_collection("test", 384, "bge-small-en-v1.5")?;

        let item = Item::new("Using Rust with tokio".to_string(), "test".to_string());
        storage.insert_item(&item)?;

        let entity = storage.get_or_create_entity("rust", EntityType::Library)?;
        storage.link_item_entity(&item.id, &entity.id)?;

        let entities = storage.get_item_entities(&item.id)?;
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].name, "rust");

        let items = storage.get_entity_items(&entity.id, 10)?;
        assert_eq!(items.len(), 1);

        // Second mention should increment count
        let entity2 = storage.get_or_create_entity("rust", EntityType::Library)?;
        assert_eq!(entity2.id, entity.id);
        assert_eq!(entity2.mention_count, 2);

        Ok(())
    }

    #[test]
    fn test_cosine_similarity_fn() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c) - 0.0).abs() < 0.001);

        // Different lengths
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);

        // Zero vector
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn test_parse_embedding() {
        let emb = parse_embedding("[0.1, 0.2, 0.3]");
        assert!(emb.is_some());
        let emb = emb.unwrap();
        assert_eq!(emb.len(), 3);
        assert!((emb[0] - 0.1).abs() < 0.001);

        assert!(parse_embedding("[]").is_none());
        assert!(parse_embedding("").is_none());
    }
}
