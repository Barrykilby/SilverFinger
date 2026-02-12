//! Re-embed all items with the current embedding model
//!
//! Used when switching embedding models to regenerate all vectors.

use anyhow::{Context, Result};

use crate::config::Config;
use crate::embeddings::EmbeddingModel;
use crate::storage::Storage;

pub async fn run(model_override: Option<String>) -> Result<()> {
    let mut config = Config::load()?;

    if let Some(ref model_name) = model_override {
        config.embedding_model = model_name.clone();
    }

    let model_name = &config.embedding_model;
    println!("Re-embedding with model: {}", model_name);

    // Load the embedding model
    let model = EmbeddingModel::load_model(&config.models_dir, model_name)
        .context("Failed to load embedding model")?;

    let new_dim = model.embedding_dim();
    println!("Embedding dimension: {}", new_dim);

    // Open storage
    let storage = Storage::open(&config.db_path)?;

    // Check current DB dimension and alter if needed
    let current_dim = get_current_embedding_dim(&storage)?;
    if current_dim != new_dim {
        println!(
            "Dimension change detected: {} -> {}. Altering schema...",
            current_dim, new_dim
        );
        alter_embedding_dimensions(&storage, new_dim)?;
        println!("Schema updated.");
    }

    // Clear link tables to avoid FK issues during UPDATE
    {
        let conn = storage.connection();
        let link_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM item_links", [], |row| row.get(0))
            .unwrap_or(0);
        if link_count > 0 {
            println!("Clearing {} item links (will rebuild after)...", link_count);
            conn.execute_batch("DELETE FROM item_entities; DELETE FROM item_clusters; DELETE FROM item_links;")
                .context("Failed to clear link tables")?;
        }
    }

    // Load all items
    let items = storage.list_items(None, 100_000)?;
    let total = items.len();
    println!("Found {} items to re-embed", total);

    if total == 0 {
        println!("Nothing to do.");
        return Ok(());
    }

    // Re-embed in batches
    let batch_size = 32;
    let mut updated = 0;
    let mut failed = 0;

    for (i, chunk) in items.chunks(batch_size).enumerate() {
        let texts: Vec<&str> = chunk.iter().map(|c| c.content.as_str()).collect();
        match model.embed_batch(&texts) {
            Ok(embeddings) => {
                for (item, embedding) in chunk.iter().zip(embeddings.iter()) {
                    if let Err(e) = storage.update_item_embedding(&item.id, embedding) {
                        eprintln!("  Failed to update {}: {:?}", &item.id[..8], e);
                        failed += 1;
                    } else {
                        updated += 1;
                    }
                }
            }
            Err(e) => {
                eprintln!("  Batch {} failed: {}", i, e);
                failed += chunk.len();
            }
        }

        // Progress every 10 batches
        let processed = (i + 1) * batch_size;
        if processed % (batch_size * 10) == 0 || processed >= total {
            println!("  {}/{} items processed", processed.min(total), total);
        }
    }

    println!();
    println!("Re-embedding complete:");
    println!("  Updated: {}", updated);
    if failed > 0 {
        println!("  Failed:  {}", failed);
    }
    println!("  Model:   {}", model_name);
    println!("  Dim:     {}", new_dim);

    // Save config with the new model name
    if model_override.is_some() {
        config.save()?;
        println!("  Config updated with new model name.");
    }

    Ok(())
}

fn get_current_embedding_dim(storage: &Storage) -> Result<usize> {
    let items = storage.list_items(None, 1)?;
    if let Some(item) = items.first() {
        if let Some(ref emb) = item.embedding {
            return Ok(emb.len());
        }
    }
    Ok(384)
}

fn alter_embedding_dimensions(storage: &Storage, new_dim: usize) -> Result<()> {
    let conn = storage.connection();

    // Drop dependent tables, recreate items with new dimension
    conn.execute_batch(&format!(
        "-- Drop dependent objects
         DROP TABLE IF EXISTS item_links;
         DROP TABLE IF EXISTS item_clusters;
         DROP TABLE IF EXISTS item_entities;
         DROP INDEX IF EXISTS idx_items_collection;
         DROP INDEX IF EXISTS idx_items_created;

         -- Recreate table with new embedding dimension
         CREATE TABLE items_new AS
             SELECT id, content, collection,
                    CAST(tags AS VARCHAR[]) as tags,
                    metadata, created_at, updated_at
             FROM items;

         DROP TABLE items;

         CREATE TABLE items (
             id VARCHAR PRIMARY KEY,
             content TEXT NOT NULL,
             embedding FLOAT[{dim}],
             collection VARCHAR NOT NULL,
             metadata JSON,
             tags VARCHAR[],
             created_at TIMESTAMPTZ NOT NULL,
             updated_at TIMESTAMPTZ NOT NULL
         );

         INSERT INTO items (id, content, collection, tags, metadata, created_at, updated_at)
             SELECT id, content, collection, tags, metadata, created_at, updated_at
             FROM items_new;

         DROP TABLE items_new;

         -- Recreate indexes
         CREATE INDEX idx_items_collection ON items(collection);
         CREATE INDEX idx_items_created ON items(created_at);

         -- Recreate dependent tables
         CREATE TABLE item_links (
             from_id VARCHAR NOT NULL,
             to_id VARCHAR NOT NULL,
             similarity FLOAT NOT NULL,
             link_type VARCHAR DEFAULT 'semantic',
             created_at TIMESTAMPTZ DEFAULT now(),
             PRIMARY KEY (from_id, to_id)
         );
         CREATE INDEX idx_item_links_from ON item_links(from_id);
         CREATE INDEX idx_item_links_to ON item_links(to_id);

         CREATE TABLE item_clusters (
             item_id VARCHAR NOT NULL,
             cluster_id VARCHAR NOT NULL,
             membership_score FLOAT NOT NULL,
             assigned_at TIMESTAMPTZ DEFAULT now(),
             PRIMARY KEY (item_id, cluster_id)
         );

         CREATE TABLE item_entities (
             item_id VARCHAR NOT NULL,
             entity_id VARCHAR NOT NULL,
             PRIMARY KEY (item_id, entity_id)
         );",
        dim = new_dim
    ))
    .context("Failed to alter items embedding dimension")?;

    // Clusters centroid
    conn.execute_batch(&format!(
        "ALTER TABLE clusters DROP COLUMN centroid;
         ALTER TABLE clusters ADD COLUMN centroid FLOAT[{dim}];",
        dim = new_dim
    ))
    .context("Failed to alter clusters centroid dimension")?;

    Ok(())
}
