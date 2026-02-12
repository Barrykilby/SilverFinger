//! Interactive item query
//!
//! Requires daemon for pre-loaded embedding model.

use anyhow::{bail, Result};

use crate::client::DaemonClient;
use crate::daemon::default_socket_path;

pub async fn run(query: &str, limit: usize, _collection: Option<String>) -> Result<()> {
    let socket_path = default_socket_path();
    if !socket_path.exists() {
        bail!("Daemon not running. Start with: silver-finger daemon");
    }

    let client = DaemonClient::connect(&socket_path).await
        .map_err(|e| anyhow::anyhow!("Failed to connect to daemon: {}", e))?;

    let stats = client.get_stats().await?;
    if stats.total_items == 0 {
        println!("No items stored yet.");
        return Ok(());
    }

    let results = client.search(query, limit).await?;

    if results.is_empty() {
        println!("No relevant items found for: \"{}\"", query);
        return Ok(());
    }

    println!("# Search Results");
    println!();
    println!("Query: \"{}\"", query);
    println!("Found {} results:", results.len());
    println!();

    for (i, result) in results.iter().enumerate() {
        let item = &result.item;

        println!("## {}. [{}] (score: {:.3})", i + 1, item.collection, result.score);
        println!();
        println!("{}", item.content);
        println!();

        let mut meta = Vec::new();

        if !item.tags.is_empty() {
            meta.push(format!("Tags: {}", item.tags.join(", ")));
        }

        meta.push(format!("Collection: {}", item.collection));
        meta.push(format!("Created: {}", item.created_at.format("%Y-%m-%d %H:%M")));

        if let (Some(vec), Some(kw)) = (result.vector_score, result.keyword_score) {
            meta.push(format!("Scores: vec={:.3}, kw={:.3}", vec, kw));
        }

        println!("*{}*", meta.join(" | "));
        println!();
        println!("---");
        println!();
    }

    Ok(())
}
