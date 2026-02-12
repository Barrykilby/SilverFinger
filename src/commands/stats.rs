//! Display storage statistics
//!
//! Requires daemon to be running.

use anyhow::{bail, Result};

use crate::client::DaemonClient;
use crate::config::{get_data_dir, Config};
use crate::daemon::default_socket_path;

pub async fn run() -> Result<()> {
    let socket_path = default_socket_path();

    if !socket_path.exists() {
        bail!("Daemon not running (socket not found at {:?}). Start with: silver-finger daemon", socket_path);
    }

    let client = DaemonClient::connect(&socket_path).await
        .map_err(|e| anyhow::anyhow!("Failed to connect to daemon: {}. Try restarting: silver-finger daemon", e))?;

    let config = Config::load()?;
    let stats = client.get_stats().await?;

    println!("# Silver Finger Statistics");
    println!();
    println!("## Overview");
    println!("- Total items: {}", stats.total_items);
    println!("- Total collections: {}", stats.total_collections);
    println!("- Total links: {}", stats.total_links);
    println!("- Total clusters: {}", stats.total_clusters);
    println!("- Total entities: {}", stats.total_entities);
    println!();

    if !stats.items_by_collection.is_empty() {
        println!("## Items by Collection");
        for (collection, count) in &stats.items_by_collection {
            println!("- {}: {}", collection, count);
        }
        println!();
    }

    println!("## Storage");
    println!("- Data directory: {:?}", get_data_dir());
    println!("- Database: {:?}", config.db_path);
    println!("- Daemon socket: {:?}", socket_path);

    // Check database file size
    if let Ok(metadata) = std::fs::metadata(&config.db_path) {
        let size_kb = metadata.len() as f64 / 1024.0;
        if size_kb < 1024.0 {
            println!("- Database size: {:.1} KB", size_kb);
        } else {
            println!("- Database size: {:.1} MB", size_kb / 1024.0);
        }
    }

    println!();
    println!("## Configuration");
    println!("- Vector weight: {:.0}%", config.retrieval.vector_weight * 100.0);
    println!("- Keyword weight: {:.0}%", config.retrieval.keyword_weight * 100.0);
    println!("- Default result limit: {}", config.retrieval.default_limit);
    println!("- Candidate pool size: {}", config.retrieval.candidate_pool);

    Ok(())
}
