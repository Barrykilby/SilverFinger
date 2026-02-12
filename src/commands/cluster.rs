//! Cluster and entity management commands
//!
//! Runs clustering on items and extracts entities.

use anyhow::{Context, Result};

use crate::client::DaemonClient;
use crate::daemon::default_socket_path;

/// Run clustering and entity extraction
pub async fn run(rebuild: bool) -> Result<()> {
    let socket_path = default_socket_path();
    let client = DaemonClient::connect(&socket_path)
        .await
        .context("Failed to connect to daemon. Is 'silver-finger daemon' running?")?;

    println!("# Silver Finger Clustering\n");

    let result = client.trigger_clustering(rebuild).await?;

    println!("## Results\n");
    println!("Clusters created: {}", result.clusters_created);
    println!("Items assigned: {}", result.items_assigned);
    println!("Entities found: {}", result.entities_found);

    // Show current clusters
    let clusters = client.list_clusters(20).await?;
    if !clusters.is_empty() {
        println!("\n## Clusters\n");
        for cluster in &clusters {
            println!("  - {} ({} items)", cluster.name, cluster.item_count);
        }
    }

    // Show top entities
    let entities = client.list_entities(15).await?;
    if !entities.is_empty() {
        println!("\n## Top Entities\n");
        for entity in &entities {
            println!("  - {} ({}) - {} mentions", entity.name, entity.entity_type, entity.mention_count);
        }
    }

    Ok(())
}
