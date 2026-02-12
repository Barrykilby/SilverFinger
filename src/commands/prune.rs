//! Prune stale items
//!
//! Items that are old and haven't been updated get pruned.

use anyhow::{Context, Result};
use chrono::{Duration, Utc};

use crate::client::DaemonClient;
use crate::daemon::default_socket_path;

/// Run the prune command
pub async fn run(
    execute: bool,
    _max_importance: Option<f32>,
    _max_accesses: Option<i32>,
    min_age_days: Option<i64>,
) -> Result<()> {
    let min_age = min_age_days.unwrap_or(30);

    let socket_path = default_socket_path();
    let client = DaemonClient::connect(&socket_path)
        .await
        .context("Failed to connect to daemon. Is 'silver-finger daemon' running?")?;

    // Get all items
    let items = client.list_items(None, 10000).await?;

    let cutoff = Utc::now() - Duration::days(min_age);

    // Find prune candidates: items older than cutoff that haven't been updated
    let candidates: Vec<_> = items
        .iter()
        .filter(|item| item.updated_at < cutoff)
        .collect();

    if candidates.is_empty() {
        println!("No prune candidates found with current thresholds:");
        println!("  - last updated > {} days ago", min_age);
        return Ok(());
    }

    println!("Found {} prune candidates:\n", candidates.len());

    for (i, item) in candidates.iter().enumerate() {
        let age_days = (Utc::now() - item.updated_at).num_days();
        let content_preview: String = item.content.chars().take(80).collect();
        let content_preview = content_preview.replace('\n', " ");

        println!(
            "{}. [{}] (stale: {}d)",
            i + 1,
            item.collection,
            age_days
        );
        println!("   {}...", content_preview);
        println!("   ID: {}", item.id);
        println!();
    }

    if execute {
        println!("Deleting {} items...", candidates.len());

        let mut deleted = 0;
        for item in &candidates {
            if client.delete_item(&item.id).await? {
                deleted += 1;
            }
        }

        println!("Deleted {} items.", deleted);
    } else {
        println!("---");
        println!("Dry run. Use --execute to actually delete these items.");
        println!("\nAdjust thresholds with:");
        println!("  --min-age-days <n>  (current: {})", min_age);
    }

    Ok(())
}
